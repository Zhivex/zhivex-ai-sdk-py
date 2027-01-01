from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

from ._agent_approvals import _combine_approval_policies, _ReviewDecision

from .agent import (
    Agent,
    ApprovalDecision,
    ApprovalPolicy,
    GuardrailResult,
    InputGuardrail,
    InputGuardrailRequest,
    OutputGuardrail,
    OutputGuardrailRequest,
    RunLimits,
    ToolApprovalRequest,
)
from .agent_state import AgentRunState, AgentRunStep
from .types import (
    CodeExecutionResultPart,
    ContentPart,
    GeneratedCodePart,
    JsonValue,
    ModelMessage,
    ProviderDataPart,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolExecutionOptions,
    ToolExecutionResult,
    ToolResultPart,
)

SafetyPolicyPreset = Literal["permissive", "review_sensitive", "locked_down"]
ApprovalPolicyPreset = SafetyPolicyPreset


@dataclass(slots=True)
class RedactionRule:
    pattern: str | re.Pattern[str]
    replacement: str = "[REDACTED]"
    name: str | None = None


_CREDENTIAL_KEY = (
    r"(?P<key>(?<![A-Za-z0-9])(?:[A-Za-z0-9]{1,32}[_.-]){0,6}"
    r"(?:[A-Za-z0-9]{0,32}?(?:api[_.-]?key|secret(?:[_.-]?(?:access[_.-]?)?key)?|access[_.-]?key|private[_.-]?key"
    r"|password|passwd|passphrase|token)))"
)
_CREDENTIAL_PATTERN = re.compile(
    _CREDENTIAL_KEY + r"""(?P<key_quote>\\?["'])?(?P<sep>\s*[:=]\s*)(?P<quote>\\?["'])?""",
    re.IGNORECASE,
)
_PASSWORD_KEY = re.compile(r"(?:password|passwd|passphrase)$", re.IGNORECASE)
_NON_SECRET_TOKEN_KEY = re.compile(
    r"(?:^|[_.-]|next|prev)(?:page|pagination|continuation|cursor|sync|resume|next|prev|previous)[_.-]?token$",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(r"[A-Za-z0-9._~+/=-]{8,}")
_PASSWORD_VALUE = re.compile(r"""[^\s"'`,;&<>\\\[\]{}()]{4,}""")
_QUOTED_PASSWORD_VALUE = re.compile(r"""[^"'\\\r\n]{4,}""")
_NON_SECRET_VALUES = {"none", "null", "true", "false", "undefined", "required", "optional", "string", "str"}


def _is_password_key(key: str) -> bool:
    return _PASSWORD_KEY.search(key) is not None


def _is_secret_key(key: str) -> bool:
    match = re.fullmatch(_CREDENTIAL_KEY, key, re.IGNORECASE)
    return match is not None and _NON_SECRET_TOKEN_KEY.search(key) is None


def _redact_credentials(text: str, replacement: str) -> str:
    pieces: list[str] = []
    cursor = 0
    for match in _CREDENTIAL_PATTERN.finditer(text):
        if match.start() < cursor:
            continue
        key, quote = match.group("key"), match.group("quote") or ""
        if _NON_SECRET_TOKEN_KEY.search(key):
            continue
        start = match.end()
        if _is_password_key(key):
            value = (_QUOTED_PASSWORD_VALUE if quote else _PASSWORD_VALUE).match(text, start)
            if value is None or value.group().lower() in _NON_SECRET_VALUES or value.group() == replacement:
                continue
        else:
            value = _SECRET_VALUE.match(text, start)
            if value is None:
                continue
        end = value.end()
        if match.group("key_quote"):
            # Keep quoted keys and their quoting so serialized JSON stays valid.
            pieces.extend((text[cursor:start], replacement))
        else:
            pieces.extend((text[cursor:match.start()], replacement))
            if quote and text.startswith(quote, end):
                end += len(quote)
        cursor = end
    if not pieces:
        return text
    pieces.append(text[cursor:])
    return "".join(pieces)


def _looks_like_credential(value: str) -> bool:
    return any(char.isdigit() or char in "+/=" for char in value) or (
        len(value) >= 8 and any(char.isupper() for char in value[1:]) and any(char.islower() for char in value)
    )


def _redact_auth_scheme(text: str, pattern: re.Pattern[str], replacement: str) -> str:
    def substitute(match: re.Match[str]) -> str:
        header, scheme, value = match.group("header") or "", match.group("scheme"), match.group("value")
        if header or scheme == "Bearer" or _looks_like_credential(value):
            return header + replacement
        return match.group()

    return pattern.sub(substitute, text)


def _auth_scheme_pattern(scheme: str, charset: str) -> re.Pattern[str]:
    return re.compile(
        rf"""(?P<header>\bauthorization\\?["']?\s*[:=]\s*\\?["']?)?\b(?P<scheme>{scheme})\s+(?P<value>[{charset}]+)""",
        re.IGNORECASE,
    )


class _DefaultRedactionRule(RedactionRule):
    """Built-in rule whose matching needs more than plain substitution."""

    __slots__ = ()

    def apply(self, text: str) -> str:
        if self.name == "api-key":
            return _redact_credentials(text, self.replacement)
        return _redact_auth_scheme(text, cast(re.Pattern[str], self.pattern), self.replacement)


# Structural or signed provider fields that must survive for replay.
_OPAQUE_PROVIDER_KEYS = {
    "id", "type", "role", "status", "name", "provider", "item_type", "phase", "agent", "caller",
    "cache_control", "signature", "thought_signature", "thoughtSignature", "encrypted_content",
    "encrypted_index", "anthropic_thinking_blocks", "anthropic_tool_block_type", "toolset_name",
    "server_name", "server_label", "provider_event_type", "approval_status", "data", "b64_json",
    "image_url", "continuation_token", "continuationToken",
    "vertex_anthropic_thinking_blocks", "vertex_anthropic_tool_block_type",
}
_PROVIDER_PAYLOAD_KEYS = {"input", "arguments", "args", "action", "actions", "output", "content"}


@dataclass(slots=True)
class RedactionPolicy:
    rules: list[RedactionRule]

    def redact_text(self, text: str) -> str:
        redacted = text
        for rule in self.rules:
            if isinstance(rule, _DefaultRedactionRule):
                redacted = rule.apply(redacted)
            else:
                redacted = re.sub(rule.pattern, rule.replacement, redacted)
        return redacted

    def redact_json(self, value: JsonValue | None) -> JsonValue | None:
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, list):
            return [self.redact_json(item) for item in value]  # type: ignore[list-item]
        if isinstance(value, dict):
            return {key: self._redact_field(key, item) for key, item in value.items()}  # type: ignore[dict-item]
        return value

    def _redact_field(self, key: str, value: Any) -> Any:
        if isinstance(value, str) and value and isinstance(key, str) and _is_secret_key(key):
            for rule in self.rules:
                if isinstance(rule, _DefaultRedactionRule) and rule.name == "api-key":
                    if _is_password_key(key) or len(value) >= 8:
                        return rule.replacement
        return self.redact_json(value)

    def _redact_provider_value(self, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            if stripped[:1] in {"{", "["}:
                # Serialized tool arguments must remain valid JSON.
                try:
                    parsed = json.loads(stripped)
                except ValueError:
                    pass
                else:
                    redacted = self.redact_json(parsed)
                    return value if redacted == parsed else json.dumps(redacted, ensure_ascii=False)
            return self.redact_text(value)
        if isinstance(value, list):
            return [self._redact_provider_value(item) for item in value]
        if isinstance(value, dict):
            return self._redact_provider_metadata(value)
        return value

    def _redact_provider_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        if not metadata or metadata.get("item_type") == "computer_call":
            return metadata
        redacted: dict[str, Any] = {}
        for key, value in metadata.items():
            if key in _OPAQUE_PROVIDER_KEYS or key.endswith(("_id", "_ids", "Id")):
                redacted[key] = value
            elif key in _PROVIDER_PAYLOAD_KEYS and isinstance(value, dict):
                redacted[key] = self.redact_json(value) if key != "content" else self._redact_provider_value(value)
            else:
                redacted[key] = self._redact_provider_value(value)
        return redacted

    def redact_messages(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        redacted: list[ModelMessage] = []
        for message in messages:
            parts: list[ContentPart] = []
            for part in message.parts:
                if isinstance(part, TextPart):
                    text = self.redact_text(part.text)
                    metadata = self._redact_provider_metadata(part.provider_metadata)
                    if text != part.text and metadata.get("logprobs"):
                        metadata = {**metadata, "logprobs": []}
                    parts.append(replace(part, text=text, provider_metadata=metadata))
                elif isinstance(part, ToolCallPart):
                    parts.append(replace(part, tool_call=self._redact_tool_call(part.tool_call)))
                elif isinstance(part, ToolResultPart):
                    parts.append(replace(part, tool_result=self._redact_tool_result(part.tool_result)))
                elif isinstance(part, GeneratedCodePart):
                    parts.append(replace(part, code=self.redact_text(part.code)))
                elif isinstance(part, CodeExecutionResultPart):
                    parts.append(replace(
                        part,
                        output=self.redact_text(part.output),
                        provider_metadata=self._redact_provider_metadata(part.provider_metadata),
                    ))
                elif (
                    isinstance(part, ProviderDataPart) and isinstance(part.data, dict)
                    and ("reasoning_content" in part.data or "reasoning_details" in part.data
                         or isinstance(part.data.get("reasoning"), str)
                         or part.data.get("type") in {"reasoning", "openai_multi_agent_item"})
                ):
                    parts.append(replace(part, data=self._redact_provider_value(part.data)))
                else:
                    parts.append(part)
            redacted.append(ModelMessage(role=message.role, parts=parts))
        return redacted

    def _redact_tool_call(self, call: ToolCall) -> ToolCall:
        return replace(
            call,
            input=self.redact_json(call.input),
            provider_metadata=self._redact_provider_metadata(call.provider_metadata),
        )

    def _redact_tool_result(self, result: ToolExecutionResult) -> ToolExecutionResult:
        error = result.error
        return replace(
            result,
            output=self.redact_json(result.output),
            error=replace(error, message=self.redact_text(error.message)) if error else None,
            provider_metadata=self._redact_provider_metadata(result.provider_metadata),
        )

    async def input_guardrail(self, request: InputGuardrailRequest) -> GuardrailResult:
        request.messages[:] = self.redact_messages(request.messages)
        # Redact the full retained history, including turns omitted from the
        # model's context window, before any later persistence or summary.
        session = request.context.session if request.context is not None else None
        if session is not None:
            session.messages = self.redact_messages(session.messages)
            if session.summary is not None:
                session.summary = self.redact_text(session.summary)
            if request.context is not None:
                request.context.memory_summary = session.summary
        if request.prompt is not None:
            request.prompt = self.redact_text(request.prompt)
        return GuardrailResult()

    async def output_guardrail(self, request: OutputGuardrailRequest) -> GuardrailResult:
        request.text = self.redact_text(request.text)
        request.messages[:] = self.redact_messages(request.messages)
        if request.result is not None:
            # Request snapshots include intermediate output from earlier steps.
            for step in request.result.steps:
                step.request.messages = self.redact_messages(step.request.messages)
        return GuardrailResult()


def _redaction_policies(guardrails: list[Any]) -> list[RedactionPolicy]:
    # The same instance can own both the input and output guardrails.
    owners = (getattr(guardrail, "__self__", None) for guardrail in guardrails)
    return list({id(owner): owner for owner in owners if isinstance(owner, RedactionPolicy)}.values())


def _agent_redaction_policies(agent: Agent) -> list[RedactionPolicy]:
    return _redaction_policies([*agent.input_guardrails, *agent.output_guardrails])


def _redact_tool_results(agent: Agent, results: list[Any]) -> list[Any]:
    for policy in _agent_redaction_policies(agent):
        results = [policy._redact_tool_result(result) for result in results]
    return results


def _redact_tool_messages(agent: Agent, messages: list[Any]) -> list[Any]:
    policies = _agent_redaction_policies(agent)
    if not policies:
        return messages
    redacted = []
    for message in messages:
        if message.role == "tool":
            for policy in policies:
                message = policy.redact_messages([message])[0]
        redacted.append(message)
    return redacted


def _redact_handoff(agent: Agent, handoff: Any) -> Any:
    for policy in _agent_redaction_policies(agent):
        handoff = replace(
            handoff,
            input=policy.redact_text(handoff.input) if handoff.input is not None else None,
            metadata=policy.redact_json(handoff.metadata),
        )
    return handoff


def _redact_suspension(agent: Agent, suspended: Any) -> None:
    # Output guardrails never run for a suspended segment. The pending
    # approval keeps its original arguments because resume executes them.
    for policy in _agent_redaction_policies(agent):
        suspended.messages = policy.redact_messages(list(suspended.messages))
        suspended.tool_results = [policy._redact_tool_result(result) for result in suspended.tool_results]
        for step in suspended.steps:
            step.request.messages = policy.redact_messages(step.request.messages)
            response = step.response
            if response.messages:
                response.messages = policy.redact_messages(list(response.messages))
            if response.message is not None:
                response.message = policy.redact_messages([response.message])[0]
            if response.text:
                response.text = policy.redact_text(response.text)


@dataclass(slots=True)
class BudgetGuard:
    max_steps: int | None = None
    max_tool_calls: int | None = None
    max_tool_errors: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None
    include_child_runs: bool = True

    def evaluate_state(self, state: AgentRunState) -> GuardrailResult:
        child_runs = state.child_runs if self.include_child_runs else []
        steps = state.current_step + sum(child.steps for child in child_runs)
        tool_calls = sum(len(step.tool_calls) for step in state.steps) + sum(child.tool_calls for child in child_runs)
        tool_errors = sum(1 for result in state.tool_results if result.is_error) + sum(child.tool_errors for child in child_runs)
        usage = state.usage
        input_tokens = (usage.input_tokens if usage else 0) or 0
        output_tokens = (usage.output_tokens if usage else 0) or 0
        total_tokens = (usage.total_tokens if usage else None) or input_tokens + output_tokens
        for child in child_runs:
            if child.usage is None:
                continue
            input_tokens += child.usage.input_tokens or 0
            output_tokens += child.usage.output_tokens or 0
            total_tokens += child.usage.total_tokens or (child.usage.input_tokens or 0) + (child.usage.output_tokens or 0)
        return self._evaluate_counts(
            steps=steps, tool_calls=tool_calls, tool_errors=tool_errors,
            input_tokens=input_tokens, output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

    def _evaluate_counts(
        self, *, steps: int, tool_calls: int, tool_errors: int,
        input_tokens: int, output_tokens: int, total_tokens: int,
        dispatch: bool = False,
    ) -> GuardrailResult:
        checks = (
            (self.max_steps, steps, "steps", False),
            (self.max_tool_calls, tool_calls, "tool calls", False),
            (self.max_tool_errors, tool_errors, "tool errors", False),
            (self.max_input_tokens, input_tokens, "input tokens", dispatch),
            (self.max_output_tokens, output_tokens, "output tokens", dispatch),
            (self.max_total_tokens, total_tokens, "total tokens", dispatch),
        )
        for limit, actual, label, exhausted in checks:
            if limit is not None and (actual > limit or (exhausted and actual == limit)):
                comparison = ">=" if exhausted else ">"
                return GuardrailResult(True, f"Agent run exceeded budget for {label}: {actual} {comparison} {limit}.")
        return GuardrailResult()

    async def input_guardrail(self, request: InputGuardrailRequest) -> GuardrailResult:
        return GuardrailResult()

    async def output_guardrail(self, request: OutputGuardrailRequest) -> GuardrailResult:
        if request.result is None:
            return GuardrailResult()
        steps: list[AgentRunStep] = []
        for index, step in enumerate(request.result.steps, start=1):
            response_messages = step.response.messages or ([step.response.message] if step.response.message else [])
            tool_calls = [
                part.tool_call
                for message in response_messages
                for part in message.parts
                if isinstance(part, ToolCallPart)
            ]
            steps.append(
                AgentRunStep(
                    index=index,
                    status="completed",
                    tool_calls=tool_calls,
                    usage=step.response.usage,
                    messages=list(response_messages),
                )
            )
        from ._agent_run_state import _child_runs_from_tool_results

        state = AgentRunState(
            run_id=request.run_id,
            agent_name=request.agent_name,
            provider="",
            model_id="",
            status="completed",
            session_id=request.session_id,
            current_step=len(steps),
            steps=steps,
            tool_results=list(request.result.tool_results),
            child_runs=_child_runs_from_tool_results(request.result.tool_results, request.run_id),
            usage=request.result.usage,
            output_text=request.text,
            finish_reason=request.result.finish_reason,
        )
        return self.evaluate_state(state)


@dataclass(slots=True)
class ApprovalPolicyOptions:
    preset: ApprovalPolicyPreset = "review_sensitive"
    sensitive_tool_names: list[str] = field(default_factory=list)
    allow_tool_names: list[str] = field(default_factory=list)
    deny_tool_names: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SafetyPolicy:
    preset: SafetyPolicyPreset
    approval_policy: ApprovalPolicy | None = None
    input_guardrails: list[InputGuardrail] = field(default_factory=list)
    output_guardrails: list[OutputGuardrail] = field(default_factory=list)
    tool_execution: ToolExecutionOptions | None = None
    redaction: RedactionPolicy | None = None
    budget: BudgetGuard | None = None
    run_limits: RunLimits | None = None


_SENSITIVE_TOOL_NAMES = {
    "delete",
    "delete_file",
    "write",
    "write_file",
    "exec",
    "execute",
    "shell",
    "bash",
    "terminal",
    "apply_patch",
    "deploy",
    "http",
    "request",
    "post",
}
_SENSITIVE_PERMISSIONS = {"write", "filesystem", "shell", "code-execution", "network", "external-side-effect"}
_SENSITIVE_HOSTED_CLASSES = {"computer-use", "code-execution", "remote-mcp", "toolset"}


def create_approval_policy(
    *,
    preset: ApprovalPolicyPreset = "review_sensitive",
    sensitive_tool_names: list[str] | None = None,
    allow_tool_names: list[str] | None = None,
    deny_tool_names: list[str] | None = None,
) -> ApprovalPolicy:
    extra_sensitive = {name.lower() for name in sensitive_tool_names or []}
    allow = {name.lower() for name in allow_tool_names or []}
    deny = {name.lower() for name in deny_tool_names or []}

    async def policy(request: ToolApprovalRequest) -> ApprovalDecision:
        name = request.tool_name.lower()
        if name in deny:
            return ApprovalDecision(False, f'Tool "{request.tool_name}" is denied by policy.')
        if name in allow or preset == "permissive":
            return ApprovalDecision(True)
        hosted_class = str(request.tool_metadata.get("hosted_tool_class", ""))
        high_risk = (
            name in _SENSITIVE_TOOL_NAMES
            or name in extra_sensitive
            or any(permission in _SENSITIVE_PERMISSIONS for permission in request.tool_permissions)
            or hosted_class in _SENSITIVE_HOSTED_CLASSES
            or bool(request.tool_metadata.get("requires_approval"))
        )
        if preset == "locked_down" or high_risk:
            reason = f'Tool "{request.tool_name}" requires explicit approval under {preset}.'
            if preset == "review_sensitive" and request.tool_source != "hosted":
                return _ReviewDecision(False, reason, suspend=True)
            return ApprovalDecision(False, reason)
        return ApprovalDecision(True)

    return policy


def create_redaction_policy(
    *,
    rules: list[RedactionRule] | None = None,
    include_emails: bool = False,
    replacement: str = "[REDACTED]",
) -> RedactionPolicy:
    default_rules = [
        _DefaultRedactionRule(_auth_scheme_pattern("bearer", "A-Za-z0-9._~+/=-"), replacement, "bearer-token"),
        _DefaultRedactionRule(_auth_scheme_pattern("basic", "A-Za-z0-9+/=_-"), replacement, "basic-auth"),
        _DefaultRedactionRule(_CREDENTIAL_PATTERN, replacement, "api-key"),
        RedactionRule(
            r"(?<![A-Za-z0-9_-])sk-(?:(?:proj|svcacct|admin|ant|or)-[A-Za-z0-9_-]{16,}"
            r"|(?=[A-Za-z0-9_-]*[0-9])[A-Za-z0-9_-]{20,})",
            replacement.replace("\\", "\\\\"), "secret-key",
        ),
    ]
    if include_emails:
        default_rules.append(RedactionRule(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", replacement, "email"))
    return RedactionPolicy([*default_rules, *(rules or [])])


def create_budget_guard(
    *,
    max_steps: int | None = None,
    max_tool_calls: int | None = None,
    max_tool_errors: int | None = None,
    max_input_tokens: int | None = None,
    max_output_tokens: int | None = None,
    max_total_tokens: int | None = None,
    include_child_runs: bool = True,
) -> BudgetGuard:
    return BudgetGuard(
        max_steps=max_steps,
        max_tool_calls=max_tool_calls,
        max_tool_errors=max_tool_errors,
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
        max_total_tokens=max_total_tokens,
        include_child_runs=include_child_runs,
    )


def create_safety_policy(
    *,
    preset: SafetyPolicyPreset = "review_sensitive",
    approval: ApprovalPolicy | ApprovalPolicyOptions | bool | None = None,
    redaction: RedactionPolicy | bool | None = None,
    budget: BudgetGuard | bool | None = None,
    tool_execution: ToolExecutionOptions | None = None,
    input_guardrails: list[InputGuardrail] | None = None,
    output_guardrails: list[OutputGuardrail] | None = None,
) -> SafetyPolicy:
    if approval is False:
        approval_policy = None
    elif isinstance(approval, ApprovalPolicyOptions):
        approval_policy = create_approval_policy(
            preset=approval.preset,
            sensitive_tool_names=approval.sensitive_tool_names,
            allow_tool_names=approval.allow_tool_names,
            deny_tool_names=approval.deny_tool_names,
        )
    elif callable(approval):
        approval_policy = approval
    else:
        approval_policy = create_approval_policy(preset=preset)

    redaction_policy = None if redaction is False else redaction if isinstance(redaction, RedactionPolicy) else create_redaction_policy()
    budget_guard = None if budget is False else budget if isinstance(budget, BudgetGuard) else create_budget_guard()
    policy_input_guardrails = list(input_guardrails or [])
    policy_output_guardrails = list(output_guardrails or [])
    if redaction_policy is not None:
        policy_input_guardrails.append(redaction_policy.input_guardrail)
        policy_output_guardrails.append(redaction_policy.output_guardrail)
    if budget_guard is not None:
        policy_input_guardrails.append(budget_guard.input_guardrail)
        policy_output_guardrails.append(budget_guard.output_guardrail)
    run_limits = None
    if budget_guard is not None and (budget_guard.max_steps is not None or budget_guard.max_tool_calls is not None):
        run_limits = RunLimits(
            max_steps=budget_guard.max_steps,
            max_tool_calls=budget_guard.max_tool_calls,
            max_wall_time_ms=None,
            max_handoffs=None,
        )
    return SafetyPolicy(
        preset=preset,
        approval_policy=approval_policy,
        input_guardrails=policy_input_guardrails,
        output_guardrails=policy_output_guardrails,
        tool_execution=tool_execution,
        redaction=redaction_policy,
        budget=budget_guard,
        run_limits=run_limits,
    )


def _tightest_limit(current: int | None, policy: int | None) -> int | None:
    if current is None:
        return policy
    if policy is None:
        return current
    return min(current, policy)


def apply_safety_policy_to_agent(agent: Agent, policy: SafetyPolicy) -> Agent:
    approval_policy = policy.approval_policy or agent.approval_policy
    if policy.approval_policy is not None and agent.approval_policy is not None:
        approval_policy = _combine_approval_policies(policy.approval_policy, agent.approval_policy)
    input_guardrails = [*agent.input_guardrails, *policy.input_guardrails]
    output_guardrails = [*agent.output_guardrails, *policy.output_guardrails]
    metadata: dict[str, Any] = {**agent.metadata, "safety_policy": policy.preset}
    policy_limits = policy.run_limits or RunLimits(
        max_steps=None,
        max_tool_calls=None,
        max_wall_time_ms=None,
        max_handoffs=None,
    )
    run_limits = RunLimits(
        max_steps=_tightest_limit(agent.run_limits.max_steps, policy_limits.max_steps),
        max_tool_calls=_tightest_limit(agent.run_limits.max_tool_calls, policy_limits.max_tool_calls),
        max_wall_time_ms=_tightest_limit(agent.run_limits.max_wall_time_ms, policy_limits.max_wall_time_ms),
        max_handoffs=_tightest_limit(agent.run_limits.max_handoffs, policy_limits.max_handoffs),
    )
    return replace(
        agent,
        approval_policy=approval_policy,
        input_guardrails=input_guardrails,
        output_guardrails=output_guardrails,
        tool_execution=policy.tool_execution if policy.tool_execution is not None else agent.tool_execution,
        run_limits=run_limits,
        metadata=metadata,
    )
