from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import asdict, dataclass
from typing import Any

from ._tracing import event_run_id
from .agent_evaluation import AgentRunSnapshot, create_agent_run_snapshot, replay_agent_run
from .agent_state import AgentRunState, AgentRunStore
from .catalog import ModelCatalog
from .errors import ValidationError, _CompatRuntimeError, _CompatValueError
from .types import TokenUsage


_OTEL_ATTRIBUTES = frozenset({
    "agent.name", "gen_ai.agent.name", "gen_ai.operation.name", "gen_ai.provider.name",
    "gen_ai.request.model", "gen_ai.response.finish_reasons", "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens", "gen_ai.usage.total_tokens", "session.id", "run.id",
    "run.parent_id", "zhivex.duration_ms", "zhivex.run.status", "tool.name", "tool.source",
    "gen_ai.tool.name", "gen_ai.tool.type", "guardrail.name", "guardrail.stage",
    "guardrail.triggered", "orchestration.depth", "summary.updated", "finish.reason",
})


# The only attributes whose OpenTelemetry convention is a string array.
_OTEL_LIST_ATTRIBUTES = frozenset({"gen_ai.response.finish_reasons"})
_OTEL_MAX_LIST_ITEMS = 16


def _safe_otel_attributes(attributes: dict[str, Any]) -> dict[str, Any]:
    # Callers own the approved names/IDs. Never export arbitrary metadata or payloads.
    safe: dict[str, Any] = {}
    for key, value in attributes.items():
        if key not in _OTEL_ATTRIBUTES:
            continue
        if isinstance(value, (str, bool, int, float)):
            if not isinstance(value, str) or len(value) <= 128:
                safe[key] = value
        elif key in _OTEL_LIST_ATTRIBUTES and isinstance(value, (list, tuple)):
            items = [item for item in value[:_OTEL_MAX_LIST_ITEMS] if isinstance(item, str) and len(item) <= 128]
            if items:
                safe[key] = items
    return safe


@dataclass(slots=True)
class _SpanHandle:
    manager: Any
    span: Any

    def end(self, *, attributes: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        if self.span is not None and attributes:
            for key, value in _safe_otel_attributes(attributes).items():
                self.span.set_attribute(key, value)
        if self.span is not None and error is not None:
            # Exception messages and stack traces can contain prompts, DSNs and keys.
            self.span.set_attribute("error.type", type(error).__name__)
            try:
                from opentelemetry.trace import Status, StatusCode  # type: ignore[import-not-found]

                self.span.set_status(Status(StatusCode.ERROR))
            except Exception:
                pass
        # Passing the exception to the OTel context manager would auto-record it again.
        self.manager.__exit__(None, None, None)


class OTelAgentObserver:
    def __init__(self, tracer: Any) -> None:
        self._tracer = tracer

    def start_span(self, name: str, attributes: dict[str, Any] | None = None) -> _SpanHandle:
        manager = self._tracer.start_as_current_span(name)
        span = manager.__enter__()
        for key, value in _safe_otel_attributes(attributes or {}).items():
            span.set_attribute(key, value)
        return _SpanHandle(manager=manager, span=span)


def create_otel_agent_observer(*, tracer_name: str = "zhivex_ai.agent", version: str | None = None) -> OTelAgentObserver:
    try:
        from opentelemetry import trace  # type: ignore[import-not-found]
    except Exception as error:
        raise _CompatRuntimeError("OpenTelemetry is not installed. Install opentelemetry-api/sdk to use OTEL observability.") from error
    tracer = trace.get_tracer(tracer_name, version)
    return OTelAgentObserver(tracer)


@dataclass(slots=True)
class TokenPricing:
    input_cost_per_1k_tokens: float | None = None
    output_cost_per_1k_tokens: float | None = None
    total_cost_per_1k_tokens: float | None = None
    currency: str = "USD"
    # Unset cache rates fall back to input_cost_per_1k_tokens.
    cached_input_cost_per_1k_tokens: float | None = None
    cache_write_input_cost_per_1k_tokens: float | None = None


@dataclass(slots=True)
class CostEstimate:
    input_cost: float | None = None
    output_cost: float | None = None
    total_cost: float | None = None
    currency: str = "USD"
    usage: TokenUsage | None = None


@dataclass(slots=True)
class AgentTraceStep:
    index: int
    status: str
    tool_calls: list[dict[str, Any]]
    tool_results: int
    usage: TokenUsage | None = None
    error: str | None = None


@dataclass(slots=True)
class AgentTraceArtifact:
    run_id: str
    agent_name: str
    provider: str
    model_id: str
    status: str
    steps: list[AgentTraceStep]
    child_runs: list[dict[str, Any]]
    events: list[dict[str, Any]]
    usage: TokenUsage | None = None
    output_preview: str = ""
    output_text: str | None = None
    error: str | None = None
    cancellation_reason: str | None = None
    started_at_ms: int | None = None
    finished_at_ms: int | None = None
    duration_ms: int | None = None
    # None marks artifacts created before this count was recorded.
    tool_errors: int | None = None


@dataclass(slots=True)
class AgentTraceSummary:
    run_id: str
    agent_name: str
    provider: str
    model_id: str
    status: str
    steps: int
    child_runs: int
    tool_calls: int
    tool_errors: int
    usage: TokenUsage | None = None
    cost: CostEstimate | None = None
    error: str | None = None
    duration_ms: int | None = None


@dataclass(slots=True)
class AgentRunTreeNode:
    run_id: str
    agent_name: str
    parent_run_id: str | None
    status: str
    snapshot: AgentRunSnapshot
    children: list["AgentRunTreeNode"]


@dataclass(slots=True)
class AgentRunTreeSnapshot:
    root: AgentRunTreeNode
    total_runs: int


@dataclass(slots=True)
class HierarchicalAgentTraceNode:
    trace: AgentTraceArtifact
    children: list["HierarchicalAgentTraceNode"]


@dataclass(slots=True)
class HierarchicalAgentTrace:
    root: HierarchicalAgentTraceNode
    total_runs: int


class AgentTraceCollector:
    """Bounded in-memory collector of agent events grouped by run."""

    def __init__(
        self,
        *,
        max_runs: int | None = 100,
        max_events_per_run: int | None = 4096,
        run_id: str | None = None,
    ) -> None:
        for name, limit in (("max_runs", max_runs), ("max_events_per_run", max_events_per_run)):
            if limit is not None and (type(limit) is not int or limit < 1):
                raise ValidationError(f"{name} must be a positive integer or None.")
        self._max_runs = max_runs
        self._max_events_per_run = max_events_per_run
        self._run_id = run_id
        self._last_run_id: str | None = None
        self._events: OrderedDict[str, deque[dict[str, Any]]] = OrderedDict()
        self.events_dropped = 0

    def _resolve_run_id(self, event: Any) -> str:
        if self._run_id:
            return self._run_id
        run_id = getattr(event, "run_id", None) or event_run_id.get()
        if not run_id:
            run_id = getattr(getattr(event, "checkpoint", None), "run_id", None)
        if not run_id:
            run_id = getattr(getattr(event, "error", None), "run_id", None)
        if run_id:
            self._last_run_id = str(run_id)
        # Events replayed outside the runtime follow the latest known run.
        return self._last_run_id or "unknown"

    async def __call__(self, event: Any) -> None:
        run_id = self._resolve_run_id(event)
        events = self._events.get(run_id)
        if events is None:
            events = self._events[run_id] = deque(maxlen=self._max_events_per_run)
            if self._max_runs is not None and len(self._events) > self._max_runs:
                _, evicted = self._events.popitem(last=False)
                self.events_dropped += len(evicted)
        else:
            self._events.move_to_end(run_id)
            if events.maxlen is not None and len(events) == events.maxlen:
                self.events_dropped += 1
        events.append({"type": getattr(event, "type", event.__class__.__name__), "event": event})

    def get_events(self, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id is not None:
            return list(self._events.get(run_id, ()))
        return [event for events in self._events.values() for event in events]

    def reset(self, run_id: str | None = None) -> None:
        if run_id is None:
            self._events.clear()
            self._last_run_id = None
            self.events_dropped = 0
            return
        self._events.pop(run_id, None)
        if self._last_run_id == run_id:
            self._last_run_id = None


def create_agent_trace_collector(
    *,
    max_runs: int | None = 100,
    max_events_per_run: int | None = 4096,
    run_id: str | None = None,
) -> AgentTraceCollector:
    return AgentTraceCollector(max_runs=max_runs, max_events_per_run=max_events_per_run, run_id=run_id)


def create_agent_trace_artifact(
    state: AgentRunState,
    *,
    include_messages: bool = False,
    include_tool_inputs: bool = False,
    output_preview_length: int = 500,
) -> AgentTraceArtifact:
    steps = [
        AgentTraceStep(
            index=step.index,
            status=step.status,
            tool_calls=[
                {
                    "id": tool_call.id,
                    "name": tool_call.name,
                    **({"input": tool_call.input} if include_tool_inputs else {}),
                }
                for tool_call in step.tool_calls
            ],
            tool_results=len(step.tool_results),
            usage=step.usage,
            error=step.error,
        )
        for step in state.steps
    ]
    replay = replay_agent_run(state)
    duration_ms = (
        max(0, state.finished_at_ms - state.started_at_ms)
        if state.started_at_ms is not None and state.finished_at_ms is not None
        else None
    )
    return AgentTraceArtifact(
        run_id=state.run_id,
        agent_name=state.agent_name,
        provider=state.provider,
        model_id=state.model_id,
        status=state.status,
        steps=steps,
        child_runs=[
            {
                "run_id": child.run_id,
                "agent_name": child.agent_name,
                "parent_run_id": child.parent_run_id,
                "status": child.status,
                "tool_name": child.tool_name,
            }
            for child in state.child_runs
        ],
        events=[asdict(event) for event in replay.timeline],
        usage=state.usage,
        output_preview=state.output_text[:output_preview_length],
        output_text=state.output_text if include_messages else None,
        error=state.error,
        cancellation_reason=state.cancellation_reason,
        started_at_ms=state.started_at_ms,
        finished_at_ms=state.finished_at_ms,
        duration_ms=duration_ms,
        tool_errors=sum(1 for result in state.tool_results if result.is_error),
    )


def estimate_token_cost(usage: TokenUsage | None, pricing: TokenPricing) -> CostEstimate:
    if usage is None:
        return CostEstimate(currency=pricing.currency, usage=None)
    input_cost = None
    if pricing.input_cost_per_1k_tokens is not None:
        rate = pricing.input_cost_per_1k_tokens
        remaining = usage.input_tokens or 0
        cache_cost = 0.0
        for tokens, cache_rate in (
            (usage.cached_input_tokens, pricing.cached_input_cost_per_1k_tokens),
            (usage.cache_write_input_tokens, pricing.cache_write_input_cost_per_1k_tokens),
        ):
            if tokens and cache_rate is not None:
                billed = min(max(tokens, 0), max(remaining, 0))
                remaining -= billed
                cache_cost += billed / 1000 * cache_rate
        input_cost = remaining / 1000 * rate + cache_cost
    output_cost = (
        (usage.output_tokens or 0) / 1000 * pricing.output_cost_per_1k_tokens
        if pricing.output_cost_per_1k_tokens is not None
        else None
    )
    total_cost = None
    if pricing.total_cost_per_1k_tokens is not None:
        total_cost = (usage.total_tokens or (usage.input_tokens or 0) + (usage.output_tokens or 0)) / 1000 * pricing.total_cost_per_1k_tokens
    elif input_cost is not None or output_cost is not None:
        total_cost = (input_cost or 0) + (output_cost or 0)
    return CostEstimate(input_cost=input_cost, output_cost=output_cost, total_cost=total_cost, currency=pricing.currency, usage=usage)


def estimate_agent_run_cost(state: AgentRunState, pricing: TokenPricing | ModelCatalog) -> CostEstimate:
    if isinstance(pricing, ModelCatalog):
        entry = pricing.find(state.provider, state.model_id)
        rate = entry.cost_per_1k_tokens if entry is not None else None
        return estimate_token_cost(state.usage, TokenPricing(total_cost_per_1k_tokens=rate))
    return estimate_token_cost(state.usage, pricing)


def summarize_agent_trace(state_or_trace: AgentRunState | AgentTraceArtifact, *, pricing: TokenPricing | ModelCatalog | None = None) -> AgentTraceSummary:
    if isinstance(state_or_trace, AgentTraceArtifact):
        usage = state_or_trace.usage
        cost = None
        if pricing is not None:
            synthetic = AgentRunState(
                run_id=state_or_trace.run_id,
                agent_name=state_or_trace.agent_name,
                provider=state_or_trace.provider,
                model_id=state_or_trace.model_id,
                usage=usage,
            )
            cost = estimate_agent_run_cost(synthetic, pricing)
        return AgentTraceSummary(
            run_id=state_or_trace.run_id,
            agent_name=state_or_trace.agent_name,
            provider=state_or_trace.provider,
            model_id=state_or_trace.model_id,
            status=state_or_trace.status,
            steps=len(state_or_trace.steps),
            child_runs=len(state_or_trace.child_runs),
            tool_calls=sum(len(step.tool_calls) for step in state_or_trace.steps),
            tool_errors=(
                state_or_trace.tool_errors
                if state_or_trace.tool_errors is not None
                else sum(1 for step in state_or_trace.steps if step.error and step.tool_calls)
            ),
            usage=usage,
            cost=cost,
            error=state_or_trace.error,
            duration_ms=state_or_trace.duration_ms,
        )
    cost = estimate_agent_run_cost(state_or_trace, pricing) if pricing is not None else None
    duration_ms = (
        max(0, state_or_trace.finished_at_ms - state_or_trace.started_at_ms)
        if state_or_trace.started_at_ms is not None and state_or_trace.finished_at_ms is not None
        else None
    )
    return AgentTraceSummary(
        run_id=state_or_trace.run_id,
        agent_name=state_or_trace.agent_name,
        provider=state_or_trace.provider,
        model_id=state_or_trace.model_id,
        status=state_or_trace.status,
        steps=state_or_trace.current_step,
        child_runs=len(state_or_trace.child_runs),
        tool_calls=sum(len(step.tool_calls) for step in state_or_trace.steps),
        tool_errors=sum(1 for result in state_or_trace.tool_results if result.is_error),
        usage=state_or_trace.usage,
        cost=cost,
        error=state_or_trace.error,
        duration_ms=duration_ms,
    )


async def create_agent_run_tree_snapshot(store: AgentRunStore, run_id: str) -> AgentRunTreeSnapshot:
    root_state = await store.load(run_id)
    if root_state is None:
        raise _CompatValueError(f'Agent run "{run_id}" was not found.')

    async def build(state: AgentRunState) -> AgentRunTreeNode:
        children = [await build(child) for child in await store.find_by_parent_run_id(state.run_id)]
        return AgentRunTreeNode(
            run_id=state.run_id,
            agent_name=state.agent_name,
            parent_run_id=state.parent_run_id,
            status=state.status,
            snapshot=create_agent_run_snapshot(state),
            children=children,
        )

    root = await build(root_state)

    def count(node: AgentRunTreeNode) -> int:
        return 1 + sum(count(child) for child in node.children)

    return AgentRunTreeSnapshot(root=root, total_runs=count(root))


async def create_hierarchical_agent_trace(store: AgentRunStore, run_id: str) -> HierarchicalAgentTrace:
    root_state = await store.load(run_id)
    if root_state is None:
        raise _CompatValueError(f'Agent run "{run_id}" was not found.')

    async def build(state: AgentRunState) -> HierarchicalAgentTraceNode:
        children = [await build(child) for child in await store.find_by_parent_run_id(state.run_id)]
        return HierarchicalAgentTraceNode(trace=create_agent_trace_artifact(state), children=children)

    root = await build(root_state)

    def count(node: HierarchicalAgentTraceNode) -> int:
        return 1 + sum(count(child) for child in node.children)

    return HierarchicalAgentTrace(root=root, total_runs=count(root))
