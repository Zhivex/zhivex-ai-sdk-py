"""Migrated builtin errors are SDK errors and keep their builtin behavior."""

from __future__ import annotations

import ast
import copy
import pickle
from pathlib import Path

import pytest

import zhivex_ai
from zhivex_ai import (
    Agent,
    GenerateResult,
    GuardrailTripwireTriggered,
    ModelMessage,
    ToolCall,
    ToolExecutionOptions,
    ToolGuardrailTripwireTriggered,
    ZhivexAIError,
    create_agent_run_tree_snapshot,
    create_in_memory_agent_run_store,
    create_mock_language_model,
    create_mock_tool,
    generate_text,
    run_agent,
    skill,
    tool_call_part,
)
from zhivex_ai.cli import load_agent, main
from zhivex_ai.errors import ValidationError, _CompatRuntimeError, _CompatValueError
from zhivex_ai.evals import run_agent_evaluation
from zhivex_ai.gateway import _attempt_error_type, _normalize_error
from zhivex_ai.integrations.protocols import ProtocolLimits
from zhivex_ai.runtime import is_retryable_error, with_retry
from zhivex_ai.transport import _serialize_sse_error

PACKAGE = Path(zhivex_ai.__file__).parent
# Internal control flow, an unreachable invariant, and a simulated user tool failure.
REMAINING = {
    ("runtime.py", "RuntimeError"),
    ("providers/_gemini_voices.py", "ValueError"),
    ("agent_evaluation.py", "RuntimeError"),
}
PAIRS = [(_CompatRuntimeError, RuntimeError), (_CompatValueError, ValueError)]


def _assert_compat(error: BaseException, builtin: type[Exception]) -> None:
    assert isinstance(error, ZhivexAIError)
    assert isinstance(error, builtin)
    assert not isinstance(error, ValidationError)
    assert type(error).__name__ == builtin.__name__


def _tool_call() -> GenerateResult:
    call = ToolCall(id="call_1", name="lookup", input={})
    return GenerateResult(
        messages=[ModelMessage(role="assistant", parts=[tool_call_part(call)])], finish_reason="tool-calls"
    )


def test_no_user_facing_builtin_errors_remain() -> None:
    found: set[tuple[str, str]] = set()
    for path in PACKAGE.rglob("*.py"):
        relative = path.relative_to(PACKAGE).as_posix()
        if relative.startswith("official_skills/"):
            continue
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            target = node.func if isinstance(node, ast.Call) else node.exc if isinstance(node, ast.Raise) else None
            if isinstance(target, ast.Name) and target.id in {"RuntimeError", "ValueError"}:
                found.add((relative, target.id))
    assert found == REMAINING


@pytest.mark.parametrize(("compat", "builtin"), PAIRS)
def test_compat_errors_keep_builtin_reporting(compat: type[Exception], builtin: type[Exception]) -> None:
    for message in ("boom", "connection reset", "service unavailable"):
        error, original = compat(message), builtin(message)
        assert str(error) == str(original)
        assert repr(error) == repr(original)
        assert _serialize_sse_error(error) == _serialize_sse_error(original)
        assert is_retryable_error(error) is is_retryable_error(original) is False
        assert _attempt_error_type(error) == _attempt_error_type(original)
        assert _normalize_error(error).retryable == _normalize_error(original).retryable
        for clone in (pickle.loads(pickle.dumps(error)), copy.copy(error), copy.deepcopy(error)):
            assert type(clone) is compat
            assert str(clone) == message


async def test_compat_errors_are_not_retried() -> None:
    calls = 0

    async def operation() -> None:
        nonlocal calls
        calls += 1
        raise _CompatRuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await with_retry(operation, max_retries=3, retry_backoff_ms=0)
    assert calls == 1


def test_value_errors_are_sdk_errors() -> None:
    for operation in (lambda: skill(), lambda: ProtocolLimits(max_alias_chars=0), lambda: load_agent("invalid")):
        with pytest.raises(ValueError) as raised:
            operation()
        _assert_compat(raised.value, ValueError)


async def test_async_value_errors_are_sdk_errors() -> None:
    with pytest.raises(ValueError) as raised:
        await create_agent_run_tree_snapshot(create_in_memory_agent_run_store(), "missing")
    _assert_compat(raised.value, ValueError)
    with pytest.raises(ValueError) as raised:
        await run_agent_evaluation(agent=Agent(name="a", model=create_mock_language_model()), dataset=[])
    _assert_compat(raised.value, ValueError)


@pytest.mark.parametrize("parallel", [False, True])
async def test_tool_failures_are_sdk_errors(parallel: bool) -> None:
    with pytest.raises(RuntimeError, match="failed") as raised:
        await generate_text(
            model=create_mock_language_model(responses=[_tool_call()]),
            prompt="go",
            tools={"lookup": create_mock_tool("lookup", errors=["nope"])},
            max_steps=2,
            tool_execution=ToolExecutionOptions(parallel=parallel, stop_on_error=True),
        )
    _assert_compat(raised.value, RuntimeError)


async def test_agent_failures_are_sdk_errors() -> None:
    with pytest.raises(RuntimeError, match="no responses left") as raised:
        await run_agent(agent=Agent(name="a", model=create_mock_language_model(responses=[])), prompt="go")
    _assert_compat(raised.value, RuntimeError)


def test_guardrail_errors_are_sdk_errors() -> None:
    for error_type in (GuardrailTripwireTriggered, ToolGuardrailTripwireTriggered):
        assert issubclass(error_type, ZhivexAIError) and issubclass(error_type, RuntimeError)
    assert str(GuardrailTripwireTriggered(stage="input", guardrail_name="g")) == 'Agent input guardrail "g" triggered.'


def test_cli_still_reports_migrated_errors(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "invalid", "--prompt", "hi"]) == 2
    assert "module:attribute" in capsys.readouterr().err
