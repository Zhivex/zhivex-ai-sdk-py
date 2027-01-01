"""Regression tests for prompted structured output and JSON Schema validation."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict
from pydantic import ValidationError as PydanticValidationError

from tests.contracts.test_tier1_provider_contracts import FakeResponse, ProviderContractCase, _contract_cases, _fake_fetch
from tests.test_generation_reliability import CAPABILITIES, ScriptedModel, _fetch, _run, _tool_call_payload
from zhivex_ai import (
    Agent, ParseError, ValidationError, create_text_message, generate_object, generate_text, run_agent,
    stream_object, tool,
)
from zhivex_ai.experimental import create_openrouter
from zhivex_ai.schema import create_schema_adapter
from zhivex_ai.types import GenerateResult, ModelMessage, ToolCall, ToolCallPart

VALID = '{"city":"Buenos Aires","summary":"contract ok"}'
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "summary": {"type": "string"}},
    "required": ["city", "summary"],
    "additionalProperties": False,
}


class Forecast(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: str
    summary: str


def _model(text: str = VALID, *, native: bool = False) -> ScriptedModel:
    model = ScriptedModel(text=text)
    model.capabilities = replace(CAPABILITIES, structured_output=native)
    return model


async def _object(streaming: bool, **kwargs: Any):
    return await stream_object(**kwargs).collect() if streaming else await generate_object(**kwargs)


def _sent(model: ScriptedModel) -> str:
    return "\n".join(part.text for message in model.requests[0].messages for part in message.parts)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("schema", [Forecast, SCHEMA])
@pytest.mark.parametrize("source", [{"prompt": "weather"}, {"messages": [create_text_message("user", "weather")]}])
async def test_prompted_mode_sends_schema(streaming, schema, source):
    model = _model()
    result = await _object(
        streaming, model=model, schema=schema, schema_name="forecast", schema_description="Daily weather", **source,
    )
    assert result.object_mode == "prompted"
    sent = _sent(model)
    assert "Structured output name: forecast." in sent
    assert "Structured output description: Daily weather" in sent
    assert json.loads(sent.splitlines()[-1]) == create_schema_adapter(schema).json_schema()


async def test_native_mode_leaves_prompt_unchanged():
    model = _model(native=True)
    await generate_object(model=model, schema=Forecast, prompt="weather")
    assert _sent(model) == "weather"
    assert model.requests[0].structured_output is not None


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("text", [f"```json\n{VALID}\n```", f"  ```\n{VALID}\n```\n", f"```JSON\r\n{VALID}\r\n```", f"```{VALID}```"])
async def test_fenced_json_is_accepted(streaming, text):
    result = await _object(streaming, model=_model(text), schema=Forecast, prompt="weather")
    assert result.object.city == "Buenos Aires"
    assert result.text == text


@pytest.mark.parametrize("text", ["```json\nnope\n```", f"Here you go:\n```json\n{VALID}\n```"])
async def test_invalid_json_still_raises_parse_error(text):
    with pytest.raises(ParseError):
        await generate_object(model=_model(text), schema=Forecast, prompt="weather")


@pytest.mark.parametrize("streaming", [False, True])
async def test_unknown_mode_is_rejected_before_dispatch(streaming):
    model = _model(native=True)
    with pytest.raises(ValidationError, match="mode"):
        await _object(streaming, model=model, schema=Forecast, prompt="weather", mode="nativ")
    assert model.requests == []


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("schema", [Forecast, SCHEMA])
async def test_schema_mismatch_raises_sdk_validation_error(streaming, schema):
    with pytest.raises(ValidationError, match="does not match the requested schema") as caught:
        await _object(streaming, model=_model('{"city": 1}'), schema=schema, prompt="weather")
    assert isinstance(caught.value, ValueError)
    if schema is Forecast:
        assert isinstance(caught.value.__cause__, PydanticValidationError)


async def test_agent_typed_output_shares_parsing():
    agent = Agent(name="a", model=_model(f"```json\n{VALID}\n```"), output_type=SCHEMA)
    assert (await run_agent(agent=agent, prompt="weather")).output == json.loads(VALID)
    with pytest.raises(ValidationError):
        await run_agent(agent=Agent(name="a", model=_model("{}"), output_type=SCHEMA), prompt="weather")


@pytest.mark.parametrize("case", _contract_cases(), ids=lambda case: case.provider_name)
async def test_providers_receive_prompted_schema_and_validate(case: ProviderContractCase):
    requests: list[dict[str, Any]] = []
    model = case.create_provider(_fake_fetch(case, requests))(case.model_id)
    schema = {**SCHEMA, "title": "marker-schema"}
    result = await generate_object(model=model, schema=schema, prompt="weather", mode="prompted")
    assert result.object == json.loads(VALID)
    assert "marker-schema" in json.dumps(requests[0]["json"])
    for mode in ("native", "prompted"):
        with pytest.raises(ValidationError, match='missing required property "wind"'):
            await generate_object(model=model, schema={**SCHEMA, "required": ["wind"]}, prompt="weather", mode=mode)


@pytest.mark.parametrize(("mode", "expected"), [("auto", "native"), ("prompted", "prompted")])
async def test_openrouter_auto_mode_sends_schema(mode, expected):
    requests: list[dict[str, Any]] = []
    payload = {"choices": [{"message": {"role": "assistant", "content": VALID}, "finish_reason": "stop"}]}
    model = create_openrouter(api_key="test", fetch=_fetch(FakeResponse(200, payload=payload), requests=requests))
    result = await generate_object(model=model.native.language_model("openai/gpt-6.2-sol"), schema=SCHEMA, prompt="weather", mode=mode)
    assert result.object_mode == expected
    assert "additionalProperties" in json.dumps(requests[0])


@pytest.mark.parametrize("case", _contract_cases(), ids=lambda case: case.provider_name)
async def test_providers_reject_invalid_tool_arguments(case: ProviderContractCase):
    executed: list[Any] = []
    model = case.create_provider(_fetch(FakeResponse(200, payload=_tool_call_payload("openai" if case.provider_name == "meta" else case.response_family))))(case.model_id)
    tools = {"lookup": tool(name="lookup", schema=SCHEMA, execute=executed.append)}
    with pytest.raises(ValidationError, match='Invalid input for tool "lookup"'):
        await generate_text(model=model, prompt="weather", tools=tools)
    assert executed == []


@pytest.mark.parametrize("streaming", [False, True])
async def test_valid_tool_arguments_pass_through_unchanged(streaming):
    class Model(ScriptedModel):
        def _next(self, request):
            return [replace(call, input={"city": "Madrid", "summary": "ok"}) for call in super()._next(request)]

    executed: list[Any] = []
    tools = {"lookup": tool(name="lookup", schema=SCHEMA, execute=executed.append)}
    await _run(streaming, model=Model(["lookup"]), prompt="weather", tools=tools, max_steps=2)
    assert executed == [{"city": "Madrid", "summary": "ok"}]


async def test_agent_tool_arguments_are_validated():
    class Model(ScriptedModel):
        async def generate(self, request):
            call = ToolCall(id="1", name="lookup", input={"city": 3})
            return GenerateResult(messages=[ModelMessage(role="assistant", parts=[ToolCallPart(tool_call=call)])])

    agent = Agent(name="a", model=Model(), tools={"lookup": tool(name="lookup", schema=SCHEMA, execute=lambda input: 1)})
    with pytest.raises(ValidationError, match="Invalid input"):
        await run_agent(agent=agent, prompt="weather")


TREE = {"type": "object", "$defs": {"n/1": {"$ref": "#"}}, "properties": {"child": {"$ref": "#/$defs/n~11"}}}


@pytest.mark.parametrize(("schema", "good", "bad"), [
    ({"type": "string"}, "a", 1),
    ({"type": "STRING"}, "a", 1),
    ({"type": "integer"}, 2.0, 2.5),
    ({"type": "integer"}, 2, True),
    ({"type": "number"}, 2.5, "2"),
    ({"type": "boolean"}, False, 0),
    ({"type": "null"}, None, 0),
    ({"type": "array"}, (1,), {}),
    ({"type": ["string", "null"]}, None, 1),
    ({"type": "string", "nullable": True}, None, 1),
    ({"type": "integer", "enum": [1, 2]}, 1, 3),
    ({"anyOf": [{"enum": [1]}]}, 1, True),
    ({"type": "object", "properties": {"a": {"const": {"x": [1]}}}}, {"a": {"x": [1]}}, {"a": {"x": [2]}}),
    ({"type": "string", "minLength": 2, "maxLength": 3}, "ab", "a"),
    ({"type": "string", "maxLength": 3}, "abc", "abcd"),
    ({"type": "number", "minimum": 1, "maximum": 3}, 1, 0),
    ({"type": "number", "maximum": 3}, 3, 4),
    ({"type": "number", "exclusiveMinimum": 1, "exclusiveMaximum": 3}, 2, 1),
    ({"type": "number", "exclusiveMaximum": 3}, 2, 3),
    ({"type": "number", "minimum": 1, "exclusiveMinimum": True, "maximum": 3, "exclusiveMaximum": True}, 2, 3),
    ({"type": "array", "items": {"type": "integer"}, "minItems": 1}, [1], ["1"]),
    ({"type": "array", "maxItems": 1}, [1], [1, 2]),
    ({"type": "array", "prefixItems": [{"type": "string"}], "items": False}, ["a"], ["a", 1]),
    ({"type": "array", "items": [{"type": "string"}], "additionalItems": {"type": "integer"}}, ["a", 1], ["a", "b"]),
    ({"type": "object", "required": ["a"]}, {"a": 1}, {}),
    ({"type": "object", "minProperties": 1}, {"a": 1}, {}),
    ({"properties": {"a": {"type": "string"}}}, {"a": None}, {"a": 1}),
    ({"additionalProperties": False}, {}, {"a": 1}),
    ({"additionalProperties": {"type": "integer"}}, {"a": 1}, {"a": "1"}),
    ({"allOf": [{"type": "integer"}, {"minimum": 2}]}, 2, 1),
    ({"anyOf": [{"type": "integer"}, {"type": "string"}]}, "a", None),
    ({"oneOf": [{"type": "integer"}, {"type": "number"}]}, 1, "a"),
    (TREE, {"child": {"child": {}}}, {"child": {"child": 1}}),
])
def test_json_schema_keywords(schema, good, bad):
    adapter = create_schema_adapter(schema)
    assert adapter.validate_python(good) is good
    with pytest.raises(ValidationError):
        adapter.validate_python(bad)


@pytest.mark.parametrize(("schema", "value"), [
    ({"type": "custom"}, 1),
    ({"type": "string", "minLength": "x", "pattern": "^z$", "format": "email"}, "a"),
    ({"$ref": "https://example.com/schema.json"}, 1),
    ({"$ref": "#/$defs/missing"}, 1),
    ({"$ref": "#"}, 1),
    ({"type": "object", "patternProperties": {"^a": {}}, "additionalProperties": False}, {"a": 1}),
    ({"type": "object", "required": True, "properties": []}, {}),
    ({"type": "string"}, object()),
])
def test_unsupported_or_malformed_keywords_are_ignored(schema, value):
    assert create_schema_adapter(schema).validate_python(value) is value
