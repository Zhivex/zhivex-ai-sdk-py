from __future__ import annotations

from copy import deepcopy
from datetime import date
import json
from unittest import IsolatedAsyncioTestCase, TestCase

from pydantic import BaseModel, ConfigDict

from zhivex_ai import (
    ReasoningConfig, UnsupportedFeatureError,
    create_openai, generate_grounded_text, generate_object, generate_text, stream_object, stream_text, tool, user, openai_hosted_tool,
)
from zhivex_ai.catalog import ModelPricing, default_model_catalog
from zhivex_ai.errors import ValidationError, ZhivexAIError
from zhivex_ai.types import FilePart, ImagePart, ModelGenerateInput, ModelMessage, TextPart
from tests.test_openai_provider import FakeResponse


def message(text, agent="/root", phase="final_answer"):
    result = {"type": "message", "id": text, "role": "assistant",
              "agent": {"agent_name": agent}, "content": [{"type": "output_text", "text": text}]}
    if phase is not None:
        result["phase"] = phase
    return result


def sse(events):
    return FakeResponse(200, body_text="".join("data: " + json.dumps(e) + "\n\n" for e in events))


class Lookup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str


class OpenAILatestModelTests(IsolatedAsyncioTestCase):
    async def test_astra63_audio_and_uploaded_video_use_responses(self):
        requests = []

        async def fetch(url, **kwargs):
            self.assertTrue(url.endswith("/responses"))
            requests.append(kwargs["json_body"])
            payload = {"status": "completed", "output": []}
            if kwargs.get("stream"):
                return sse([{"type": "response.completed", "response": payload}])
            return FakeResponse(200, payload=payload)

        provider = create_openai(api_key="test", fetch=fetch)
        model = provider("gpt-6.3-astra")
        self.assertTrue(model.capabilities.audio_input)
        self.assertFalse(provider("gpt-6.2-astra").capabilities.audio_input)
        audio = ModelMessage(role="user", parts=[
            FilePart(media_type="audio/mpeg", file_id="file-a"),
            FilePart(media_type="audio/wav", data="YQ=="),
            FilePart(media_type="audio/pcm", data="data:audio/pcm;base64,YWI=", provider_metadata={"sample_rate": 16000}),
        ])
        await generate_text(model=model, messages=[audio])
        self.assertEqual(requests[-1]["input"][0]["content"], [
            {"type": "input_audio", "file_id": "file-a"},
            {"type": "input_audio", "audio_url": "data:audio/wav;base64,YQ=="},
            {"type": "input_audio", "audio_url": "data:audio/pcm;base64,YWI=",
             "format": {"type": "audio/pcm", "sample_rate": 16000}},
        ])
        video = ModelMessage(role="user", parts=[FilePart(media_type="video/mp4", file_id="file-v")])
        await stream_text(
            model=provider.native.language_model("gpt-6.3-astra"), messages=[video],
            tools={"video_read": openai_hosted_tool("video_read", execution="server")},
        ).collect()
        self.assertEqual(requests[-1]["tools"], [{"type": "video_read", "execution": "server"}])
        self.assertEqual(requests[-1]["input"][0]["content"], [
            {"type": "input_video_reference", "execution": "server", "file_id": "file-v"},
        ])
        with self.assertRaises(UnsupportedFeatureError):
            await generate_text(model=provider("gpt-6.2-astra"), messages=[audio])
        with self.assertRaises(UnsupportedFeatureError):
            await generate_text(model=provider.native.language_model("gpt-6.3-astra"), messages=[audio],
                                provider_options={"api_mode": "chat"})
        with self.assertRaises(ValidationError):
            await generate_text(model=model, messages=[video])
        with self.assertRaises(ValidationError):
            await generate_text(model=model, messages=[ModelMessage(role="user", parts=[
                FilePart(media_type="audio/pcm", data="YWI=")
            ])])
        self.assertEqual(len(requests), 2)

    async def test_astra63_tier_and_persistent_reasoning_validation(self):
        requests = []

        async def fetch(url, **kwargs):
            requests.append(kwargs["json_body"])
            return FakeResponse(200, payload={"id": "resp_1", "status": "queued"})

        provider = create_openai(api_key="test", fetch=fetch)
        model_id = "gpt-6.3-astra"
        native = provider.native.language_model(model_id)
        for options in ({"service_tier": "ultrafast"}, {"reasoning": {"mode": "pro"}}):
            with self.assertRaises(UnsupportedFeatureError):
                await generate_text(model=native, prompt="test", provider_options=options)
        with self.assertRaises(UnsupportedFeatureError):
            await stream_text(model=native, prompt="test",
                              provider_options={"api_mode": "chat", "service_tier": "ultrafast"}).collect()
        reasoning = {"experimental": {"persistent": {"deadline": "24h"}}}
        body = {"model": model_id, "input": "test", "tools": [{"type": "clock"}], "reasoning": reasoning}
        responses = provider.native.responses()
        for invalid in ({"tools": []}, {"reasoning": {**reasoning, "effort": "low"}},
                        {"reasoning": {"experimental": {"persistent": {"deadline": "1h"}}}}):
            with self.assertRaises(ValidationError):
                await responses.create({**body, **invalid})
        await responses.create_background(body)
        self.assertEqual(requests, [{**body, "background": True}])

    async def test_gpt6_ignores_repeated_terminal_and_rejects_unfinished_calls(self):
        call = {"type": "function_call", "id": "fc1", "call_id": "a", "name": "lookup",
                "arguments": '{"name":"report"}'}
        response = {"status": "completed", "output": [call]}
        terminal = {"type": "response.completed", "response": response}
        executions = []

        async def fetch(url, **kwargs):
            if kwargs.get("stream"):
                return sse([terminal, terminal])
            return FakeResponse(200, payload=response)

        args = dict(model=create_openai(api_key="test", fetch=fetch)("gpt-6.2-sol"), prompt="lookup",
                    tools={"lookup": tool(name="lookup", schema=Lookup, execute=lambda arg: executions.append(arg.name))})
        stream = stream_text(**args)
        self.assertEqual([event.type async for event in stream.event_stream()].count("finish"), 1)
        await stream.collect()
        self.assertEqual(executions, ["report"])
        executions.clear()
        response["status"] = "incomplete"
        with self.assertRaises(ValidationError):
            await generate_text(**args)
        response["status"] = "completed"
        call["status"] = "incomplete"
        with self.assertRaises(ValidationError):
            await generate_text(**args)
        with self.assertRaises(ValidationError):
            await stream_text(**args).collect()
        self.assertEqual(executions, [])

    async def test_gpt6_responses_generation_streaming_tools_and_objects(self):
        tools = {"lookup": tool(name="lookup", schema=Lookup, execute=lambda arg: arg.name)}
        output = '{"name":"report"}'
        requests = []

        async def fetch(url, **kwargs):
            body = kwargs["json_body"]
            requests.append((url, body, kwargs["headers"]))
            if kwargs.get("stream"):
                return sse([{"type": "response.output_text.delta", "delta": output},
                            {"type": "response.completed", "response": {"status": "completed"}}])
            return FakeResponse(200, payload={"status": "completed", "output": [{
                "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": output}],
            }]})

        provider = create_openai(api_key="test", fetch=fetch)
        for model_id in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"):
            with self.subTest(model_id=model_id):
                model = provider(model_id)
                self.assertFalse(model.capabilities.embeddings)
                self.assertTrue(model.capabilities.vision)
                self.assertTrue(model.capabilities.web_search)
                self.assertEqual((await generate_text(model=model, prompt="report", tools=tools)).text, output)
                async with stream_text(model=model, prompt="report", tools=tools) as stream:
                    self.assertEqual((await stream.collect()).text, output)
                for url, body, _ in requests[-2:]:
                    self.assertTrue(url.endswith("/responses"))
                    self.assertEqual(body["tools"][0]["type"], "function")
                    self.assertEqual(body["tools"][0]["name"], "lookup")
                    self.assertNotIn("reasoning", body)
                tier = "fast" if model_id == "gpt-6.3-astra" else "ultrafast"
                options = {"store": False, "service_tier": tier, "prompt_cache_options": {"ttl": "12h"},
                           "include": ["web_search_call.action.sources"]}
                args = dict(model=provider.native.language_model(model_id), schema=Lookup, mode="native",
                            prompt="object", reasoning=ReasoningConfig(effort="max"), provider_options=options)
                self.assertEqual((await generate_object(**args)).object.name, "report")
                async with stream_object(**args) as streamed:
                    self.assertEqual((await streamed.collect()).object.name, "report")
                for _, body, _ in requests[-2:]:
                    self.assertEqual(body["text"]["format"]["type"], "json_schema")
                    self.assertEqual(body["reasoning"], {"effort": "max"})
                    self.assertEqual(body["service_tier"], tier)
                    self.assertEqual(body["prompt_cache_options"], {"ttl": "12h"})
                    self.assertEqual(body["include"], ["web_search_call.action.sources", "reasoning.encrypted_content"])
                self.assertEqual(options["include"], ["web_search_call.action.sources"])
                await provider.native.responses().create({"model": model_id, "input": "x", "multi_agent": {"enabled": True}})
                self.assertEqual(requests[-1][2]["OpenAI-Beta"], "responses_multi_agent=v1")

    async def test_gpt6_chat_text_stream_and_native_schema(self):
        requests = []
        output = '{"name":"chat"}'
        async def fetch(url, **kwargs):
            requests.append((url, kwargs["json_body"]))
            if kwargs.get("stream"):
                return sse([{"choices": [{"delta": {"content": output}, "finish_reason": "stop"}]},
                            {"choices": [], "usage": {"total_tokens": 11}}])
            return FakeResponse(200, payload={"choices": [{"message": {"content": output}, "finish_reason": "stop"}]})
        for model_id in ("gpt-6.1-terra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"):
            with self.subTest(model_id=model_id):
                native = create_openai(api_key="test", fetch=fetch).native.language_model(model_id)
                args = dict(model=native, max_tokens=96, provider_options={"api_mode": "chat"}, messages=[
                    ModelMessage(role="user", parts=[TextPart(text="Describe"), ImagePart(image="https://example.com/p.png"),
                                                     FilePart(file_id="file-a")])])
                self.assertEqual((await generate_object(**args, schema=Lookup, mode="native")).object.name, "chat")
                self.assertEqual(requests[-1][1]["response_format"]["type"], "json_schema")
                self.assertNotIn("reasoning_effort", requests[-1][1])
                async with stream_text(**args, reasoning=ReasoningConfig(effort="low")) as streamed:
                    result = await streamed.collect()
                self.assertEqual(result.text, output)
                self.assertEqual(result.usage.total_tokens, 11)
                self.assertEqual(requests[-1][1]["reasoning_effort"], "low")
                for url, body in requests[-2:]:
                    self.assertTrue(url.endswith("/chat/completions"))
                    self.assertEqual(body["max_completion_tokens"], 96)
                    self.assertNotIn("max_tokens", body)
                    self.assertNotIn("api_mode", body)
                    self.assertEqual(body["messages"][0]["content"][-1], {"type": "file", "file": {"file_id": "file-a"}})

    async def test_gpt6_grounded_generation_and_responses_vision(self):
        requests = []
        async def fetch(url, **kwargs):
            requests.append(kwargs["json_body"])
            if requests[-1]["model"] == "gpt-6.3-astra":
                return FakeResponse(200, payload={"status": "completed", "output": [
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "result"}]}
                ]})
            return FakeResponse(200, payload={"status": "completed", "output": [], "output_text": "result"})
        provider = create_openai(api_key="test", fetch=fetch)
        for model_id in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"):
            with self.subTest(model_id=model_id):
                await generate_text(model=provider(model_id), messages=[
                    ModelMessage(role="user", parts=[ImagePart(image="aGVsbG8=", media_type="image/png")])])
                self.assertEqual(requests[-1]["input"][0]["content"][0]["image_url"], "data:image/png;base64,aGVsbG8=")
                grounded = provider.native.grounded_language_model(model_id)
                result = await generate_grounded_text(model=grounded, prompt="source?", reasoning=ReasoningConfig(effort="high"),
                                                     provider_options={"store": False})
                self.assertEqual(result.text, "result")
                self.assertEqual(requests[-1]["tools"][0]["type"], "web_search")
                self.assertEqual(requests[-1]["reasoning"], {"effort": "high"})
                self.assertIn("reasoning.encrypted_content", requests[-1]["include"])
                count = len(requests)
                with self.assertRaises(UnsupportedFeatureError):
                    await generate_grounded_text(model=grounded, prompt="source?", reasoning=ReasoningConfig(effort="none"))
                self.assertEqual(len(requests), count)

    async def test_gpt6_tool_continuations_replay_ciphertext_and_execute_once(self):
        reason = {"type": "reasoning", "id": "rs_1", "encrypted_content": "ciphertext", "summary": []}
        call = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup",
                "arguments": '{"name":"report"}', "status": "completed"}
        final = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}
        for model_id in ("gpt-6.1-terra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"):
            for stream in (False, True):
                with self.subTest(model=model_id, stream=stream):
                    requests = []
                    executions = []
                    async def fetch(url, **kwargs):
                        requests.append(kwargs["json_body"])
                        items = [reason, call] if len(requests) == 1 else [final]
                        response = {"status": "completed", "output": items}
                        if kwargs.get("stream"):
                            events = []
                            if len(requests) == 1:
                                events.extend([
                                    {"type": "response.output_item.added", "output_index": 1, "item": {**call, "arguments": ""}},
                                    {"type": "response.output_item.done", "output_index": 1, "item": call},
                                ])
                            else:
                                events.append({"type": "response.output_text.delta", "delta": "done"})
                            return sse([*events, {"type": "response.completed", "response": response}])
                        return FakeResponse(200, payload=response)

                    native = create_openai(api_key="test", fetch=fetch).native.language_model(model_id)
                    args = dict(model=native, prompt="lookup", max_steps=2, provider_options={"store": False},
                                tools={"lookup": tool(name="lookup", schema=Lookup, execute=lambda value: executions.append(value.name))})
                    if stream:
                        async with stream_text(**args) as streamed:
                            result = await streamed.collect()
                    else:
                        result = await generate_text(**args)
                    self.assertEqual(result.text, "done")
                    self.assertEqual(executions, ["report"])
                    replay = requests[-1]["input"]
                    self.assertIn(reason, replay)
                    self.assertLess(replay.index(reason), next(i for i, item in enumerate(replay) if item["type"] == "function_call"))
                    self.assertEqual(sum(item["type"] == "function_call_output" for item in replay), 1)

    async def test_gpt6_rejects_unsupported_settings_before_http(self):
        async def fetch(*args, **kwargs):
            self.fail("unsupported operation reached the network")
        provider = create_openai(api_key="test", fetch=fetch)
        for model_id in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"):
            native = provider.native.language_model(model_id)
            for mode in ("responses", "chat"):
                invalid = [dict(temperature=0), dict(reasoning=ReasoningConfig(effort="none")),
                           dict(reasoning=ReasoningConfig(budget_tokens=16))]
                invalid_options = [{"top_p": 0.2}, {"top_logprobs": 1}, {"logprobs": False}]
                if mode == "responses":
                    invalid_options.extend([{"reasoning": {"effort": "minimal"}}, {"include": ["message.output_text.logprobs"]}])
                else:
                    invalid_options.extend([{"reasoning_effort": "minimal"}, {"tools": [{"type": "web_search"}]}])
                    invalid.append(dict(tools={"lookup": tool(name="lookup", schema=Lookup, execute=lambda arg: arg.name)}))
                for fields in invalid + [dict(provider_options=options) for options in invalid_options]:
                    options = {"api_mode": mode, **fields.get("provider_options", {})}
                    input = ModelGenerateInput(**{**fields, "provider_options": options})
                    for operation in (native.generate, native.stream):
                        with self.subTest(model_id=model_id, mode=mode, fields=fields), self.assertRaises(UnsupportedFeatureError):
                            await operation(input)
            with self.assertRaises(UnsupportedFeatureError):
                await provider.native.responses().create({"model": model_id, "temperature": 0})
        for unprofiled in ("gpt-6.3", "gpt-6.3-sol", "gpt-6.3-astra-preview", "gpt-6.2", "gpt-6.2-terra", "gpt-6.2-astra-preview", "gpt-6.2-sol-2026-11-17"):
            model = provider(unprofiled)
            self.assertFalse(model.capabilities.tools)
            self.assertFalse(model.capabilities.reasoning)
            with self.assertRaises(UnsupportedFeatureError):
                await generate_text(model=model, prompt="hi", reasoning=ReasoningConfig(effort="low"))

    async def test_ordinary_final_phase_without_agent_preserves_generation_and_stream_text(self):
        final = {"type": "message", "id": "ordinary-final", "role": "assistant",
                 "phase": "final_answer", "content": [{"type": "output_text", "text": "OPENAI_SMOKE_OK."}]}
        for model_id in ("gpt-5.6-luna", "gpt-6-luna"):
            async def fetch(url, **kwargs):
                if kwargs.get("stream"):
                    return sse([
                        {"type": "response.output_item.added", "output_index": 0, "item": {**final, "content": []}},
                        {"type": "response.output_text.delta", "output_index": 0, "delta": "OPENAI_SMOKE_OK."},
                        {"type": "response.output_item.done", "output_index": 0, "item": final},
                        {"type": "response.completed", "response": {"status": "completed", "output": [final]}},
                    ])
                return FakeResponse(200, payload={"status": "completed", "output": [final]})
            with self.subTest(model=model_id):
                model = create_openai(api_key="test", fetch=fetch)(model_id)
                self.assertEqual((await generate_text(model=model, prompt="test")).text, "OPENAI_SMOKE_OK.")
                async with stream_text(model=model, prompt="test") as stream:
                    self.assertEqual((await stream.collect()).text, "OPENAI_SMOKE_OK.")

    async def test_each_new_model_generates_and_streams(self):
        for model_id in ("gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"):
            requests = []
            async def fetch(url, **kwargs):
                requests.append((url, kwargs["json_body"]))
                if kwargs.get("stream"):
                    return sse([{"type": "response.output_text.delta", "delta": "ok"},
                                {"type": "response.completed", "response": {"status": "completed"}}])
                return FakeResponse(200, payload={"status": "completed", "output": [
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}]})
            with self.subTest(model=model_id):
                model = create_openai(api_key="test", fetch=fetch)(model_id)
                self.assertEqual((await generate_text(model=model, prompt="test")).text, "ok")
                async with stream_text(model=model, prompt="test") as result:
                    self.assertEqual((await result.collect()).text, "ok")
                self.assertTrue(all(url.endswith("/responses") and body["model"] == model_id for url, body in requests))

    async def test_model_guards_apply_before_fetch_in_all_request_paths(self):
        async def fetch(*args, **kwargs):
            self.fail("invalid request reached network")
        provider = create_openai(api_key="test", fetch=fetch)
        cases = [("gpt-6.1-sol", "none"), ("gpt-6.1-sol-2026-09-29", "minimal"),
                 ("gpt-6-sol", "minimal"), ("gpt-6-luna", "minimal")]
        for model_id, effort in cases:
            with self.subTest(model=model_id, effort=effort):
                input = ModelGenerateInput(messages=[], reasoning=ReasoningConfig(effort=effort))
                with self.assertRaises(UnsupportedFeatureError):
                    await provider.native.language_model(model_id).generate(input)
                with self.assertRaises(UnsupportedFeatureError):
                    await provider.native.language_model(model_id).stream(input)
                with self.assertRaises(UnsupportedFeatureError):
                    await provider.native.responses().create({"model": model_id, "input": "x", "reasoning": {"effort": effort}})

    async def test_sampling_allowed_only_with_supported_none_effort(self):
        requests = []
        async def fetch(url, **kwargs):
            requests.append(kwargs["json_body"])
            return FakeResponse(200, payload={"output": []})
        provider = create_openai(api_key="test", fetch=fetch)
        for model_id in ("gpt-6-sol", "gpt-6-luna", "gpt-6.1-terra"):
            await generate_text(model=provider(model_id), prompt="x", temperature=0.2, reasoning=ReasoningConfig(effort="none"))
            self.assertEqual(requests[-1]["temperature"], 0.2)
            self.assertEqual(requests[-1]["reasoning"]["effort"], "none")
            with self.assertRaises(UnsupportedFeatureError):
                await generate_text(model=provider(model_id), prompt="x", temperature=0.2)
            with self.assertRaises(UnsupportedFeatureError):
                await generate_text(model=provider(model_id), prompt="x", temperature=0.2, reasoning=ReasoningConfig(effort="high"))
        for options in ({"reasoning": {"effort": "none"}}, {"top_p": 0.8}, {"prompt_cache_retention": "24h"}):
            with self.assertRaises(UnsupportedFeatureError):
                await generate_text(model=provider.native.language_model("gpt-6.1-sol"), prompt="x", provider_options=options)
        self.assertEqual(len(requests), 3)

    async def test_multiagent_final_only_and_lossless_replay(self):
        requests = []
        items = [message("worker", "/root/worker"), message("working", phase="commentary"),
                 message("ambiguous", phase=None),
                 {"type": "message", "id": "missing-context", "role": "assistant", "content": [{"type": "output_text", "text": "unattributed"}]},
                 {"type": "message", "id": "missing-agent", "role": "assistant", "phase": "final_answer", "content": [{"type": "output_text", "text": "unknown agent"}]},
                 {"type": "multi_agent_call", "id": "spawn", "action": "spawn_agent", "agent": {"agent_name": "/root"}},
                 {"type": "multi_agent_call_output", "id": "spawn-out", "output": [], "agent": {"agent_name": "/root"}},
                 {"type": "agent_message", "agent": {"agent_name": "/root"}, "content": [{"type": "encrypted_content", "encrypted_content": "opaque"}]},
                 message("final")]
        async def fetch(url, **kwargs):
            requests.append(deepcopy(kwargs))
            return FakeResponse(200, payload={"status": "completed", "output": deepcopy(items)})
        model = create_openai(api_key="test", fetch=fetch).native.language_model("gpt-6.1-sol")
        options = {"multi_agent": {"enabled": True}, "store": False}
        result = await generate_text(model=model, prompt="work", provider_options=options)
        self.assertEqual(result.text, "final")
        self.assertFalse(any(p.type == "tool-call" for m in result.messages for p in m.parts))
        await generate_text(model=model, messages=[*result.messages, user("continue")], provider_options=options)
        self.assertEqual(requests[0]["headers"]["OpenAI-Beta"], "responses_multi_agent=v1")
        self.assertEqual(requests[1]["json_body"]["input"][1:-1], items)
        self.assertEqual(options, {"multi_agent": {"enabled": True}, "store": False})

    async def test_stream_multiagent_filters_text_executes_functions_once_and_replays(self):
        requests, executed = [], []
        call = {"type": "function_call", "id": "fc", "call_id": "lookup-1", "name": "lookup",
                "arguments": '{"name":"project"}', "agent": {"agent_name": "/root/worker"}}
        root = message("final")
        async def fetch(url, **kwargs):
            requests.append(deepcopy(kwargs))
            if not kwargs.get("stream"):
                return FakeResponse(200, payload={"status": "completed", "output": [root]})
            if len(requests) == 1:
                return sse([
                    {"type": "response.output_item.added", "output_index": 0, "item": message("", "/root/worker")},
                    {"type": "response.output_text.delta", "output_index": 0, "delta": "private worker"},
                    {"type": "response.output_item.done", "output_index": 0, "item": message("private worker", "/root/worker")},
                    {"type": "response.output_item.added", "output_index": 1, "item": call},
                    {"type": "response.output_item.done", "output_index": 1, "item": call},
                    {"type": "response.completed", "response": {"status": "completed"}},
                ])
            return sse([
                {"type": "response.output_item.added", "output_index": 0, "item": message("working", phase="commentary")},
                {"type": "response.output_text.delta", "output_index": 0, "delta": "working"},
                {"type": "response.output_item.done", "output_index": 0, "item": message("working", phase="commentary")},
                {"type": "response.output_item.added", "output_index": 1, "item": root},
                {"type": "response.output_text.delta", "output_index": 1, "delta": "final"},
                {"type": "response.output_item.done", "output_index": 1, "item": root},
                {"type": "response.completed", "response": {"status": "completed"}},
            ])
        def execute(input):
            executed.append(input.name)
            return {"status": "ok"}
        model = create_openai(api_key="test", fetch=fetch).native.language_model("gpt-6.1-sol")
        options = {"multi_agent": {"enabled": True}, "store": False}
        async with stream_text(model=model, prompt="work", provider_options=options,
                               tools={"lookup": tool(name="lookup", schema=Lookup, execute=execute)}, max_steps=3) as stream:
            result = await stream.collect()
        self.assertEqual(result.text, "final")
        self.assertEqual(executed, ["project"])
        self.assertEqual(sum(i.get("type") == "function_call" for i in requests[1]["json_body"]["input"]), 1)
        self.assertEqual(sum(i.get("type") == "function_call_output" for i in requests[1]["json_body"]["input"]), 1)
        # Replaying a collected stream must not duplicate final text as an ordinary assistant message.
        await model.generate(ModelGenerateInput(messages=result.messages, provider_options=options))
        replayed = requests[-1]["json_body"]["input"]
        self.assertEqual(sum(i.get("type") == "message" and i.get("id") == "final" for i in replayed), 1)
        self.assertFalse(any(i.get("type") == "message" and i.get("role") == "assistant" and "id" not in i for i in replayed))

    async def test_mixed_attributed_and_ordinary_history_preserves_both(self):
        from zhivex_ai.providers._openai_responses_normalization import _parse_responses_message
        requests = []
        async def fetch(url, **kwargs):
            requests.append(kwargs["json_body"])
            return FakeResponse(200, payload={"output": []})
        history = _parse_responses_message({"output": [message("progress", phase="commentary"),
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ordinary final"}]}]}, "openai")
        await create_openai(api_key="test", fetch=fetch).native.language_model("gpt-6.1-sol").generate(ModelGenerateInput(messages=[history]))
        self.assertEqual(requests[0]["input"][0]["content"][0]["text"], "ordinary final")
        self.assertEqual(requests[0]["input"][1], message("progress", phase="commentary"))

    async def test_multiagent_unsupported_options_fail_before_fetch(self):
        async def fetch(*args, **kwargs):
            self.fail("invalid multi-agent request reached network")
        client = create_openai(api_key="test", fetch=fetch).native.responses()
        for extra in ({"reasoning": {"summary": "auto"}}, {"max_tool_calls": 1},
                      {"multi_agent": {"enabled": True, "max_concurrent_subagents": False}},
                      {"multi_agent": []}):
            with self.subTest(extra=extra), self.assertRaises((ValidationError, UnsupportedFeatureError)):
                await client.create({"model": "gpt-6.1-sol", "multi_agent": {"enabled": True}, **extra})
        with self.assertRaises(UnsupportedFeatureError):
            await client.create({"model": "gpt-6-sol", "multi_agent": {"enabled": True}})
        with self.assertRaises(UnsupportedFeatureError):
            await client.compact({"model": "gpt-6.1-sol", "multi_agent": {"enabled": True}})

    async def test_stream_without_attribution_fails_closed(self):
        async def fetch(url, **kwargs):
            return sse([{"type": "response.output_text.delta", "delta": "unknown"}])
        model = create_openai(api_key="test", fetch=fetch).native.language_model("gpt-6.1-sol")
        iterator = await model.stream(ModelGenerateInput(provider_options={"multi_agent": {"enabled": True}}))
        with self.assertRaises(ZhivexAIError):
            async for _ in iterator:
                pass


class LatestCatalogTests(TestCase):
    def test_new_models_are_distinct_and_source_backed(self):
        cases = {"openai": ("gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"),
                 "anthropic": ("claude-opus-5-5", "claude-sonnet-5-5"),
                 "gemini": ("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"),
                 "qwen": ("qwen3.7-text-rerank",)}
        for provider, ids in cases.items():
            for model_id in ids:
                with self.subTest(provider=provider, model=model_id):
                    entry = default_model_catalog.find(provider, model_id)
                    self.assertIsNotNone(entry)
                    self.assertEqual(entry.verified_at, "2026-12-16")
                    self.assertEqual(entry.support_evidence, "offline-contract")
                    self.assertTrue(entry.source_urls)
        rerank = default_model_catalog.find("qwen", "qwen3.7-text-rerank")
        self.assertEqual(rerank.regions, ("cn",))
        self.assertFalse(rerank.capabilities.embeddings)

    def test_long_context_cost_is_conservative_without_erasing_base_prices(self):
        entry = default_model_catalog.find("openai", "gpt-6.1-sol")
        pricing = entry.pricing
        self.assertEqual(pricing.input_per_1m_tokens, 2)
        self.assertEqual(pricing.output_per_1m_tokens, 10)
        self.assertEqual(pricing.long_context_threshold_tokens, 272_000)
        self.assertEqual(pricing.conservative_cost_per_1k_tokens(as_of=date(2026, 9, 30)), 0.015)
        self.assertIsNone(pricing.conservative_cost_per_1k_tokens(as_of=date(2026, 9, 28)))
        for kwargs in ({"long_context_threshold_tokens": True},
                       {"long_context_threshold_tokens": 0, "long_context_input_per_1m_tokens": 4},
                       {"long_context_input_per_1m_tokens": 4},
                       {"long_context_threshold_tokens": 10, "long_context_output_per_1m_tokens": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                ModelPricing(currency="USD", source_url="https://example.com", input_per_1m_tokens=2, **kwargs)
