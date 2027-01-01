"""Offline contracts for the shared decision API."""

import json
from unittest.mock import AsyncMock

import pytest

from zhivex_ai import (
    ConfigurationError,
    FilePart,
    ImagePart,
    TextPart,
    UnsupportedFeatureError,
    create_anthropic,
    create_gemini,
    create_openai,
    create_qwen,
    create_vertex,
    create_vllm,
)
from zhivex_ai._http import BufferedResponse
from zhivex_ai.catalog import default_model_catalog
from zhivex_ai.errors import ParseError, ProviderHTTPError, ValidationError
from zhivex_ai.decisions import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionJSON,
    DecisionModel,
    DecisionResult,
    PredicateAnswer,
    PredicateQuestion,
    RefusalAnswer,
    ScoreAnswer,
    ScoreQuestion,
    create_decision_model,
    decide,
)
from zhivex_ai.experimental.providers import create_ollama
from tests.test_gemini_4 import json_response
from tests.test_vertex_partner_models import body, url, vertex

PNG = "iVBORw0KGgo="
IMAGE = ImagePart(image=f"data:image/png;base64,{PNG}")
QUESTIONS = {
    "damaged": PredicateQuestion("Is it damaged?", "Broken", "Intact"),
    "team": ChoiceQuestion("Which team?", {"returns": "Returns", "billing": None}),
    "severity": ScoreQuestion("How severe?", ["low", "mid", "high"]),
}
ONE = {"ok": PredicateQuestion("Is it fine?")}

PROVIDERS = {
    "openai": lambda f: create_decision_model(create_openai(api_key="k", fetch=f)),
    "gemini": lambda f: create_decision_model(create_gemini(api_key="k", fetch=f)),
    "vertex": lambda f: create_decision_model(vertex(f)),
    "qwen": lambda f: create_decision_model(create_qwen(api_key="k", workspace_id="ws1", fetch=f)),
    "ollama": lambda f: create_decision_model(create_ollama(fetch=f), "clef-2"),
    "vllm": lambda f: create_decision_model(create_vllm(api_key="k", base_url="http://h/v1", fetch=f), "m"),
    "vllm-decisions": lambda f: create_decision_model(
        create_vllm(api_key="k", base_url="http://h/v1", fetch=f), "m", api="decisions"
    ),
}
URLS = {
    "openai": "https://api.openai.com/v1/decisions",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/decisions",
    "vertex": "https://aiplatform.googleapis.com/v1/projects/p/locations/global/decisions",
    "qwen": "https://ws1.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1/systemone",
    "ollama": "http://localhost:11434/v1/systemone",
    "vllm": "http://h/v1/systemone",
    "vllm-decisions": "http://h/v1/decisions",
}


def listed(name):
    return name in {"openai", "vllm-decisions"}


def full_reply(name):
    if listed(name):
        return {
            "model": "x",
            "answers": [
                {"type": "predicate", "name": "damaged", "probability": 0.9},
                {"type": "choice", "name": "team", "choice": "returns", "confidence": 0.8,
                 "probabilities": [{"value": "billing", "probability": 0.1}, {"value": "returns", "probability": 0.9}]},
                {"type": "score", "name": "severity", "score": 1.5, "confidence": 0.5,
                 "probabilities": [{"value": i, "label": "l", "probability": p} for i, p in enumerate([0, 0.5, 0.5])]},
            ],
            "usage": {"input_tokens": 10, "output_tokens": 0, "total_tokens": 10,
                      "input_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 2}},
        }
    usage = ({"total_input_tokens": 10, "total_output_tokens": 0, "total_tokens": 10}
             if name in {"gemini", "vertex"} else {"input_tokens": 10})
    return {
        "answers": {
            "severity": {"type": "score", "score": 1.5, "confidence": 0.5,
                         "probabilities": {"2": 0.5, "0": 0, "1": 0.5}, "legend": {}},
            "damaged": {"type": "noul", "noul": 0.9},
            "team": {"type": "choice", "choice": "returns", "confidence": 0.8,
                     "probabilities": {"billing": 0.1, "returns": 0.9}},
        },
        "usage": usage,
    }


def one_reply(name, value=0.7, key="ok"):
    if listed(name):
        return json_response({"answers": [{"type": "predicate", "name": key, "probability": value}]})
    return json_response({"answers": {key: {"type": "noul", "noul": value}}})


def mock(*responses):
    return AsyncMock(side_effect=list(responses))


@pytest.mark.parametrize("name", PROVIDERS)
async def test_every_provider_returns_the_same_answers(name):
    fetch = mock(json_response(full_reply(name)))
    model = PROVIDERS[name](fetch)
    assert isinstance(model, DecisionModel)
    result = await decide(model=model, input="Broken mug", questions=QUESTIONS, timeout_ms=500)
    assert url(fetch) == URLS[name]
    assert fetch.await_args.kwargs["timeout_ms"] == 500
    assert list(result.answers) == list(QUESTIONS)
    assert result.answers == {
        "damaged": PredicateAnswer(0.9),
        "team": ChoiceAnswer("returns", {"returns": 0.9, "billing": 0.1}, 0.8),
        "severity": ScoreAnswer(1.5, [0.0, 0.5, 0.5], ["low", "mid", "high"], 0.5),
    }
    assert result.usage.input_tokens == 10 and result.usage.total_tokens == 10
    assert result.provider == name.split("-")[0] and body(fetch)["model"] == result.model_id
    headers = {k.lower(): v for k, v in fetch.await_args.kwargs["headers"].items()}
    expected = {"gemini": ("x-goog-api-key", "k"), "vertex": ("authorization", "Bearer token"),
                "ollama": ("authorization", "Bearer ollama")}.get(name, ("authorization", "Bearer k"))
    assert headers[expected[0]] == expected[1]
    assert "Bearer" not in repr(model)


async def test_openai_request_shape():
    fetch = mock(json_response(full_reply("openai")))
    result = await decide(model=PROVIDERS["openai"](fetch), input=["Note", IMAGE, DecisionJSON({"a": 1})],
                          questions=QUESTIONS, provider_options={"safety_identifier": "u1"})
    sent = body(fetch)
    assert sent["model"] == "gpt-6-luna" and sent["safety_identifier"] == "u1"
    assert sent["input"] == [{"role": "user", "content": [
        {"type": "input_text", "text": "Note"},
        {"type": "input_image", "image_url": IMAGE.image},
        {"type": "input_json", "data": {"a": 1}},
    ]}]
    assert sent["questions"] == [
        {"type": "predicate", "name": "damaged", "instructions": "Is it damaged?\nTrue: Broken\nFalse: Intact"},
        {"type": "choice", "name": "team", "instructions": "Which team?",
         "choices": [{"value": "returns", "description": "Returns"}, {"value": "billing"}]},
        {"type": "score", "name": "severity", "instructions": "How severe?",
         "levels": [{"label": "low"}, {"label": "mid"}, {"label": "high"}]},
    ]
    assert result.usage.cached_input_tokens == 4 and result.usage.cache_write_input_tokens == 2


@pytest.mark.parametrize("name,true_key,false_key,bare", [
    ("gemini", "true_description", "false_description", ""),
    ("vertex", "true_description", "false_description", ""),
    ("qwen", "true", "false", "billing"),
    ("ollama", "true", "false", None),
    ("vllm", "true", "false", None),
])
async def test_keyed_request_shape(name, true_key, false_key, bare):
    fetch = mock(json_response(full_reply(name)))
    await decide(model=PROVIDERS[name](fetch), input={"ticket": "Broken"}, questions=QUESTIONS)
    sent = body(fetch)
    if name in {"gemini", "vertex"}:
        assert json.loads(sent["input"]) == {"ticket": "Broken"}
    else:
        assert sent["state"] == {"ticket": "Broken"}
    assert sent["questions"] == {
        "damaged": {"type": "noul", "instructions": "Is it damaged?",
                    "criteria": {true_key: "Broken", false_key: "Intact"}},
        "team": {"type": "choice", "instructions": "Which team?", "criteria": {"returns": "Returns", "billing": bare}},
        "severity": {"type": "score", "instructions": "How severe?", "criteria": ["low", "mid", "high"]},
    }


@pytest.mark.parametrize("name,expected", [
    ("gemini", {"input": [{"type": "text", "text": "a\nb"}, {"type": "image", "data": PNG, "mime_type": "image/png"}]}),
    ("qwen", {"state": "a\nb", "images": [{"data_base64": PNG}]}),
    ("ollama", {"state": "a\nb", "images": [PNG]}),
    ("vllm", {"state": "a\nb", "images": [IMAGE.image]}),
])
async def test_image_input(name, expected):
    fetch = mock(one_reply(name))
    await decide(model=PROVIDERS[name](fetch), input=["a", TextPart(text="b"), ImagePart(image=PNG)], questions=ONE)
    assert {k: body(fetch)[k] for k in expected} == expected


async def test_other_media():
    fetch = mock(one_reply("vertex"), one_reply("vllm"), one_reply("qwen"))
    await decide(model=PROVIDERS["vertex"](fetch), questions=ONE, input=[
        ImagePart(image="gs://b/x.webp"),
        FilePart(data="AAAA", media_type="audio/wav"),
        FilePart(file_uri="gs://b/v", media_type="video/mp4"),
        FilePart(url="https://e.com/d", media_type="application/pdf"),
    ])
    assert [b["type"] for b in body(fetch)["input"]] == ["image", "audio", "video", "document"]
    assert body(fetch)["input"][0] == {"type": "image", "uri": "gs://b/x.webp", "mime_type": "image/webp"}
    await decide(model=PROVIDERS["vllm"](fetch), questions=ONE, input=FilePart(url="https://e.com/a.wav", media_type="audio/wav"))
    assert body(fetch)["state"] is None and body(fetch)["audio"] == ["https://e.com/a.wav"]
    await decide(model=PROVIDERS["qwen"](fetch), questions=ONE, input=["x", ImagePart(image="https://e.com/i")])
    assert body(fetch)["images"] == [{"url": "https://e.com/i"}]


@pytest.mark.parametrize("name,value,error", [
    ("openai", FilePart(data="AAAA", media_type="application/pdf"), UnsupportedFeatureError),
    ("vllm-decisions", IMAGE, UnsupportedFeatureError),
    ("gemini", ImagePart(image="gs://b/x.png"), UnsupportedFeatureError),
    ("openai", ImagePart(image="gs://b/x.png"), UnsupportedFeatureError),
    ("gemini", FilePart(data="AAAA", media_type="text/csv"), UnsupportedFeatureError),
    ("gemini", ImagePart(image="https://e.com/unknown"), ValidationError),
    ("openai", ImagePart(image="AAAA"), ValidationError),
    ("ollama", ["x", ImagePart(image="https://e.com/x.png")], UnsupportedFeatureError),
    ("ollama", IMAGE, ValidationError),
    ("qwen", ["x", *[IMAGE] * 5], ValidationError),
    ("gemini", FilePart(file_id="f", media_type="application/pdf"), ValidationError),
    ("gemini", FilePart(data="AAAA"), ValidationError),
    ("gemini", ImagePart(image="data:image/png,raw"), ValidationError),
    ("gemini", "", ValidationError),
    ("gemini", [], ValidationError),
    ("gemini", [{"a": 1}], ValidationError),
    ("gemini", {"a": object()}, ValidationError),
])
async def test_rejected_input_never_reaches_the_provider(name, value, error):
    fetch = mock()
    with pytest.raises(error):
        await decide(model=PROVIDERS[name](fetch), input=value, questions=ONE)
    fetch.assert_not_awaited()


@pytest.mark.parametrize("name,questions", [
    ("openai", {}),
    ("openai", {"a": {"type": "predicate"}}),
    ("openai", {" ": PredicateQuestion("x")}),
    ("openai", {"a": PredicateQuestion("")}),
    ("openai", {"a": ChoiceQuestion("x", ["one"])}),
    ("openai", {"a": ChoiceQuestion("x", ["one", "one"])}),
    ("openai", {"a": ChoiceQuestion("x", "ab")}),
    ("openai", {"a": ScoreQuestion("x", ["one"])}),
    ("openai", {"a": ScoreQuestion("x", [str(i) for i in range(11)])}),
    ("qwen", {str(i): PredicateQuestion("x") for i in range(17)}),
    ("gemini", {"a": ChoiceQuestion("x", [str(i) for i in range(256)])}),
])
async def test_rejected_questions(name, questions):
    fetch = mock()
    with pytest.raises(ValidationError):
        await decide(model=PROVIDERS[name](fetch), input="x", questions=questions)
    fetch.assert_not_awaited()


async def test_refusals_and_blocks():
    reply = full_reply("openai")
    reply["answers"][0] = {"type": "refusal", "name": "damaged"}
    fetch = mock(json_response(reply), json_response(
        {"prompt_feedback": {"block_reason": "safety", "block_reason_message": "Blocked"}}))
    result = await decide(model=PROVIDERS["openai"](fetch), input="x", questions=QUESTIONS)
    assert result.answers["damaged"] == RefusalAnswer()
    assert result.answers["team"].choice == "returns"
    result = await decide(model=PROVIDERS["vertex"](fetch), input="x", questions=QUESTIONS)
    assert set(result.answers) == set(QUESTIONS)
    assert all(a == RefusalAnswer("safety", "Blocked") for a in result.answers.values())


def _mutate(name, change):
    reply = full_reply(name)
    answers = {a["name"]: a for a in reply["answers"]} if listed(name) else reply["answers"]
    change(answers, reply)
    return reply


@pytest.mark.parametrize("name", ["openai", "gemini"])
@pytest.mark.parametrize("change", [
    lambda a, r: a["damaged"].update(type="choice"),
    lambda a, r: a["damaged"].update(probability=1.5, noul=1.5),
    lambda a, r: a["damaged"].update(probability=True, noul=True),
    lambda a, r: a["team"].update(choice="other"),
    lambda a, r: a["team"].update(probabilities=[] if isinstance(r["answers"], list) else {}),
    lambda a, r: a["severity"].update(score=3),
    lambda a, r: r.update(answers=[] if isinstance(r["answers"], list) else {}),
    lambda a, r: r.pop("answers"),
])
async def test_malformed_responses(name, change):
    fetch = mock(json_response(_mutate(name, change)))
    with pytest.raises(ParseError):
        await decide(model=PROVIDERS[name](fetch), input="x", questions=QUESTIONS)


async def test_google_aliases_unsafe_keys():
    fetch = mock(one_reply("gemini", key="q0"))
    result = await decide(model=PROVIDERS["gemini"](fetch), input="x", questions={"is ok?": PredicateQuestion("?")})
    assert list(body(fetch)["questions"]) == ["q0"]
    assert result.answers["is ok?"].probability == 0.7


async def test_errors_retries_and_request_ids():
    fetch = mock(BufferedResponse(503, b"busy"),
                 BufferedResponse(200, json.dumps({"answers": [{"type": "predicate", "name": "ok", "probability": 1}]}).encode(),
                                  {"x-request-id": "req_1"}),
                 BufferedResponse(400, b"bad"))
    model = PROVIDERS["openai"](fetch)
    result = await decide(model=model, input="x", questions=ONE, max_retries=1, retry_backoff_ms=1)
    assert result.request_id == "req_1" and result.usage is None
    with pytest.raises(ProviderHTTPError):
        await decide(model=model, input="x", questions=ONE)
    fetch = mock(json_response({"request_id": "q1", "answers": {"ok": {"type": "noul", "noul": 0.5}}}))
    assert (await decide(model=PROVIDERS["qwen"](fetch), input="x", questions=ONE)).request_id == "q1"


async def test_provider_options():
    fetch = mock(one_reply("vertex"))
    model = PROVIDERS["vertex"](fetch)
    await decide(model=model, input="x", questions=ONE, provider_options={"headers": {"X-Goog-User-Project": "p"}})
    assert fetch.await_args.kwargs["headers"]["x-goog-user-project"] == "p" and "headers" not in body(fetch)
    for options in ({"headers": {"authorization": "x"}}, {"model": "y"}):
        with pytest.raises(ValidationError):
            await decide(model=model, input="x", questions=ONE, provider_options=options)
    for name in ("qwen", "ollama", "vllm"):
        for key in ("state", "image", "images", "assets", "audio", "videos"):
            with pytest.raises(ValidationError, match=key):
                await decide(model=PROVIDERS[name](fetch), input=["x", IMAGE], questions=ONE,
                             provider_options={key: []})
    assert fetch.await_count == 1


async def test_configuration(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_WORKSPACE_ID", raising=False)
    with pytest.raises(UnsupportedFeatureError):
        create_decision_model(create_anthropic(api_key="k"))
    with pytest.raises(ValidationError):
        create_decision_model(create_ollama())
    with pytest.raises(ValidationError):
        create_decision_model(create_openai(api_key="k"), api="systemone")
    with pytest.raises(ConfigurationError, match="global"):
        create_decision_model(vertex(location="us-central1"))
    with pytest.raises(ConfigurationError):
        create_decision_model(create_vertex(api_key="k", express_mode=True))
    with pytest.raises(ConfigurationError, match="workspace_id"):
        create_decision_model(create_qwen(api_key="k"))
    with pytest.raises(ConfigurationError):
        create_decision_model(create_qwen(api_key="k", workspace_id="evil.com/"))
    fetch = mock(one_reply("qwen"), one_reply("vertex"), one_reply("ollama"))
    qwen = create_qwen(api_key="k", base_url="https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1", fetch=fetch)
    await decide(model=create_decision_model(qwen.native), input="x", questions=ONE)
    assert url(fetch) == "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1/systemone"
    model = create_decision_model(vertex(fetch, "eu").portable, "models/gemini-decision-2")
    await decide(model=model, input="x", questions=ONE)
    assert url(fetch) == "https://aiplatform.eu.rep.googleapis.com/v1/projects/p/locations/eu/decisions"
    assert body(fetch)["model"] == "gemini-decision-2"
    cloud = create_ollama(api_key="c", base_url="https://ollama.com/v1", fetch=fetch)
    await decide(model=create_decision_model(cloud, "clef:cloud"), input="x", questions=ONE)
    assert url(fetch) == "https://ollama.com/v1/systemone"


async def test_chained_decisions_across_providers_and_custom_models():
    class Fixed:
        provider, model_id = "custom", "fixed"

        async def decide(self, request):
            assert request.questions["team"].choices == {"a": None, "b": None}
            return DecisionResult({"team": ChoiceAnswer("a", {"a": 1.0, "b": 0.0})}, self.provider, self.model_id)

    first = await decide(model=Fixed(), input="x", questions={"team": ChoiceQuestion("?", ["a", "b"])})
    fetch = mock(one_reply("ollama"))
    second = await decide(model=PROVIDERS["ollama"](fetch), input={"team": first.answers["team"].choice}, questions=ONE)
    assert body(fetch)["state"] == {"team": "a"} and second.answers["ok"].probability == 0.7


def test_catalog():
    for provider, model_id in [("gemini", "gemini-decision-1"), ("gemini", "gemini-decision-2"),
                               ("vertex", "gemini-decision-2"), ("qwen", "decision-model"),
                               ("ollama", "nemotron-3.5-decision"), ("ollama", "clef-2")]:
        entry = default_model_catalog.find(provider, model_id)
        assert entry.api_surface == "decisions"
        assert entry.availability == ("preview" if provider == "vertex" else "stable")
    assert default_model_catalog.find("gemini", "gemini-decision-2").pricing.input_per_1m_tokens == 0.10


@pytest.mark.parametrize("options,expected", [
    ({}, "ollama"),
    ({"base_url": "http://ollama.com/v1"}, "ollama"),
    ({"base_url": "https://ollama.com.example.org/v1"}, "ollama"),
    ({"base_url": "https://ollama.com/v1"}, "cloud-key"),
    ({"api_key": "explicit"}, "explicit"),
])
async def test_ollama_cloud_key_stays_on_ollama_cloud(monkeypatch, options, expected):
    monkeypatch.setenv("OLLAMA_API_KEY", "cloud-key")
    fetch = mock(one_reply("ollama"))
    model = create_decision_model(create_ollama(fetch=fetch, **options), "clef-2")
    await decide(model=model, input="a", questions=ONE)
    headers = {k.lower(): v for k, v in fetch.await_args.kwargs["headers"].items()}
    assert headers["authorization"] == f"Bearer {expected}"


async def test_decisions_survive_model_profiles_and_skip_gemini_store():
    from zhivex_ai.model_profiles import with_model_profiles

    fetch = mock(one_reply("gemini"))
    provider = with_model_profiles(create_gemini(api_key="k", fetch=fetch), {"tuned": "gemini-4-neon"})
    await decide(model=create_decision_model(provider), input="a", questions=ONE)
    assert "store" not in body(fetch)
