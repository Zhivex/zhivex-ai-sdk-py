# Decisions (Beta)

Decision models answer typed questions about one shared input in a single pass and return probabilities instead of generated text. `zhivex_ai.decisions` gives OpenAI, Gemini, Vertex, Qwen, Ollama and vLLM one contract. It is Beta and may change between minor releases.

```python
from zhivex_ai import create_openai
from zhivex_ai.decisions import (
    ChoiceQuestion, PredicateQuestion, ScoreQuestion, create_decision_model, decide,
)

model = create_decision_model(create_openai())  # gpt-6-luna
result = await decide(
    model=model,
    input="The package arrived with a broken screen.",
    questions={
        "damaged": PredicateQuestion("Does the customer report damage?"),
        "team": ChoiceQuestion("Which team?", {"returns": "Damaged goods", "billing": "Charges"}),
        "severity": ScoreQuestion("How severe?", ["Cosmetic", "Impaired", "Unusable"]),
    },
)
print(result.answers["damaged"].probability, result.answers["team"].choice)
```

`create_decision_model` reuses the credentials, endpoint and transport of a provider you already created. See [`examples/text/shared_decisions.py`](../examples/text/shared_decisions.py) for a runnable version.

## Contract

| Question | Answer |
| --- | --- |
| `PredicateQuestion(instructions, true_description=None, false_description=None)` | `PredicateAnswer(probability, confidence)` |
| `ChoiceQuestion(instructions, choices)` with a list or a mapping of value to description | `ChoiceAnswer(choice, probabilities, confidence)` |
| `ScoreQuestion(instructions, levels)` with levels from lowest to highest | `ScoreAnswer(score, probabilities, levels, confidence)` |

- `score` is the expected zero-based level index. `probabilities` is a list in level order.
- Any question can return a `RefusalAnswer(reason, message)`. Check `answer.type` before reading a value.
- `confidence` is the provider's own value, or `None`. Providers compute it differently, so calibrate thresholds per model.
- `DecisionResult` also carries `provider`, `model_id`, `usage`, `request_id` and `raw_response`.
- A response with missing answers, unknown options or out-of-range numbers raises `ParseError`.
- `decide` accepts `timeout_ms`, `max_retries` (default 0) and `retry_backoff_ms`.
- Implement the `DecisionModel` protocol to plug in your own model or a test double.

## Input

`input` accepts text, a JSON object, or a list of parts: `str`, `TextPart`, `ImagePart`, `FilePart` and `DecisionJSON`. Wrap JSON arrays in `DecisionJSON`. Adjacent text parts are joined with a newline. `ImagePart` takes a data URL, an HTTP(S) URL or raw base64. `FilePart` takes `data`, `file_uri` or `url` plus `media_type`. Unsupported media raises `UnsupportedFeatureError` before any request is sent.

## Providers

| Provider | Default model | Endpoint | Media | Limits (questions, choices, levels) |
| --- | --- | --- | --- | --- |
| [OpenAI](https://developers.openai.com/api/docs/guides/decisions) | `gpt-6-luna` | `/decisions` | Images | 400, 255, 10 |
| [Gemini](https://aistudio.google.com/docs/decisions-api) | `gemini-decision-2` | `/decisions` | Images, audio, video, PDF | 1000, 255, 255 |
| [Vertex](https://docs.cloud.google.com/gemini/platform/models/capabilities/decisions) (Preview) | `gemini-decision-2` | `/decisions` | Images, audio, video, PDF | 1000, 255, 255 |
| [Qwen](https://www.alibabacloud.com/help/en/model-studio/decision-model-api) | `decision-model` | `/systemone` | Up to 4 images | 16, 255, 255 |
| [Ollama](https://docs.ollama.com/api/systemone) 0.35+ | Required | `/systemone` | Inline images and WAV audio | 64, 255, 10 |
| [vLLM](https://docs.vllm.ai/en/latest/models/structured_decisions_models/) 0.32+ | Required | `/systemone` | Images, audio, video by model | Enforced by the server |
| vLLM 0.33+ with `api="decisions"` | Required | `/decisions` | None | Enforced by the server |

- **OpenAI and vLLM `/decisions`.** This format has no predicate criteria, so `true_description` and `false_description` are appended to the instructions. OpenAI bills `gpt-6-luna` decisions at $0.10 per million input tokens; the catalog entry for that model keeps its generation price.
- **Gemini.** Question names outside `[A-Za-z0-9_-]{1,64}` are aliased on the wire. Safety blocks arrive as `ProviderHTTPError` 400. The raw `provider.native.decisions().create(...)` client is unchanged.
- **Vertex.** Create the provider with `location="global"`, `"us"` or `"eu"`. `gs://` URIs work. A blocked input returns a `RefusalAnswer` for every question. Pass `provider_options={"headers": {"X-Goog-User-Project": "..."}}` for user credentials or `X-Vertex-AI-LLM-Shared-Request-Type: priority`.
- **Qwen.** Alibaba serves decisions from a workspace endpoint. Pass `workspace_id` or set `DASHSCOPE_WORKSPACE_ID`. For QwenCloud or another region, pass `base_url`, for example `https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1`.
- **Ollama.** For cloud models use `create_ollama(base_url="https://ollama.com/v1")`, which reads `OLLAMA_API_KEY`. Other servers receive only an explicit `api_key`.
- **vLLM.** `/systemone` is the default because it also covers media, JSON state and pooling-based decision models.

Qwen and Ollama need text or JSON alongside media.

## Provider options

`provider_options` adds top-level fields to the request body, such as `prompt_cache_key` on OpenAI, `keep_alive` on Ollama, or `chat_template_kwargs` on vLLM. It cannot replace the model, input, media fields or questions. The shared contract leaves out OpenAI conversation and tool-call history, per-question media, and media resolution settings.

## Catalog

The catalog lists `gemini-decision-1`, `gemini-decision-2` (Gemini and Vertex), `decision-model`, `nemotron-3.5-decision` and `clef-2` on the `decisions` surface. All adapters have offline coverage only.
