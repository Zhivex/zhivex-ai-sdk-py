# Amazon Bedrock (Experimental)

`create_bedrock` from `zhivex_ai.experimental` recognizes the model family in a
Bedrock ID and applies that family's request contract. Base IDs, cross-Region
inference profiles such as `global.` or `us.`, and inference profile ARNs are
recognized. Other IDs, including application inference profile ARNs, keep the
generic Converse behavior. Coverage is offline contract testing only.

## Choose an API

```python
from zhivex_ai import ReasoningConfig, generate_text
from zhivex_ai.experimental import create_bedrock

# Reads AWS_REGION and AWS_BEARER_TOKEN_BEDROCK.
bedrock = create_bedrock()
result = await generate_text(
    model=bedrock.native.language_model("global.openai.gpt-6.3-astra"),
    prompt="Explain asynchronous programming in one sentence.",
    reasoning=ReasoningConfig(effort="medium"),
)
```

`create_bedrock(api_mode=...)` accepts `"auto"`, `"converse"`, `"responses"`
and `"chat-completions"`. The default `"auto"` keeps Converse when you inject a
`client`. Without a client, and with credentials for the OpenAI-compatible
APIs, it picks the route below.

| Family | `"auto"` with an API key | Reasoning | Native structured output |
|---|---|---|---|
| Claude 4 and later | Converse | `effort` from 4.6; `budget_tokens` up to 4.6 | From 4.5 |
| OpenAI GPT 5.6 and later | Responses | `effort` | Yes |
| Kimi K3 and later | Chat Completions | `effort` | Yes |
| Amazon Ergo | Responses | `effort` on Responses and Chat Completions | Yes |
| Nova 2 Lite | Converse | `none`, `low`, `medium`, `high` | No |

The OpenAI-compatible APIs use
`https://bedrock-runtime.<region>.amazonaws.com/openai/v1`. Authenticate with
`api_key`, which can be a string or a sync or async callable for short-term
keys, or set `AWS_BEARER_TOKEN_BEDROCK`. To sign requests with SigV4, pass a
`fetch` that adds the signature. `base_url` selects another HTTPS endpoint,
such as `https://bedrock-mantle.us-east-1.api.aws/openai/v1`, where GPT models
use their base ID. Claude and Nova accept only Converse. An explicit
`"responses"` or `"chat-completions"` also serves unrecognized IDs.

Converse still needs an injected `client` with `async converse(payload)` and,
for streaming, `async converse_stream(payload)`.

## Reasoning

`reasoning.effort` is checked against the levels each model accepts and mapped
to the field that API expects. `provider_options` remain available for native
fields, such as `additionalModelRequestFields.thinking.display` on Converse or
`reasoning.summary` on Responses.

- Claude 4.7 and later reject temperatures other than 1.0. Models that accept
  only automatic tool choice reject `"required"` and `ToolChoiceName`.
- Ergo always reasons at a fixed effort. AWS does not document the shape of its
  Converse field, so `reasoning` is unavailable on that route.
- Nova 2 Lite rejects `temperature` and `max_tokens` with `"high"`.

Reasoning returns as provider data. The adapter replays it in its original
position only to the same model on the same API:

- Converse replays signed and encrypted blocks for Claude and GPT. It drops a
  signed block whose text a redaction policy changed, and all blocks when
  `tool_choice="none"` rewrites tool history. Kimi blocks are never replayed
  because Converse fails on them.
- Responses sends `store=False`, requests encrypted reasoning for GPT and
  replays encrypted items. GPT 6.2 and later also receive `phase`.
- Chat Completions replays Kimi `reasoning_content`.

To give an application inference profile ARN a family contract, declare its
`base_model` with
[`with_model_profiles`](../MODEL_REFRESH_2027_01_01.md#declared-model-profiles).
Replay data is then scoped to that ARN.

## Structured output, tools and caching

`generate_object` and `stream_object` use native JSON Schema output on the
families listed above. AWS documents this only for non-streaming GPT calls,
except GPT 6.2 Sol, so `stream_object` on those models makes one buffered call
and emits its result. On Claude 5.6 and later, only the last text block is
treated as JSON and tool calls are kept only when the stop reason is
`tool_use`.

`strict=True` on a tool enables strict tool use. Set
`provider_metadata={"cache_control": {"type": "ephemeral"}}` on a `TextPart`
to place an explicit cache checkpoint:

- Converse: `system` and messages for Claude and Nova, `system` for Ergo, and
  `tool(cache_control=...)` for Claude and Ergo. Claude accepts `"ttl": "1h"`.
- Responses and Chat Completions: `prompt_cache_breakpoint` for GPT and Kimi.

Other combinations ignore the marker and rely on implicit caching.

## Catalog

New entries use `global.` profile IDs. Prices are the Standard Global
cross-Region rates from each AWS model card; geographic profiles cost more.
Capabilities describe Converse, which every entry supports.

## Realtime with Nova Sonic

`bedrock.realtime_model("amazon.nova-2-5-sonic")` and
`"amazon.nova-2-sonic-v1:0"` speak the Nova Sonic bidirectional protocol. The
built-in transport needs Python 3.12 or later, standard AWS credentials and
`pip install "aws-sdk-bedrock-runtime[awscrt]~=0.16.0"`. That AWS package is in
developer preview. You can instead inject a `realtime_connection_factory` whose
connection exchanges the `{"event": {...}}` envelopes and returns `None` at the
end of the stream.

- Audio is mono 16-bit PCM at 8, 16 or 24 kHz. Defaults are 16 kHz input,
  24 kHz output and the `matthew` voice. `AudioFrame(is_final=True)` closes the
  input stream.
- `send_text` opens an audio stream and sends silence until you send audio,
  because Nova Sonic requires continuous input.
- `turn_detection={"endpointingSensitivity": "HIGH"}` accepts `HIGH`, `MEDIUM`
  or `LOW`. `provider_options` accepts `inferenceConfiguration` and `history`,
  a list of `{"role": "user" | "assistant", "text": ...}`.
- Planned speech arrives as text deltas and spoken text as final transcripts.
  A response completes on `END_TURN` or `INTERRUPTED`; clear queued audio after
  an interruption. The latest usage is in `provider_metadata["usage"]`.
- Configuration is fixed for the session, so `update` raises
  `UnsupportedFeatureError`. AWS closes connections after 8 minutes.

## Behavior changes

- Recognized families accept `reasoning`, use native structured output and
  reject options the model does not support.
- Converse keeps content blocks in order, returns reasoning as provider data,
  sends non-object tool results as text and omits `toolResult.status` outside
  Claude and Nova.
- Without an injected client, an `AWS_BEARER_TOKEN_BEDROCK` in the environment
  enables the OpenAI-compatible routes.
- Nova Sonic 2 and later use the AWS protocol. Other IDs, or
  `provider_options={"protocol": "legacy"}`, keep the earlier custom protocol.
