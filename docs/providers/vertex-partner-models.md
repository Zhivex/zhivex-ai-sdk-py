# Third-party models on Vertex (Beta)

`vertex("<publisher>/<model>")` selects the endpoint that serves a third-party
model on Gemini Enterprise Agent Platform. These routes have offline contract
coverage only and do not extend the Stable Gemini guarantee. Enable each model
in Model Garden first and use a standard project configuration. Express Mode
rejects them.

```python
from zhivex_ai import ReasoningConfig, create_vertex, generate_text

vertex = create_vertex(project_id="my-project", location="global")
result = await generate_text(
    model=vertex("anthropic/claude-opus-5-6"),
    prompt="Explain asynchronous programming in one sentence.",
    reasoning=ReasoningConfig(effort="medium"),
)
```

The default location of `create_vertex` is `us-central1`, which serves none of
the models below. The adapter raises `ConfigurationError` with the accepted
locations before sending a request. A custom `base_url` skips that check.

| IDs | Endpoint | Locations |
|---|---|---|
| `anthropic/claude-*` | `publishers/anthropic/models/<id>:rawPredict` | `global`, `us`, `eu` after Claude 4.6 |
| `meta/muse-*` | `publishers/meta/v1/responses` | `global` |
| `openai/gpt-6*` and later | `publishers/openai/v1/responses` | `global`, `us` |
| `xai/grok-*` | `endpoints/openapi/chat/completions` | `global`; also `us` for 4.6 and 4.7 |
| `<publisher>/<model>-maas` | `endpoints/openapi/chat/completions` | `global` for DeepSeek V4.1 |

`publishers/<publisher>/models/<model>` and bare IDs starting with `claude-`,
`grok-`, `muse-` or `gpt-` select the same routes. `google/<model>` and
`models/<model>` select the Gemini route. Any other `<publisher>/<model>` raises
`UnsupportedFeatureError`. For a deployed endpoint, use
`vertex.native.model_garden().language_model(..., endpoint=...)`.

## Claude

The route reuses the Anthropic adapter, so reasoning effort, tool choice rules,
default `max_tokens` and thinking replay match the direct provider. Replay data
is stored under the `vertex` provider and is not exchanged with direct Anthropic
history.

- Native structured output is enabled from Claude 4.5. Web search through
  `vertex.grounded_language_model(...)` or `anthropic_web_search_tool()` uses
  `web_search_20250305`. Both features require the organization policy
  `constraints/vertexai.allowedPartnerModelFeatures`. If your organization blocks
  structured output, call `generate_object(..., mode="prompted")`.
- `vertex.tokens().count(model_id="anthropic/claude-opus-5-6", ...)` uses
  `count-tokens:rawPredict`.
- On `vertex.native.language_model(...)`, `provider_options` accepts
  `anthropic_version="2026-10-21"` (default `vertex-2023-10-16`),
  `anthropic_beta` and `speed="fast"`.
- Images and documents must be inline, and requests are limited to 30 MB. URL
  and Files API sources, code execution, web fetch, advisor, MCP, `fallbacks`,
  `container` and programmatic tool calling raise `UnsupportedFeatureError`.

`vertex.native.model_garden().anthropic_messages(...)` remains available for raw
requests.

## Meta Muse and OpenAI GPT

Both families use stateless Responses with `store=false`. The adapter requests
encrypted reasoning and replays it in its original position, together with the
`phase` of assistant messages. Reasoning is replayed only to the same publisher.
`store=true`, `previous_response_id`, `conversation` and `background` are
rejected. Tools are non-strict unless declared with `strict=True`.

- **Muse** accepts text and images, `tool_choice="auto"` only, and efforts from
  `minimal` to `xhigh`. Muse Ember also accepts `max`, which is the default for
  `muse-ember-1.1`, so set an explicit effort to control cost.
- **GPT** accepts text, images and inline files. GPT-6.2 and later receive
  `system` as a `developer` message. Hosted OpenAI tools, flex processing,
  multi-agent mode, and Cyber, healthcare and law variants are rejected. The
  standalone compaction endpoint is not exposed.

## Grok and DeepSeek

Grok 4.20, 4.3, 4.6 and 4.7 and DeepSeek V4.1 Flash support text, images, client
tools and native structured output. Google documents no portable reasoning
control for them, so `reasoning` is rejected. The same profiles apply to
`vertex.native.model_garden().language_model(...)` on the `openapi` endpoint.

Other `-maas` IDs that have no profile are limited to text and streaming. Declare
verified capabilities through `native.model_garden().language_model(...,
capabilities=...)` or with a `ModelProfile`. The earlier MaaS and Mistral
profiles are unchanged.

## Declared profiles

[`with_model_profiles`](../MODEL_REFRESH_2027_01_01.md#declared-model-profiles)
works on every Vertex route. With a `base_model`, requests go to the declared ID
in the form that route expects: the bare name for Claude, Muse and GPT, and
`<publisher>/<model>` for Chat Completions. A bare declared ID inherits the
publisher of the base model. A declared ID that belongs to another publisher or
route raises `ConfigurationError`. The base model's location rules apply.

## Gemini cyber variants

`gemini-4-argon-cyber-permissive`, `gemini-4-carbon-cyber-permissive`,
`gemini-4-neon-cyber-permissive` and `gemini-helium-cyber-permissive` accept the
thinking levels of their base model and check their documented locations. They
do not inherit long decode or caching rules. They require allowlisted access and
are listed in the catalog.

## Catalog

The catalog lists 22 routes under their `<publisher>/<model>` IDs, with the bare
ID as an alias: Claude Opus and Sonnet 5.6, Fable 5.2 and Haiku 5.5; four Muse
previews; seven GPT-6 models in limited or preview access; five Grok models; and
two DeepSeek previews. Entries carry no prices.

## Behavior changes

- IDs that previously reached `publishers/google/models/<id>:generateContent`
  now use the routes above or fail before dispatch.
- Grounded generation and token counting raise `UnsupportedFeatureError` for
  third-party models other than Claude, including the earlier MaaS and Mistral
  profiles.

Sources: [Claude](https://docs.cloud.google.com/gemini/platform/models/partner-models/claude/use-claude),
[Claude feature support](https://platform.claude.com/docs/en/build-with-claude/claude-models-on-google-cloud/google-managed),
[Meta](https://docs.cloud.google.com/gemini/platform/models/partner-models/meta),
[OpenAI](https://docs.cloud.google.com/gemini/platform/models/partner-models/openai),
[Grok](https://docs.cloud.google.com/gemini/platform/models/partner-models/grok),
[open models](https://docs.cloud.google.com/gemini/platform/models/maas/use-open-models).
