# Catalog freshness checks

The catalog contains source-backed metadata and verification dates. These dates
record when the metadata was checked; they do not certify a live provider call or
prove that no newer model exists.

See the [December 16 audit](../MODEL_REFRESH_2026_12_16.md) for the reviewed IDs and sources. `ModelPricing.for_date(day)` selects a price by calendar date. `next_pricing` must cover the next day in the same currency. Only the final window triggers an expiry alert. The default command returns JSON containing `as_of` and
`alerts`, and exits with status 1 when pricing is expired or approaches expiry
within the configured window. No provider requests are made.

```bash
.venv/bin/python scripts/check_catalog_freshness.py --within-days 30
```

Opt in to metadata age checks for the currently refreshed direct providers:

```bash
.venv/bin/python scripts/check_catalog_freshness.py \
  --as-of 2026-12-16 \
  --metadata-max-age-days 30 \
  --provider openai --provider anthropic --provider gemini --provider qwen
```

This adds `metadata_alerts` to the JSON. An entry is `missing` when `verified_at`
is absent, `future` when it is later than `as_of`, and `stale` when its age exceeds
the maximum. The threshold is inclusive: exactly 30 days old passes a 30-day
limit. Retired models are excluded. Repeating `--provider` filters both pricing
and metadata alerts; leaving the filter out includes all catalog providers.
Status 1 means at least one pricing or metadata alert; status 0 means none. Invalid
options return status 2. `--metadata-max-age-days 0` flags any earlier date.

Add `--retirements` to include `retirement_alerts` for active entries whose
`retirement_date` falls within `--within-days` (`upcoming`) or has arrived
(`passed`). See the [January 1 refresh](../MODEL_REFRESH_2027_01_01.md).

The check detects age and inconsistent dates, **not new upstream releases, API
schema changes, retired aliases or missing model IDs**. It also cannot establish
that source links still describe the same behavior. Review the provider's primary
changelog, model reference, pricing and request schema; add a contract regression
for observable changes; then update the affected entry's metadata and date.
Never refresh dates in bulk just to pass this check.

Filtering the command
does not edit any catalog entries or change support classifications. Offline
contract coverage and live certification remain separate evidence.

## Upstream drift checks

`scripts/check_catalog_drift.py` compares the bundled catalog with machine-readable sources. It reads model listings only, makes no inference calls and never edits the catalog.

| Source | Access | What it reports |
| --- | --- | --- |
| [OpenRouter models](https://openrouter.ai/api/v1/models) | Public | Prices, limits, expiry, capabilities and removal for cataloged routes. Media routes compare only recorded prices and limits, plus expiry and removal. New releases since `openrouter_since`. Price differences for closed models from OpenAI, Anthropic, Gemini, Kimi and Meta. |
| [Anthropic Models API](https://platform.claude.com/docs/en/api/models/list) | `ANTHROPIC_API_KEY` | New models, lifecycle, retirement dates, limits and capabilities. Skipped without a key. |
| [TypeScript SDK catalog](https://github.com/Zhivex/zhivex-ai-sdk/tree/main/packages/sdk/src/catalog/providers) | `--typescript-root` | Models missing here, and differences in prices, limits and lifecycle for shared providers. |
| Bundled catalog | Offline | Prices and retirements due within 14 days or already past. |

```bash
git clone --depth 1 https://github.com/Zhivex/zhivex-ai-sdk /tmp/zhivex-ai-sdk
make catalog-drift-check CATALOG_DRIFT_FLAGS="--typescript-root /tmp/zhivex-ai-sdk --markdown drift.md"
```

Exit status 0 means no new findings, 1 means new findings, and 2 means a source failed. `--source` limits the check, and `--openrouter-file` and `--anthropic-file` read saved responses.

The `Catalog drift` workflow runs every Monday at 09:17 UTC on `main` and can be started manually. Pull requests that change the check run it without the key and fail only when a source cannot be read. It writes the report to the job summary and to the `catalog-drift` artifact. Add the repository secret `ZHIVEX_CATALOG_ANTHROPIC_API_KEY` to include Anthropic. The check only lists models, so prefer a dedicated key in a workspace with a low spend limit.

### Reviewing findings

Treat each finding as a prompt to check the provider's own documentation. OpenRouter prices can include a markup or come from another host, and the TypeScript catalog can be older or cover models this SDK does not support.

`docs/catalog-drift-acknowledged.json` lists differences that were already known on January 1, 2027. After reviewing a report, fix the catalog or run the check with `--acknowledge` and commit the updated file. An acknowledged difference returns when the upstream value changes. The baseline has no Anthropic findings, so review the first run with a key.

### Limits

- The check reads every OpenRouter modality to find cataloged routes, but reports new releases only for routes that output text. Most new media and embedding models appear only through the TypeScript catalog.
- Image routes on OpenRouter compare `output_per_1m_tokens` with the `image_output` rate. Zero token rates are ignored for models priced only per unit.
- Bare Vertex IDs in the TypeScript catalog, such as `claude-opus-5-6`, match the `anthropic/` route recorded here. Bedrock `us.*` and unprefixed IDs stay separate from `global.*` profiles.
- The TypeScript reader understands object literals, constants and simple helpers. It fails when an entry is built in another way, and skips spread expressions.
- A TypeScript price matches when it equals today's window or the window in effect when it was captured.
- Providers outside the bundled catalog, such as xAI, are not compared.
