"""Offline coverage for the scheduled catalog drift check."""

import json
import re
from datetime import date, datetime, timezone

import pytest

from scripts import check_catalog_drift as drift
from zhivex_ai.catalog import ModelCatalog, ModelCatalogEntry, ModelPricing, _capabilities

TODAY = date(2027, 1, 1)
CREATED = int(datetime(2026, 12, 20, tzinfo=timezone.utc).timestamp())
CAPS = _capabilities(streaming=True, tools=True, structured_output=True, vision=True, reasoning=True)


def price(input_rate=2, output_rate=10, **extra):
    return ModelPricing(currency="USD", source_url="https://example.com", input_per_1m_tokens=input_rate,
                        output_per_1m_tokens=output_rate, **extra)


def entry(provider, model_id, **extra):
    return ModelCatalogEntry(provider=provider, model_id=model_id, **{"capabilities": CAPS, **extra})


def route(model_id, prompt="0.000002", **extra):
    return {
        "id": model_id, "created": CREATED, "context_length": 1000,
        "architecture": {"output_modalities": ["text"]},
        "pricing": {"prompt": prompt, "completion": "0.00001"},
        "supported_parameters": ["tools", "structured_outputs", "reasoning"], **extra,
    }


def summary(findings):
    return {(f["kind"], f["provider"], f["model_id"], f.get("field")) for f in findings}


def openrouter(catalog, *models):
    return drift.openrouter_findings(catalog, {"data": list(models)}, as_of=TODAY, since=date(2026, 12, 1))


def test_openrouter_routes_report_drift_and_removal():
    catalog = ModelCatalog([
        entry("openrouter", "acme/one", pricing=price(), context_window_tokens=1000),
        entry("openrouter", "acme/two", pricing=price(), context_window_tokens=1000),
        entry("openrouter", "acme/gone"),
        entry("openrouter", "acme/old", availability="retired"),
    ])
    changed = route("acme/two", "0.000003", context_length=2000, expiration_date="2027-03-01",
                    supported_parameters=["tools", "reasoning"])
    findings = openrouter(catalog, route("acme/one"), changed)
    assert summary(findings) == {
        ("price-drift", "openrouter", "acme/two", "input_per_1m_tokens"),
        ("limit-drift", "openrouter", "acme/two", "context_window_tokens"),
        ("lifecycle-drift", "openrouter", "acme/two", "retirement_date"),
        ("capability-drift", "openrouter", "acme/two", "structured_output"),
        ("removed-upstream", "openrouter", "acme/gone", None),
    }
    assert next(f for f in findings if f["kind"] == "price-drift")["upstream"] == 3


def test_openrouter_maps_direct_hosts_and_new_releases():
    catalog = ModelCatalog([
        entry("anthropic", "claude-x-1-5", pricing=price()),
        entry("openai", "gpt-9", pricing=price(long_context_threshold_tokens=500,
                                               long_context_input_per_1m_tokens=4,
                                               long_context_output_per_1m_tokens=15)),
        entry("kimi", "kimi-k9", pricing=price()),
        entry("meta", "muse-ember-1.0"),
    ])
    tiered = route("openai/gpt-9")
    tiered["pricing"]["overrides"] = [{"min_prompt_tokens": 500, "prompt": "0.000005", "completion": "0.000015"}]
    findings = openrouter(
        catalog, route("anthropic/claude-x-1.5", "0.000004"), tiered,
        route("moonshotai/kimi-k9", "0.000001", is_open_weight=True), route("meta/muse-ember"),
        route("openai/gpt-9-pro"), route("openai/gpt-10"), route("openai/gpt-10:batch"),
        route("~openai/gpt-latest"), route("acme/new"), route("acme/old", created=0),
    )
    assert summary(findings) == {
        ("price-drift", "anthropic", "claude-x-1-5", "input_per_1m_tokens"),
        ("price-drift", "openai", "gpt-9", "long_context_input_per_1m_tokens"),
        ("new-model", "openai", "gpt-10", None),
        ("new-model", "openrouter", "acme/new", None),
    }


def test_openrouter_media_routes_compare_recorded_terms():
    catalog = ModelCatalog([
        entry("openrouter", "acme/image", api_surface="image", pricing=price(2, 30)),
        entry("openrouter", "acme/song", api_surface="media", pricing=price(None, None, per_request=0.1)),
        entry("openrouter", "acme/video", api_surface="video"),
        entry("openrouter", "acme/gone", api_surface="speech"),
    ])
    media = {"architecture": {"output_modalities": ["text", "image"]}, "supported_parameters": []}
    speech = {"architecture": {"output_modalities": ["speech"]}}
    findings = openrouter(
        catalog,
        route("acme/image", pricing={"prompt": "0.000002", "completion": "0.00001", "image_output": "0.00003"}, **media),
        route("acme/song", pricing={"prompt": "0", "completion": "0", "request": "0.2"}, **media),
        route("acme/video", expiration_date="2027-03-01", **media), route("acme/voice", **speech),
    )
    assert summary(findings) == {
        ("price-drift", "openrouter", "acme/song", "per_request"),
        ("lifecycle-drift", "openrouter", "acme/video", "retirement_date"),
        ("removed-upstream", "openrouter", "acme/gone", None),
    }


def test_typescript_bare_vertex_ids_match_publisher_routes():
    catalog = ModelCatalog([entry("vertex", "anthropic/claude-x", context_window_tokens=1000)])
    rows = [{"provider": "vertex", "modelId": "claude-x", "contextWindowTokens": 900},
            {"provider": "vertex", "modelId": "claude-y"}]
    assert summary(drift.typescript_findings(catalog, rows, as_of=TODAY)) == {
        ("limit-drift", "vertex", "anthropic/claude-x", "context_window_tokens"),
        ("new-model", "vertex", "claude-y", None),
    }


def test_anthropic_lifecycle_limits_and_capabilities():
    catalog = ModelCatalog([
        entry("anthropic", "a", context_window_tokens=1000, max_output_tokens=100),
        entry("anthropic", "b"), entry("anthropic", "c"),
        entry("anthropic", "gated", availability="limited"),
    ])
    findings = drift.anthropic_findings(catalog, {"data": [
        {"id": "a", "lifecycle": "active", "max_input_tokens": 1000, "max_tokens": 200,
         "capabilities": {"image_input": {"supported": True}, "thinking": {"supported": False}}},
        {"id": "b", "lifecycle": "deprecated", "retires_at": "2027-04-01T00:00:00Z", "capabilities": None},
        {"id": "new", "lifecycle": "active", "created_at": "2026-12-30T00:00:00Z"},
        {"id": "old", "lifecycle": "retired"},
    ]})
    assert summary(findings) == {
        ("limit-drift", "anthropic", "a", "max_output_tokens"),
        ("capability-drift", "anthropic", "a", "reasoning"),
        ("lifecycle-drift", "anthropic", "b", "availability"),
        ("lifecycle-drift", "anthropic", "b", "retirement_date"),
        ("new-model", "anthropic", "new", None),
        ("removed-upstream", "anthropic", "c", None),
    }


def test_pagination_and_redirect_safety():
    urls = []

    def anthropic(url, headers):
        urls.append(url)
        assert headers["authorization"] == "Bearer key"
        more = len(urls) == 1
        return {"data": [{"id": str(len(urls))}], "has_more": more, "last_id": "1"}

    assert len(drift.fetch_anthropic("key", anthropic)["data"]) == 2
    assert "after_id=1" in urls[1] and "lifecycle%5B%5D=retired" in urls[0]

    pages = iter([{"data": [{"id": "a/b"}], "links": {"next": "/api/v1/models?offset=1"}},
                  {"data": [{"id": "a/c"}], "links": {"next": None}}])
    assert len(drift.fetch_openrouter(lambda url, headers: next(pages))["data"]) == 2
    with pytest.raises(ValueError, match="pagination"):
        drift.fetch_openrouter(lambda url, headers: {"data": [{"id": "a/b"}], "links": {"next": "https://evil.test/"}})
    with pytest.raises(ValueError, match="no models"):
        drift.anthropic_findings(ModelCatalog([]), {"data": []})


FRAGMENT = """
import { defineModelCatalogFragment } from "../fragment.js";
const source = { source: "https://example.com/a//b", verifiedAt: "2026-11-01" } as const;
const limits = (url: string) => {
  const datum = { source: url };
  return { contextWindowTokens: 1_000, contextWindowType: "combined" as const, evidence: { x: datum } };
};
/** Shared `limits`. */
export const kimiCatalogFragment = defineModelCatalogFragment({
  provider: "kimi", verifiedAt: "2026-11-01", // comment with ] and }
  entries: [
    { provider: "kimi", modelId: "one", ...limits("https://example.com"), inputCostPer1kTokens: 0.002,
      outputCostPer1kTokens: 0.01, pricingTerms: { ...source, validThrough: "2026-12-31" },
      longContextPricing: { inputTokenThreshold: 500, inputMultiplier: 2, outputMultiplier: 1.5 } },
    { "provider": "kimi", "modelId": "two-alias", "aliases": ["two"], "contextWindowTokens": 900,
      "contextWindowType": "input", "inputCostPer1kTokens": 0.001, "outputCostPer1kTokens": compute(1, 2) },
    { modelId: "three", lifecycle: { deprecatedAt: "2026-10-01", retiredAt: "2026-12-01" } },
    ...["x"].map((modelId) => ({ modelId })),
    { modelId: "four" },
    { modelId: "five", lifecycle: { deprecatedAt: "2026-10-01" } },
  ]
});
"""


def typescript_root(tmp_path, text=FRAGMENT):
    directory = tmp_path / drift.TS_CATALOG
    directory.mkdir(parents=True)
    (directory / "kimi.ts").write_text(text)
    return tmp_path


def test_typescript_fragments_are_read_without_execution(tmp_path):
    rows = drift.load_typescript_catalog(typescript_root(tmp_path), ["kimi", "meta"])
    assert [row["modelId"] for row in rows] == ["one", "two-alias", "three", "four", "five"]
    assert rows[0]["contextWindowTokens"] == 1000 and rows[1]["outputCostPer1kTokens"] is None
    tier = {"long_context_threshold_tokens": 500, "long_context_input_per_1m_tokens": 4,
            "long_context_output_per_1m_tokens": 15}
    scheduled = price(effective_until="2026-12-31", next_pricing=price(4, 20, effective_from="2027-01-01"), **tier)
    catalog = ModelCatalog([
        entry("kimi", "one", pricing=scheduled, context_window_tokens=1000),
        entry("kimi", "two", max_input_tokens=800), entry("kimi", "three"),
    ])
    assert summary(drift.typescript_findings(catalog, rows, as_of=TODAY)) == {
        ("limit-drift", "kimi", "two", "max_input_tokens"),
        ("price-missing", "kimi", "two", "input_per_1m_tokens"),
        ("lifecycle-drift", "kimi", "three", "availability"),
        ("new-model", "kimi", "four", None),
    }


@pytest.mark.parametrize("text", ["export const x = 1;", "export const x = defineModelCatalogFragment({ entries: [make()] });",
                                  "export const x = defineModelCatalogFragment({ entries: ["])
def test_unreadable_typescript_fails(tmp_path, text):
    with pytest.raises(ValueError):
        drift.load_typescript_catalog(typescript_root(tmp_path, text), ["kimi"])


def test_command_reports_only_unacknowledged_findings(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(drift, "default_model_catalog", ModelCatalog([entry("kimi", "one", pricing=price())]))
    root = typescript_root(tmp_path, 'export const k = defineModelCatalogFragment({ entries: [{ modelId: "one", inputCostPer1kTokens: 0.003 }] });')
    args = ["--source", "typescript", "--source", "anthropic", "--typescript-root", str(root),
            "--acknowledged", str(tmp_path / "ack.json"), "--as-of", "2027-01-01"]
    assert drift.main([*args, "--markdown", str(tmp_path / "out.md")]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["sources"]["anthropic"].startswith("skipped")
    assert "input_per_1m_tokens: 2 -> 3" in (tmp_path / "out.md").read_text()
    assert drift.main([*args, "--acknowledge"]) == 0
    assert drift.main(args) == 0
    fragment = root / drift.TS_CATALOG / "kimi.ts"
    fragment.write_text(fragment.read_text().replace("0.003", "0.004"))
    assert drift.main(args) == 1
    fragment.write_text("broken")
    assert drift.main([*args, "--acknowledge"]) == 2
    assert json.loads((tmp_path / "ack.json").read_text())["findings"]


def test_baseline_and_workflow_are_valid():
    baseline = json.loads(drift.ACKNOWLEDGED_PATH.read_text())
    date.fromisoformat(baseline["openrouter_since"])
    assert all(key.split(" ")[0] in (*drift.SOURCES, "catalog") for key in baseline["findings"])
    for key in baseline["findings"]:
        _, kind, provider, model_id, *_ = key.split(" ")
        known = drift._ts_entry(drift.default_model_catalog, provider, [model_id]) is not None
        assert known == (kind != "new-model"), f"{key} no longer matches the catalog"
    workflow = (drift.ROOT / ".github/workflows/catalog-drift.yml").read_text()
    assert "schedule:" in workflow and "contents: read" in workflow and "pull_request_target" not in workflow
    assert "github.ref == 'refs/heads/main' && secrets.ZHIVEX_CATALOG_ANTHROPIC_API_KEY" in workflow
    assert all(re.fullmatch(r"[0-9a-f]{40}", ref) for ref in re.findall(r"uses:\s+[^@\s]+@(\S+)", workflow))
