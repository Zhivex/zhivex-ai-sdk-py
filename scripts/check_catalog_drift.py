"""Compare the bundled catalog with OpenRouter, the Anthropic Models API and the TypeScript catalog.

Findings are review prompts. This command never edits the catalog and makes no
inference calls. Exit status: 0 clean, 1 unacknowledged findings, 2 a source failed.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator
from datetime import date, datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import urlencode, urljoin
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_catalog_freshness import pricing_alerts, retirement_alerts  # noqa: E402
from zhivex_ai.catalog import ModelCatalog, ModelCatalogEntry, ModelPricing, default_model_catalog  # noqa: E402

ACKNOWLEDGED_PATH = ROOT / "docs/catalog-drift-acknowledged.json"
OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
# The default listing omits speech and transcription routes.
OPENROUTER_ALL_URL = f"{OPENROUTER_URL}?output_modalities=all"
ANTHROPIC_URL = "https://api.anthropic.com/v1/models"
TS_CATALOG = Path("packages/sdk/src/catalog/providers")
SOURCES = ("openrouter", "anthropic", "typescript")

Finding = dict[str, Any]
Fetch = Callable[[str, dict[str, str]], Any]

_OPENROUTER_HOSTS = {
    "openai": "openai", "anthropic": "anthropic", "google": "gemini", "moonshotai": "kimi",
    "deepseek": "deepseek", "qwen": "qwen", "meta": "meta",
}
# OpenRouter IDs that name a model the direct host calls differently.
_OPENROUTER_ALIASES = {"meta/muse-ember": "muse-ember-1.0", "meta/muse-wonder": "muse-wonder-1.0"}
# OpenRouter prices for these hosts and for open-weight models often come from
# third parties, so they say little about the direct API.
_NO_DIRECT_PRICE = {"deepseek", "qwen"}
_OPENROUTER_RATES = {
    "input_per_1m_tokens": "prompt", "output_per_1m_tokens": "completion",
    "cached_input_per_1m_tokens": "input_cache_read", "cache_write_per_1m_tokens": "input_cache_write",
}
# Bare Vertex partner IDs that select a publisher route.
_VERTEX_PUBLISHERS = {"claude-": "anthropic", "grok-": "xai", "muse-": "meta", "gpt-": "openai"}
_TS_RATES = {
    "input_per_1m_tokens": "inputCostPer1kTokens", "output_per_1m_tokens": "outputCostPer1kTokens",
    "cached_input_per_1m_tokens": "cachedInputCostPer1kTokens",
    "cache_write_per_1m_tokens": "cacheWriteCostPer1kTokens",
}
_ANTHROPIC_CAPABILITIES = {
    "vision": "image_input", "structured_output": "structured_outputs",
    "reasoning": "thinking",
}


def _finding(source: str, kind: str, provider: str, model_id: str, **detail: Any) -> Finding:
    return {"source": source, "kind": kind, "provider": provider, "model_id": model_id, **detail}


def finding_key(finding: Finding) -> str:
    """Stable identity of a finding, including the upstream value so a later change resurfaces."""
    parts = [finding["source"], finding["kind"], finding["provider"], finding["model_id"]]
    if "field" in finding:
        parts.append(finding["field"])
    if "upstream" in finding:
        parts.append(json.dumps(finding["upstream"]))
    return " ".join(parts)


def _number(value: Any, scale: float = 1) -> float | None:
    if value is None or isinstance(value, (bool, dict, list)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    number = round(number * scale, 6)
    return int(number) if number.is_integer() else number


def _day(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value[:10]).isoformat()
    except ValueError:
        return None


def _compare(
    source: str, entry: ModelCatalogEntry, kind: str, field: str, current: Any, upstream: Any,
    *, report_missing: bool = True,
) -> Iterator[Finding]:
    if upstream is None or (current is None and not report_missing):
        return
    if isinstance(current, (int, float)) and isinstance(upstream, (int, float)):
        if math.isclose(current, upstream, rel_tol=1e-6, abs_tol=1e-9):
            return
    elif current == upstream:
        return
    yield _finding(source, kind, entry.provider, entry.model_id, field=field, catalog=current, upstream=upstream)


def _compare_rates(
    source: str, entry: ModelCatalogEntry, price: ModelPricing | None, upstream: dict[str, float | None],
    *, report_missing: bool,
) -> Iterator[Finding]:
    if price is None:
        if report_missing and entry.pricing is None and upstream.get("input_per_1m_tokens") is not None:
            yield _finding(source, "price-missing", entry.provider, entry.model_id,
                           field="input_per_1m_tokens", catalog=None, upstream=upstream["input_per_1m_tokens"])
        return
    # Zero token rates are placeholders on models billed per unit.
    unit_only = price.input_per_1m_tokens is None and price.output_per_1m_tokens is None
    for field, value in upstream.items():
        if unit_only and value == 0 and field.endswith("_per_1m_tokens"):
            continue
        yield from _compare(source, entry, "price-drift", field, getattr(price, field), value,
                            report_missing=report_missing)


def _active_price(entry: ModelCatalogEntry, as_of: date) -> ModelPricing | None:
    return entry.pricing.for_date(as_of) if entry.pricing is not None else None


def _models(payload: Any, source: str) -> list[dict[str, Any]]:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        raise ValueError(f"{source} returned no models")
    return [item for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)]


# OpenRouter


def _direct_entry(catalog: ModelCatalog, route: str) -> tuple[str | None, str, ModelCatalogEntry | None]:
    vendor, _, name = route.partition("/")
    provider = _OPENROUTER_HOSTS.get(vendor)
    if provider is None:
        return None, name, None
    name = _OPENROUTER_ALIASES.get(route, name)
    if provider == "anthropic":
        name = name.replace(".", "-")
    return provider, name, catalog.find(provider, name)


def _openrouter_rates(pricing: dict[str, Any]) -> dict[str, float | None]:
    rates = {field: _number(pricing.get(key), 1_000_000) for field, key in _OPENROUTER_RATES.items()}
    for override in pricing.get("overrides") or ():
        threshold = override.get("min_prompt_tokens") if isinstance(override, dict) else None
        if isinstance(threshold, int):
            rates["long_context_threshold_tokens"] = threshold
            rates["long_context_input_per_1m_tokens"] = _number(override.get("prompt"), 1_000_000)
            rates["long_context_output_per_1m_tokens"] = _number(override.get("completion"), 1_000_000)
            break
    return rates


def openrouter_findings(catalog: ModelCatalog, payload: Any, *, as_of: date, since: date) -> list[Finding]:
    source = "openrouter"
    models = {item["id"]: item for item in _models(payload, source)}
    findings: list[Finding] = []
    for entry in catalog.list():
        if entry.provider != "openrouter" or entry.availability == "retired":
            continue
        model = models.get(entry.model_id)
        if model is None:
            findings.append(_finding(source, "removed-upstream", entry.provider, entry.model_id))
            continue
        # Media routes reuse token fields for other units and list chat parameters
        # that the media clients do not expose, so compare only what is recorded.
        language = entry.api_surface == "language"
        pricing = model.get("pricing") or {}
        rates = _openrouter_rates(pricing)
        if not language:
            if entry.api_surface == "image" and pricing.get("image_output") is not None:
                rates["output_per_1m_tokens"] = _number(pricing["image_output"], 1_000_000)
            rates["per_request"] = _number(pricing.get("request"))
        findings += _compare_rates(source, entry, _active_price(entry, as_of), rates, report_missing=language)
        findings += _compare(source, entry, "limit-drift", "context_window_tokens",
                             entry.context_window_tokens, model.get("context_length"), report_missing=language)
        findings += _compare(source, entry, "limit-drift", "max_output_tokens", entry.max_output_tokens,
                             (model.get("top_provider") or {}).get("max_completion_tokens"), report_missing=False)
        findings += _compare(source, entry, "lifecycle-drift", "retirement_date",
                             entry.retirement_date, _day(model.get("expiration_date")))
        parameters = model.get("supported_parameters")
        if language and entry.capabilities is not None and isinstance(parameters, list):
            for field, parameter in (("tools", "tools"), ("structured_output", "structured_outputs"),
                                     ("reasoning", "reasoning")):
                findings += _compare(source, entry, "capability-drift", field,
                                     getattr(entry.capabilities, field), parameter in parameters)

    for route, model in models.items():
        if ":" in route or route.startswith("~") or route.startswith("openrouter/"):
            continue
        provider, name, entry = _direct_entry(catalog, route)
        outputs = (model.get("architecture") or {}).get("output_modalities") or ["text"]
        if "text" not in outputs:
            continue  # Discovery covers the default listing only.
        text_only = outputs == ["text"]
        if entry is not None:
            if (text_only and entry.api_surface == "language" and entry.availability in ("stable", "preview")
                    and provider not in _NO_DIRECT_PRICE and not model.get("is_open_weight")):
                findings += _compare_rates(source, entry, _active_price(entry, as_of),
                                           _openrouter_rates(model.get("pricing") or {}), report_missing=False)
            continue
        created = model.get("created")
        if not isinstance(created, (int, float)):
            continue
        released = datetime.fromtimestamp(created, timezone.utc).date()
        if released < since or catalog.find("openrouter", route) is not None:
            continue
        if provider == "meta" and model.get("is_open_weight"):
            provider = None  # Report open-weight releases as OpenRouter routes.
        if provider == "openai" and name.endswith("-pro") and catalog.find("openai", name.removesuffix("-pro")):
            continue  # OpenRouter exposes the pro reasoning mode as its own route.
        findings.append(_finding(source, "new-model", provider or "openrouter",
                                 name if provider else route, released=released.isoformat(), route=route))
    return findings


# Anthropic


def anthropic_findings(catalog: ModelCatalog, payload: Any) -> list[Finding]:
    source = "anthropic"
    findings: list[Finding] = []
    seen: set[str] = set()
    for model in _models(payload, source):
        lifecycle = model.get("lifecycle") or "active"
        entry = catalog.find("anthropic", model["id"])
        if entry is None:
            if lifecycle != "retired":
                findings.append(_finding(source, "new-model", "anthropic", model["id"],
                                         released=_day(model.get("created_at"))))
            continue
        seen.add(entry.model_id)
        current = entry.availability if entry.availability in ("deprecated", "retired") else "active"
        findings += _compare(source, entry, "lifecycle-drift", "availability", current, lifecycle)
        if lifecycle == "retired":
            continue
        findings += _compare(source, entry, "lifecycle-drift", "retirement_date",
                             entry.retirement_date, _day(model.get("retires_at")))
        findings += _compare(source, entry, "limit-drift", "context_window_tokens",
                             entry.context_window_tokens, model.get("max_input_tokens") or None)
        findings += _compare(source, entry, "limit-drift", "max_output_tokens",
                             entry.max_output_tokens, model.get("max_tokens") or None)
        capabilities = model.get("capabilities") or {}
        if entry.capabilities is not None:
            for field, key in _ANTHROPIC_CAPABILITIES.items():
                supported = (capabilities.get(key) or {}).get("supported")
                if isinstance(supported, bool):
                    findings += _compare(source, entry, "capability-drift", field,
                                         getattr(entry.capabilities, field), supported)
    for entry in catalog.list():
        # Limited models are absent for keys without access.
        if entry.provider == "anthropic" and entry.availability == "stable" and entry.model_id not in seen:
            findings.append(_finding(source, "removed-upstream", "anthropic", entry.model_id))
    return findings


# TypeScript catalog

_TS_TOKEN = re.compile(r"""
    (?P<skip>\s+|//[^\n]*|/\*.*?\*/)
  | (?P<string>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)
  | (?P<number>\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?)
  | (?P<name>[A-Za-z_$][\w$]*)
  | (?P<punct>\.\.\.|=>|.)
""", re.S | re.X)
_CLOSE = {"{": "}", "[": "]", "(": ")"}


class _TsLiteral:
    """Read object literals from a TypeScript fragment without executing it.

    Values that need evaluation, such as calls or arithmetic, become ``None``.
    """

    def __init__(self, text: str) -> None:
        self.tokens = [
            (match.lastgroup or "", match.group()) for match in _TS_TOKEN.finditer(text)
            if match.lastgroup != "skip"
        ]
        self.index = 0
        self.constants: dict[str, Any] = {}

    def peek(self, offset: int = 0) -> str:
        index = self.index + offset
        return self.tokens[index][1] if index < len(self.tokens) else ""

    def take(self) -> tuple[str, str]:
        if self.index >= len(self.tokens):
            raise ValueError("unexpected end of TypeScript fragment")
        token = self.tokens[self.index]
        self.index += 1
        return token

    def skip_until(self, *stops: str) -> None:
        depth: list[str] = []
        while self.peek() and (depth or self.peek() not in stops):
            _, token = self.take()
            if token in _CLOSE:
                depth.append(_CLOSE[token])
            elif depth and token == depth[-1]:
                depth.pop()

    def value(self) -> Any:
        kind, token = self.take()
        result: Any = None
        if token == "{":
            result = self.object()
        elif token == "[":
            result = self.array()
        elif kind == "string":
            result = token[1:-1]
        elif kind == "number":
            number = float(token.replace("_", ""))
            result = int(number) if number.is_integer() else number
        elif token in ("true", "false"):
            result = token == "true"
        elif kind == "name":
            result = self.constants.get(token)
            if self.peek() == "(" and isinstance(result, dict):
                self.skip_until(",", "}", "]", ";")
                return result
        elif token == "(":
            self.index -= 1
            self.skip_until(",", "}", "]", ";")
            return None
        if self.peek() == "as":
            self.skip_until(",", "}", "]", ";")
        if self.peek() not in (",", "}", "]", ";", ""):
            self.skip_until(",", "}", "]", ";")
            return None
        return result

    def object(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        while self.peek() != "}":
            kind, token = self.take()
            if token == ",":
                continue
            if token == "...":
                spread = self.value()
                if isinstance(spread, dict):
                    result.update(spread)
                continue
            key = token[1:-1] if kind == "string" else token
            if self.peek() == ":":
                self.take()
                result[key] = self.value()
            else:
                result[key] = self.constants.get(key)
                self.skip_until(",", "}")
        self.take()
        return result

    def array(self) -> list[Any]:
        result: list[Any] = []
        while self.peek() != "]":
            if self.peek() == ",":
                self.take()
            elif self.peek() == "...":
                self.take()
                self.skip_until(",", "]")
            else:
                result.append(self.value())
        self.take()
        return result

    def fragment(self) -> dict[str, Any]:
        while self.peek():
            _, token = self.take()
            if token == "defineModelCatalogFragment" and self.peek() == "(" and self.peek(1) == "{":
                self.index += 2
                return self.object()
            if token != "const" or self.peek(-2) == "as":
                continue
            _, name = self.take()
            self.skip_until("=")
            self.take()
            if self.peek() == "defineModelCatalogFragment":
                continue
            if self.peek() == "(":
                # Keep the literal object a helper returns, such as shared limits.
                start = self.index
                self.skip_until("=>", ";")
                if self.peek() != "=>":
                    self.index = start
                    continue
                self.take()
                if self.peek() == "{":
                    while self.peek() and self.peek() not in ("return", "export"):
                        self.take()
                    if self.peek() != "return":
                        continue
                    self.take()
                elif self.peek() == "(" and self.peek(1) == "{":
                    self.take()
                    self.take()
                    self.constants[name] = self.object()
                    continue
            self.constants[name] = self.value()
        raise ValueError("no defineModelCatalogFragment call found")


def load_typescript_catalog(root: Path, providers: Iterable[str]) -> list[dict[str, Any]]:
    directory = root / TS_CATALOG
    entries: list[dict[str, Any]] = []
    for provider in sorted(providers):
        path = directory / f"{provider}.ts"
        if not path.is_file():
            continue
        fragment = _TsLiteral(path.read_text("utf-8")).fragment()
        rows = fragment.get("entries")
        if not isinstance(rows, list):
            raise ValueError(f"{path.name} has no readable entries")
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("modelId"), str):
                raise ValueError(f"{path.name} has an entry this reader cannot parse")
            entries.append({**row, "provider": provider,
                            "capturedAt": fragment.get("pricingEffectiveAt") or fragment.get("verifiedAt")})
    if not entries:
        raise ValueError(f"no TypeScript catalog entries under {directory}")
    return entries


def _ts_price_findings(
    entry: ModelCatalogEntry, row: dict[str, Any], rates: dict[str, float | None], as_of: date,
) -> list[Finding]:
    # TypeScript stores one snapshot, which may match the window it captured or today's.
    terms = row.get("pricingTerms") or {}
    captured = _day(terms.get("validThrough")) or _day(terms.get("verifiedAt")) or _day(row.get("capturedAt"))
    windows = [_active_price(entry, as_of)]
    if captured and (earlier := _active_price(entry, date.fromisoformat(captured))) is not None:
        windows.append(earlier)
    return min((list(_compare_rates("typescript", entry, window, rates, report_missing=True))
                for window in windows), key=len)


def _ts_entry(catalog: ModelCatalog, provider: str, names: Iterable[str]) -> ModelCatalogEntry | None:
    for name in names:
        if (found := catalog.find(provider, name)) is not None:
            return found
        if provider == "vertex":
            for prefix, publisher in _VERTEX_PUBLISHERS.items():
                if name.startswith(prefix) and (found := catalog.find(provider, f"{publisher}/{name}")):
                    return found
    return None


def typescript_findings(catalog: ModelCatalog, rows: Iterable[dict[str, Any]], *, as_of: date) -> list[Finding]:
    source = "typescript"
    findings: list[Finding] = []
    for row in rows:
        provider, model_id = row["provider"], row["modelId"]
        lifecycle = row.get("lifecycle") or {}
        retired, deprecated = _day(lifecycle.get("retiredAt")), _day(lifecycle.get("deprecatedAt"))
        gone = retired is not None and retired <= as_of.isoformat()
        aliases = [alias for alias in row.get("aliases") or () if isinstance(alias, str)]
        entry = _ts_entry(catalog, provider, (model_id, *aliases))
        if entry is None:
            if not gone and not deprecated:
                findings.append(_finding(source, "new-model", provider, model_id))
            continue
        if entry.availability == "retired":
            continue
        if gone:
            findings.append(_finding(source, "lifecycle-drift", provider, entry.model_id, field="availability",
                                     catalog=entry.availability, upstream="retired"))
            continue
        if deprecated and entry.availability != "deprecated":
            findings.append(_finding(source, "lifecycle-drift", provider, entry.model_id, field="availability",
                                     catalog=entry.availability, upstream="deprecated"))
        findings += _compare(source, entry, "lifecycle-drift", "retirement_date", entry.retirement_date, retired)
        rates = {field: _number(row.get(key), 1_000) for field, key in _TS_RATES.items()}
        tier = row.get("longContextPricing")
        if isinstance(tier, dict):
            rates["long_context_threshold_tokens"] = _number(tier.get("inputTokenThreshold"))
            for side in ("input", "output"):
                base, factor = rates[f"{side}_per_1m_tokens"], _number(tier.get(f"{side}Multiplier"))
                if base is not None and factor is not None:
                    rates[f"long_context_{side}_per_1m_tokens"] = _number(base, factor)
        findings += _ts_price_findings(entry, row, rates, as_of)
        window = "max_input_tokens" if row.get("contextWindowType") == "input" else "context_window_tokens"
        for field, key in ((window, "contextWindowTokens"), ("max_input_tokens", "maxInputTokens"),
                           ("max_output_tokens", "maxOutputTokens")):
            findings += _compare(source, entry, "limit-drift", field, getattr(entry, field), _number(row.get(key)))
    return findings


# Transport and reporting


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None  # Never forward credentials to another location.


def fetch_json(url: str, headers: dict[str, str]) -> Any:
    request = Request(url, headers={"accept": "application/json", "user-agent": "zhivex-catalog-drift", **headers})
    with build_opener(_NoRedirect).open(request, timeout=30) as response:
        return json.load(response)


def fetch_openrouter(fetch: Fetch = fetch_json) -> dict[str, Any]:
    models: list[Any] = []
    url: str | None = OPENROUTER_ALL_URL
    for _ in range(20):
        page = fetch(url or OPENROUTER_URL, {})
        models += _models(page, "openrouter")
        following = (page.get("links") or {}).get("next")
        if not following:
            return {"data": models}
        url = urljoin(OPENROUTER_URL, following)
        if not url.startswith(OPENROUTER_URL):
            raise ValueError("openrouter pagination left the models endpoint")
    raise ValueError("openrouter pagination did not end")


def fetch_anthropic(api_key: str, fetch: Fetch = fetch_json) -> dict[str, Any]:
    headers = {"authorization": f"Bearer {api_key}", "anthropic-version": "2026-10-21"}
    query = [("limit", "1000"), *(("lifecycle[]", stage) for stage in ("active", "deprecated", "retired"))]
    models: list[Any] = []
    cursor: str | None = None
    for _ in range(20):
        params = [*query, ("after_id", cursor)] if cursor else query
        page = fetch(f"{ANTHROPIC_URL}?{urlencode(params)}", headers)
        models += _models(page, "anthropic")
        cursor = page.get("last_id")
        if not page.get("has_more") or not cursor:
            return {"data": models}
    raise ValueError("anthropic pagination did not end")


def render_markdown(report: dict[str, Any]) -> str:
    def cell(value: Any) -> str:
        return "" if value is None else str(value).replace("|", "\\|").replace("\n", " ")

    lines = [f"# Catalog drift on {report['as_of']}", ""]
    lines += [f"- {name}: {cell(status)}" for name, status in report["sources"].items()]
    lines += ["", f"{len(report['findings'])} new findings, {report['acknowledged']} acknowledged.", ""]
    if report["findings"]:
        lines += ["| Source | Kind | Provider | Model | Detail |", "| --- | --- | --- | --- | --- |"]
        for item in report["findings"]:
            if "catalog" in item:
                detail = f"{item['field']}: {cell(item['catalog']) or 'unset'} -> {cell(item['upstream'])}"
            elif "field" in item:
                detail = f"{item['field']}: {cell(item['upstream'])}"
            else:
                detail = cell(item.get("released"))
            lines.append("| " + " | ".join(cell(item[key]) for key in ("source", "kind", "provider", "model_id"))
                         + f" | {detail} |")
    return "\n".join(lines) + "\n"


def _read(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", choices=SOURCES, help="Repeat to select sources.")
    parser.add_argument("--as-of", type=date.fromisoformat, default=None)
    parser.add_argument("--since", type=date.fromisoformat, default=None,
                        help="Report OpenRouter releases from this date. Defaults to the acknowledged review date.")
    parser.add_argument("--openrouter-file", type=Path, help="Saved /api/v1/models response.")
    parser.add_argument("--anthropic-file", type=Path, help="Saved /v1/models response.")
    parser.add_argument("--typescript-root", type=Path, help="Checkout of Zhivex/zhivex-ai-sdk.")
    parser.add_argument("--acknowledged", type=Path, default=ACKNOWLEDGED_PATH)
    parser.add_argument("--acknowledge", action="store_true",
                        help="Record every current finding of the checked sources as acknowledged.")
    parser.add_argument("--output", type=Path, help="Write the JSON report here instead of stdout.")
    parser.add_argument("--markdown", type=Path, help="Also write a Markdown summary.")
    args = parser.parse_args(argv)

    as_of = args.as_of or datetime.now(timezone.utc).date()
    baseline = _read(args.acknowledged) if args.acknowledged.is_file() else {}
    known: set[str] = set(baseline.get("findings", ()))
    since = args.since or date.fromisoformat(baseline.get("openrouter_since", as_of.isoformat()))
    catalog = default_model_catalog
    api_key = os.getenv("ANTHROPIC_API_KEY")

    checks: dict[str, Callable[[], list[Finding]] | str] = {
        "openrouter": lambda: openrouter_findings(
            catalog, _read(args.openrouter_file) if args.openrouter_file else fetch_openrouter(),
            as_of=as_of, since=since),
        "anthropic": (lambda: anthropic_findings(
            catalog, _read(args.anthropic_file) if args.anthropic_file else fetch_anthropic(api_key or "")))
        if args.anthropic_file or api_key else "skipped: ANTHROPIC_API_KEY is not set",
        "typescript": (lambda: typescript_findings(
            catalog, load_typescript_catalog(args.typescript_root, {e.provider for e in catalog.list()}),
            as_of=as_of))
        if args.typescript_root else "skipped: --typescript-root is not set",
    }
    findings = [
        _finding("catalog", f"price-{alert['status']}", alert["provider"], alert["model_id"],
                 field="effective_until", upstream=alert["effective_until"])
        for alert in pricing_alerts(catalog, as_of=as_of, within_days=14)
    ] + [
        _finding("catalog", f"retirement-{alert['status']}", alert["provider"], alert["model_id"],
                 field="retirement_date", upstream=alert["retirement_date"])
        for alert in retirement_alerts(catalog, as_of=as_of, within_days=14)
    ]
    statuses: dict[str, str] = {}
    checked = {"catalog"}
    for name in args.source or SOURCES:
        check = checks[name]
        if isinstance(check, str):
            statuses[name] = check
            continue
        try:
            findings += check()
        except (OSError, ValueError, TypeError, AttributeError, RecursionError) as error:
            statuses[name] = f"failed: {type(error).__name__}: {error}"
            continue
        statuses[name] = "checked"
        checked.add(name)

    keys = {finding_key(item) for item in findings}
    if args.acknowledge:
        known = {key for key in known if key.split(" ", 1)[0] not in checked} | keys
        args.acknowledged.write_text(json.dumps(
            {"openrouter_since": since.isoformat(), "findings": sorted(known)}, indent=2) + "\n", "utf-8")
    fresh = sorted((item for item in findings if finding_key(item) not in known), key=finding_key)
    report = {"as_of": as_of.isoformat(), "sources": statuses, "acknowledged": len(findings) - len(fresh),
              "findings": fresh}
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, "utf-8")
    else:
        print(text, end="")
    if args.markdown:
        args.markdown.write_text(render_markdown(report), "utf-8")
    if any(status.startswith("failed") for status in statuses.values()):
        return 2
    return int(bool(fresh))


if __name__ == "__main__":
    raise SystemExit(main())
