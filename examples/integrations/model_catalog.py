"""Compare Flash standard pricing across the year boundary without API calls."""

from dataclasses import replace
from datetime import date

from zhivex_ai import ModelPricing, create_model_catalog, default_model_catalog


def vertex_flash_pricing(location: str) -> ModelPricing:
    """Vertex 3.8 Flash Standard PayGo, USD per million tokens."""
    if location not in {"global", "us", "eu"}:
        raise ValueError("Choose global, us or eu for this example.")
    global_route = location == "global"
    source = "https://cloud.google.com/model-garden/pricing"
    return ModelPricing(
        currency="USD",
        source_url=source,
        input_per_1m_tokens=0.75 if global_route else 0.825,
        output_per_1m_tokens=3.75 if global_route else 4.125,
        cached_input_per_1m_tokens=0.075 if global_route else 0.0825,
        effective_from="2026-09-02",
        effective_until="2026-12-31",
        next_pricing=ModelPricing(
            currency="USD",
            source_url=source,
            input_per_1m_tokens=1.50 if global_route else 1.65,
            output_per_1m_tokens=7.50 if global_route else 8.25,
            cached_input_per_1m_tokens=0.15 if global_route else 0.165,
            effective_from="2027-01-01",
        ),
    )


def main() -> None:
    model = "gemini-3.8-flash"
    direct = default_model_catalog.find("gemini", model)
    vertex = default_model_catalog.find("vertex", model)
    assert direct is not None and vertex is not None
    # Use the same location when configuring create_vertex().
    catalog = create_model_catalog([
        direct,
        replace(vertex, regions=("eu",), pricing=vertex_flash_pricing("eu")),
    ])
    for entry in catalog.list():
        assert entry.pricing is not None
        for day in (date(2026, 12, 31), date(2027, 1, 1)):
            rate = entry.pricing.for_date(day)
            assert rate is not None
            print(day, entry.provider, rate.currency, rate.output_per_1m_tokens, "per 1M output tokens")
    retiring = default_model_catalog.find("qwen", "qwen3.5-plus")
    assert retiring is not None
    print(retiring.model_id, "retires on", retiring.retirement_date, "->", retiring.replacement_model_id)
    neon = default_model_catalog.find("gemini", "gemini-4-neon")
    assert neon is not None and neon.pricing is not None
    scheduled = neon.pricing.for_date(date(2027, 1, 12))
    assert scheduled is not None
    print(neon.model_id, scheduled.cache_write_per_1m_tokens, "per 1M cache-write tokens from", scheduled.effective_from)
    live = default_model_catalog.find("openai", "gpt-live-1.2")
    music = default_model_catalog.find("gemini", "lyria-4")
    assert live is not None and live.pricing is not None and music is not None and music.pricing is not None
    print(live.model_id, live.pricing.per_minute, "per minute;", music.model_id, music.pricing.per_request, "per request")


if __name__ == "__main__":
    main()
