"""Generated stability docs, consolidated guides, offline quickstart and example models."""

from __future__ import annotations

import ast
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import zhivex_ai
from scripts import check_example_models, generate_stability_docs
from zhivex_ai import api_stability
from zhivex_ai.catalog import ModelCatalog, ModelCatalogEntry

ROOT = Path(__file__).resolve().parents[1]
OFFLINE_OUTPUT = "{'project': 'Apollo', 'status': 'on track'}\nApollo is on track.\n"


def _read(relative: str) -> str:
    return (ROOT / relative).read_text("utf-8")


def test_stability_doc_matches_the_manifest() -> None:
    document = _read("STABILITY.md")
    assert generate_stability_docs.find_misplaced_symbols(document) == []
    assert generate_stability_docs.render_document(document) == document


def test_stability_check_rejects_misplaced_and_stale_symbols() -> None:
    document = _read("STABILITY.md")
    misplaced = document.replace("### Beta scope notes\n", "### Beta scope notes\n\n- Fixtures: `JsonValue`\n")
    assert generate_stability_docs.find_misplaced_symbols(misplaced) == [
        "JsonValue is stable but is listed under '## Beta'."
    ]
    stale = document.replace("`generate_text`", "`removed_export`", 1)
    assert generate_stability_docs.render_document(stale) == document


def test_manifest_declares_each_export_once() -> None:
    tree = ast.parse(_read("src/zhivex_ai/api_stability.py"))
    declared: list[str] = []
    assigned: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        assigned.append(name)
        if name.endswith("_EXPORTS"):
            declared += [
                child.value
                for child in ast.walk(node.value)
                if isinstance(child, ast.Constant) and isinstance(child.value, str)
            ]
    assert len(assigned) == len(set(assigned))
    assert sorted(declared) == sorted(zhivex_ai.__all__)


@pytest.mark.parametrize(
    ("level", "namespaces"),
    [
        ("beta", generate_stability_docs.BETA_NAMESPACES),
        ("experimental", generate_stability_docs.EXPERIMENTAL_NAMESPACES),
    ],
)
def test_every_unstable_root_export_has_a_focused_namespace(level: str, namespaces: tuple[str, ...]) -> None:
    homes = generate_stability_docs.namespace_homes(level, namespaces)
    stability = _read("STABILITY.md")
    for name, namespace in homes.items():
        assert getattr(importlib.import_module(namespace), name) is getattr(zhivex_ai, name)
    for namespace in namespaces:
        assert f"`{namespace}`" in stability


def test_beta_namespaces_hold_only_beta_exports() -> None:
    seen: list[str] = []
    for namespace in generate_stability_docs.BETA_NAMESPACES:
        if namespace.startswith("zhivex_ai.beta."):
            module = importlib.import_module(namespace)
            assert "Beta" in (module.__doc__ or "")
            seen += module.__all__
    assert len(seen) == len(set(seen))
    assert set(seen) <= api_stability.BETA_EXPORTS


def test_contributor_guide_names_every_tier1_provider() -> None:
    path = ROOT / "AGENTS.md"
    if not path.exists():
        pytest.skip("AGENTS.md is not part of the source distribution")
    line = next(line for line in path.read_text("utf-8").splitlines() if "tier-1 provider factories" in line)
    for provider in ("OpenAI", "Anthropic", "Azure OpenAI", "Gemini", "Vertex", "Qwen", "Kimi", "DeepSeek", "Meta", "vLLM"):
        assert provider in line


def test_operational_guidance_lives_in_one_guide() -> None:
    for legacy in ("PRODUCTION_APIS.md", "docs/PRODUCTION.md"):
        assert "OPERATIONS.md" in _read(legacy)
    operations = _read("docs/OPERATIONS.md")
    for heading in ("## Recommended Pattern", "## Streaming", "## Gateway APIs", "## Approval Ownership", "## Recovery"):
        assert heading in operations


def _run_offline(args: list[str], source: str | None = None) -> str:
    environment = {key: value for key, value in os.environ.items() if not key.endswith("_API_KEY")}
    result = subprocess.run(
        [sys.executable, *args], input=source, env=environment, capture_output=True, text=True, timeout=60, check=True
    )
    return result.stdout


def test_offline_quickstart_runs_without_credentials() -> None:
    assert _run_offline([str(ROOT / "examples/agents/quickstart_offline.py")]) == OFFLINE_OUTPUT


@pytest.mark.parametrize("document", ["README.md", "docs/QUICKSTART.md"])
def test_first_documented_example_runs_offline(document: str) -> None:
    match = re.search(r"```python\n(.*?)```", _read(document), re.DOTALL)
    assert match is not None
    assert _run_offline(["-"], match.group(1)) == OFFLINE_OUTPUT


def test_offline_quickstart_imports_only_stable_exports_from_the_root() -> None:
    sources = [_read("examples/agents/quickstart_offline.py")]
    for document in ("README.md", "docs/QUICKSTART.md"):
        match = re.search(r"```python\n(.*?)```", _read(document), re.DOTALL)
        assert match is not None
        sources.append(match.group(1))
    for source in sources:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and node.module == "zhivex_ai":
                assert {alias.name for alias in node.names} <= set(api_stability.STABLE_EXPORTS)


def test_examples_use_current_models() -> None:
    assert check_example_models.main([]) == 0


CATALOG = ModelCatalog(
    [
        ModelCatalogEntry("gemini", "shared-1", availability="deprecated", replacement_model_id="shared-2"),
        ModelCatalogEntry("vertex", "shared-1"),
        ModelCatalogEntry("openai", "old-1", availability="retired"),
        ModelCatalogEntry("azure-openai", "old-1"),
        ModelCatalogEntry("qwen", "gone-1", aliases=("gone",), availability="retired"),
    ]
)


@pytest.mark.parametrize(
    ("path", "source", "expected"),
    [
        ("a.py", 'create_gemini()("shared-1")', ["shared-1"]),
        ("a.py", 'create_vertex()("shared-1")', []),
        ("a.py", 'provider = create_gemini()\nmodel = "shared-1"', ["shared-1"]),
        ("a.py", 'create_azure_openai()("old-1")', []),
        ("a.py", '"""gone-1 was retired."""\nmodel = "gone"', ["gone"]),
        ("a.py", 'model = "gemini-2.5-flash-preview-tts"', ["gemini-2.5-flash-preview-tts"]),
        ("a.md", "`gone-1` is retired.\n```bash\nexport ZHIVEX_SMOKE_OPENAI_MODEL=old-1\n```", ["old-1"]),
        (".env.example", "# ZHIVEX_SMOKE_AZURE_OPENAI_MODEL=old-1\nZHIVEX_SMOKE_GEMINI_MODEL=shared-1", ["shared-1"]),
    ],
)
def test_example_model_check_flags_outdated_models(path: str, source: str, expected: list[str]) -> None:
    findings = check_example_models.check_source(path, source, CATALOG)
    assert [finding.model_id for finding in findings] == expected
