"""Fail when examples use retired or deprecated models from the bundled catalog.

The check reads only catalog availability, so results change when the catalog
changes and never because a date passed.
"""

from __future__ import annotations

import argparse
import ast
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from zhivex_ai.catalog import ModelCatalog, ModelCatalogEntry, default_model_catalog

ROOT = Path(__file__).resolve().parents[1]
OUTDATED = {"deprecated", "retired"}
# Retired upstream IDs that the catalog no longer lists.
UNCATALOGED_RETIRED = {
    "gemini-2.5-flash-preview-tts": "gemini-3.8-flash-tts",
    "gemini-2.5-pro-preview-tts": "gemini-3.8-flash-tts",
    "gpt-4o-mini-tts": "gpt-realtime-2.1-mini",
    "tts-1": "gpt-realtime-2.1-mini",
    "tts-1-hd": "gpt-realtime-2.1-mini",
}
# (path, model ID) pairs that intentionally demonstrate lifecycle metadata.
ALLOWED = {("examples/integrations/model_catalog.py", "qwen3.5-plus")}
# Historical records keep the IDs that were current when they were written.
HISTORICAL = ("docs/releases/", "docs/validation/", "docs/adr/", "docs/MODEL_REFRESH_")

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]*")
_FACTORY = re.compile(r"\bcreate_([a-z_]+)\(")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    model_id: str
    provider: str
    availability: str
    replacement: str | None

    def __str__(self) -> str:
        hint = f"; use {self.replacement}" if self.replacement else ""
        return f"{self.path}:{self.line}: {self.model_id} is {self.availability} on {self.provider}{hint}"


def _factories(source: str) -> set[str]:
    return {name.replace("_", "-") for name in _FACTORY.findall(source)}


def _named(text: str, providers: set[str]) -> set[str]:
    lowered = text.lower().replace("_", "-")
    found = {provider for provider in providers if provider in lowered}
    if "azure" in lowered:
        found.add("azure-openai")
        if "openai" not in re.sub(r"azure[- ]?openai", "", lowered):
            found.discard("openai")
    return found & providers


def _python_uses(source: str) -> Iterator[tuple[int, str, str, str]]:
    lines = source.splitlines()
    tree = ast.parse(source)
    docstrings = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            yield node.lineno, node.value, lines[node.lineno - 1], source


def _markdown_uses(source: str) -> Iterator[tuple[int, str, str, str]]:
    block: list[tuple[int, str]] = []
    inside = False
    for number, line in enumerate(source.splitlines(), 1):
        if line.lstrip().startswith("```"):
            if inside:
                context = "\n".join(text for _, text in block)
                for block_number, text in block:
                    for token in _TOKEN.findall(text):
                        yield block_number, token.rstrip(".:/-"), text, context
                block = []
            inside = not inside
        elif inside:
            block.append((number, line))


def _env_uses(source: str) -> Iterator[tuple[int, str, str, str]]:
    for number, line in enumerate(source.splitlines(), 1):
        _, separator, value = line.partition("=")
        if separator:
            yield number, value.strip().strip("\"'"), line, ""


def _candidates(entries: list[ModelCatalogEntry], line: str, context: str) -> list[ModelCatalogEntry]:
    providers = {entry.provider for entry in entries}
    for scope in (_named(line, providers), _factories(context) & providers):
        if scope:
            return [entry for entry in entries if entry.provider in scope]
    return entries


def check_source(path: str, source: str, catalog: ModelCatalog = default_model_catalog) -> list[Finding]:
    index: dict[str, list[ModelCatalogEntry]] = defaultdict(list)
    for entry in catalog.list():
        for identifier in (entry.model_id, *entry.aliases):
            index[identifier].append(entry)
    if path.endswith((".py", ".py.template")):
        uses = _python_uses(source)
    elif path.endswith(".md"):
        uses = _markdown_uses(source)
    else:
        uses = _env_uses(source)

    findings: list[Finding] = []
    for line_number, model_id, line, context in uses:
        if (path, model_id) in ALLOWED:
            continue
        if model_id not in index:
            if model_id in UNCATALOGED_RETIRED:
                findings.append(Finding(path, line_number, model_id, "its provider", "retired", UNCATALOGED_RETIRED[model_id]))
            continue
        candidates = _candidates(index[model_id], line, context)
        if all(entry.availability in OUTDATED for entry in candidates):
            entry = candidates[0]
            findings.append(
                Finding(path, line_number, model_id, entry.provider, entry.availability, entry.replacement_model_id)
            )
    return findings


def example_paths(root: Path = ROOT) -> list[Path]:
    paths = [root / "README.md", root / ".env.example"]
    paths += sorted((root / "examples").rglob("*.py")) + sorted((root / "examples").rglob("*.md"))
    paths += sorted((root / "src" / "zhivex_ai" / "templates").rglob("*.py.template"))
    paths += [
        path
        for path in sorted((root / "docs").rglob("*.md"))
        if not path.relative_to(root).as_posix().startswith(HISTORICAL)
    ]
    return [path for path in paths if path.is_file()]


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    findings = [
        finding
        for path in example_paths()
        for finding in check_source(path.relative_to(ROOT).as_posix(), path.read_text("utf-8"))
    ]
    for finding in findings:
        print(finding)
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
