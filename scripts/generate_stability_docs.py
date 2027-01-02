"""Generate and verify the export inventories in STABILITY.md from the manifest."""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhivex_ai import beta  # noqa: E402
from zhivex_ai.api_stability import API_STABILITY, STABLE_COHORTS  # noqa: E402

DOC_PATH = ROOT / "STABILITY.md"
LEVELS = {"stable": "Stable", "beta": "Beta", "experimental": "Experimental"}
COHORT_TITLES = {
    "core": "Core",
    "workflows": "Workflows",
    "local-persistence-and-catalog": "Local persistence and catalogs",
    "realtime": "Realtime compatibility cohort",
}
# Earlier namespaces win when a symbol has more than one home.
BETA_NAMESPACES = (
    "zhivex_ai.evals",
    "zhivex_ai.workflows",
    "zhivex_ai.integrations.protocols",
    "zhivex_ai.integrations.responses",
    *sorted(f"zhivex_ai.beta.{module.name}" for module in pkgutil.iter_modules(beta.__path__)),
)
EXPERIMENTAL_NAMESPACES = ("zhivex_ai.experimental.providers",)
_SYMBOL = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)(?:\(\.\.\.\)|\(\))?`")


def _markers(level: str) -> tuple[str, str]:
    name = level.upper()
    return f"<!-- BEGIN GENERATED {name} EXPORTS -->", f"<!-- END GENERATED {name} EXPORTS -->"


def _symbols(names: list[str] | set[str] | frozenset[str]) -> str:
    return ", ".join(f"`{name}`" for name in sorted(names))


def _exports(level: str) -> set[str]:
    return {name for name, entry in API_STABILITY.items() if entry.level == level}


def namespace_homes(level: str, namespaces: tuple[str, ...]) -> dict[str, str]:
    """Map each export of ``level`` to its recommended focused namespace."""
    pending = _exports(level)
    homes: dict[str, str] = {}
    for namespace in namespaces:
        for name in importlib.import_module(namespace).__all__:
            if name in pending:
                homes[name] = namespace
                pending.remove(name)
    if pending:
        raise SystemExit(f"{level} exports without a focused namespace: {', '.join(sorted(pending))}")
    return homes


def _by_namespace(homes: dict[str, str]) -> list[str]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for name, namespace in homes.items():
        grouped[namespace].append(name)
    return [f"- `{namespace}`: {_symbols(names)}" for namespace, names in sorted(grouped.items())]


def render_block(level: str) -> str:
    exports = _exports(level)
    lines = [f"{len(exports)} root exports are {LEVELS[level]}.", ""]
    if level == "stable":
        for cohort, names in STABLE_COHORTS.items():
            lines += [f"### {COHORT_TITLES.get(cohort, cohort)}", ""]
            grouped: dict[str, list[str]] = defaultdict(list)
            for name in names:
                grouped[API_STABILITY[name].category].append(name)
            lines += [f"- {category}: {_symbols(members)}" for category, members in sorted(grouped.items())]
            lines.append("")
    elif level == "beta":
        lines += [*_by_namespace(namespace_homes(level, BETA_NAMESPACES)), ""]
    else:
        lines += [*_by_namespace(namespace_homes(level, EXPERIMENTAL_NAMESPACES)), ""]
    notes = [f"- `{name}`: {API_STABILITY[name].notes}" for name in sorted(exports) if API_STABILITY[name].notes]
    if notes:
        lines += ["Manifest notes:", "", *notes, ""]
    begin, end = _markers(level)
    return "\n".join([begin, *lines[:-1], end])


def _split(document: str, level: str) -> tuple[str, str, str]:
    begin, end = _markers(level)
    if document.count(begin) != 1 or document.count(end) != 1:
        raise SystemExit(f"STABILITY.md needs exactly one {begin} block.")
    before, rest = document.split(begin)
    block, after = rest.split(end)
    return before, f"{begin}{block}{end}", after


def render_document(document: str) -> str:
    for level in LEVELS:
        before, _, after = _split(document, level)
        document = before + render_block(level) + after
    return document


def find_misplaced_symbols(document: str) -> list[str]:
    """Report hand-written bullets that list an export under the wrong level."""
    problems: list[str] = []
    for level, title in LEVELS.items():
        before, _, after = _split(document, level)
        heading = f"\n## {title}\n"
        if heading not in before:
            problems.append(f"The generated {title} block must follow '## {title}'.")
            continue
        section = before.rsplit(heading, 1)[1] + after.split("\n## ", 1)[0]
        for line in section.splitlines():
            if not line.startswith("- "):
                continue
            for name in _SYMBOL.findall(line):
                entry = API_STABILITY.get(name)
                if entry is not None and entry.level != level:
                    problems.append(f"{name} is {entry.level} but is listed under '## {title}'.")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if STABILITY.md disagrees with the manifest.")
    args = parser.parse_args()
    current = DOC_PATH.read_text("utf-8")
    problems = find_misplaced_symbols(current)
    if problems:
        print("\n".join(problems))
        return 1
    expected = render_document(current)
    if args.check:
        if current != expected:
            print("STABILITY.md is stale; run python scripts/generate_stability_docs.py")
            return 1
        return 0
    DOC_PATH.write_text(expected, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
