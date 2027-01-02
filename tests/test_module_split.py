"""Compatibility checks for internals extracted from large modules."""
from __future__ import annotations

import ast
import importlib
import inspect
import pickle
import tomllib
from pathlib import Path
from typing import get_type_hints

import pytest

import zhivex_ai
from zhivex_ai import gateway

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "zhivex_ai"

SPLITS = {
    "zhivex_ai.agent": ["_agent_provider_events"],
    "zhivex_ai.gateway": ["_gateway_contracts", "_gateway_routing", "_gateway_attempts", "_gateway_streams"],
    "zhivex_ai.providers.openai_compat": [
        f"_openai_compat_{name}" for name in ("http", "requests", "resources", "realtime")
    ],
}
CASES = [(facade, f"{facade.rsplit('.', 1)[0]}.{name}") for facade, names in SPLITS.items() for name in names]


def _source(module: str) -> str:
    return (ROOT / "src" / Path(*module.split("."))).with_suffix(".py").read_text()


def _definitions(module: str) -> list[ast.stmt]:
    return [
        node for node in ast.parse(_source(module)).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]


@pytest.mark.parametrize(("facade", "internal"), CASES)
def test_moved_objects_keep_their_original_import_path(facade: str, internal: str) -> None:
    public, private = importlib.import_module(facade), importlib.import_module(internal)
    definitions = _definitions(internal)
    assert definitions
    for node in definitions:
        value = getattr(private, node.name)
        assert getattr(public, node.name) is value
        assert value.__module__ == facade
        assert pickle.loads(pickle.dumps(value)) is value
        if inspect.isclass(value):
            get_type_hints(value)


@pytest.mark.parametrize(("facade", "pattern"), [
    ("gateway", "_gateway_*.py"),
    ("openai_compat", "providers/_openai_compat_*.py"),
])
def test_extracted_modules_do_not_import_their_facade(facade: str, pattern: str) -> None:
    paths = sorted(PACKAGE.glob(pattern))
    assert paths
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[-1] != facade, path.name


def test_gateway_values_pickle_with_historical_paths() -> None:
    message = zhivex_ai.GatewayMessage(role="user", content="hello")
    payload = pickle.dumps(message)
    assert b"zhivex_ai.gateway" in payload
    assert pickle.loads(payload) == message
    assert zhivex_ai.GatewayMessage is gateway.GatewayMessage


def test_static_analysis_covers_the_whole_package() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]
    assert "src/zhivex_ai" in config["mypy"]["files"]
    assert {"B", "ASYNC", "PLE"} <= set(config["ruff"]["lint"]["select"])
