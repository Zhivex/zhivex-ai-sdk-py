from __future__ import annotations

import json
import os
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from zhivex_ai import Agent, create_mock_language_model
from zhivex_ai.cli import build_parser, main
from zhivex_ai.messages import create_text_message
from zhivex_ai.types import GenerateResult


class ZhivexCliTests(unittest.TestCase):
    def test_parser_exposes_general_workflows(self) -> None:
        parser = build_parser()
        for command in ("inspect", "run", "eval", "serve", "playground"):
            with self.subTest(command=command):
                with self.assertRaises(SystemExit) as raised:
                    parser.parse_args([command, "--help"])
                self.assertEqual(raised.exception.code, 0)

    def test_invalid_agent_reference_returns_usage_error(self) -> None:
        self.assertEqual(main(["inspect", "missing-reference"]), 2)

    def test_playground_rejects_non_loopback_hosts(self) -> None:
        stderr = StringIO()
        with redirect_stderr(stderr):
            status = main(["playground", "my_app:agent", "--host", "0.0.0.0"])

        self.assertEqual(status, 2)
        self.assertIn("restricted to a loopback host", stderr.getvalue())

    def test_run_command_loads_trusted_agent_and_prints_result(self) -> None:
        agent: Agent[Any, Any] = Agent(
            name="assistant",
            model=create_mock_language_model(
                responses=[
                    GenerateResult(
                        text="hello",
                        message=create_text_message("assistant", "hello"),
                        finish_reason="stop",
                    )
                ]
            ),
        )
        output = StringIO()
        with patch("zhivex_ai.cli.importlib.import_module", return_value=SimpleNamespace(agent=agent)):
            with redirect_stdout(output):
                status = main(["run", "my_app:agent", "--prompt", "hi"])

        self.assertEqual(status, 0)
        self.assertEqual(output.getvalue(), "hello\n")

    def test_eval_writes_atomic_json_and_junit_artifacts_with_repetitions(self) -> None:
        agent: Agent[Any, Any] = Agent(
            name="assistant",
            model=create_mock_language_model(
                responses=[
                    GenerateResult(
                        text="hello",
                        message=create_text_message("assistant", "hello"),
                        finish_reason="stop",
                    )
                    for _ in range(2)
                ]
            ),
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            json_output = root / "artifacts" / "evaluation.json"
            junit_output = root / "artifacts" / "evaluation.xml"
            dataset.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "name": "greeting",
                                "prompt": "Say hello",
                                "expectations": {"output_equals": "hello"},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            stdout = StringIO()
            with patch("zhivex_ai.cli.importlib.import_module", return_value=SimpleNamespace(agent=agent)):
                with redirect_stdout(stdout):
                    status = main(
                        [
                            "eval",
                            "my_app:agent",
                            "--dataset",
                            str(dataset),
                            "--repetitions",
                            "2",
                            "--max-concurrency",
                            "2",
                            "--output-json",
                            str(json_output),
                            "--output-junit",
                            str(junit_output),
                            "--min-pass-rate",
                            "1",
                            "--max-mean-latency-ms",
                            "1000",
                        ]
                    )

            self.assertEqual(status, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["trial_total"], 2)
            self.assertEqual(json.loads(json_output.read_text("utf-8")), payload)
            junit = ET.fromstring(junit_output.read_text("utf-8"))
            self.assertEqual(junit.attrib["tests"], "2")
            self.assertFalse(list((root / "artifacts").glob("*.tmp")))

    def test_eval_gate_failure_returns_one_and_invalid_configuration_returns_two(self) -> None:
        agent: Agent[Any, Any] = Agent(
            name="assistant",
            model=create_mock_language_model(
                responses=[
                    GenerateResult(
                        text="wrong",
                        message=create_text_message("assistant", "wrong"),
                        finish_reason="stop",
                    )
                ]
            ),
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            dataset.write_text(
                json.dumps([{"name": "case", "expectations": {"output_equals": "expected"}}]),
                encoding="utf-8",
            )
            stdout = StringIO()
            with patch("zhivex_ai.cli.importlib.import_module", return_value=SimpleNamespace(agent=agent)):
                with redirect_stdout(stdout):
                    self.assertEqual(main(["eval", "my_app:agent", "--dataset", str(dataset)]), 1)
            self.assertFalse(json.loads(stdout.getvalue())["ok"])

            empty_dataset = root / "empty.json"
            empty_dataset.write_text("[]", encoding="utf-8")
            stderr = StringIO()
            with patch("zhivex_ai.cli.importlib.import_module", return_value=SimpleNamespace(agent=agent)):
                with redirect_stderr(stderr):
                    self.assertEqual(
                        main(["eval", "my_app:agent", "--dataset", str(empty_dataset)]),
                        2,
                    )
            self.assertIn("cannot be empty", stderr.getvalue())

            with patch("zhivex_ai.cli.importlib.import_module", return_value=SimpleNamespace(agent=agent)):
                with redirect_stderr(StringIO()):
                    self.assertEqual(
                        main(
                            [
                                "eval",
                                "my_app:agent",
                                "--dataset",
                                str(dataset),
                                "--repetitions",
                                "0",
                            ]
                        ),
                        2,
                    )


@unittest.skipUnless(find_spec("fastapi") and find_spec("uvicorn"), "api extra is not installed")
class ZhivexServeAuthTests(unittest.TestCase):
    def _serve(self, *flags: str, env: dict[str, str] | None = None):
        agent = Agent(name="assistant", model=create_mock_language_model())
        apps: list[Any] = []
        stderr = StringIO()
        with (
            patch.dict("os.environ", env or {}),
            patch("zhivex_ai.cli.load_agent", return_value=agent),
            patch("uvicorn.run", side_effect=lambda app, **_: apps.append(app)),
            redirect_stderr(stderr),
        ):
            if "ZHIVEX_SERVE_TOKEN" not in (env or {}):
                os.environ.pop("ZHIVEX_SERVE_TOKEN", None)
            status = main(["serve", "my_app:agent", *flags])
        return status, apps, stderr.getvalue()

    def test_loopback_hosts_need_no_confirmation(self) -> None:
        for host in ("127.0.0.1", "::1", "localhost"):
            self.assertEqual(self._serve("--host", host)[::2], (0, ""))

    def test_exposed_hosts_require_confirmation(self) -> None:
        for host in ("0.0.0.0", "::", "example.com", ""):
            status, apps, stderr = self._serve("--host", host)
            self.assertEqual((status, apps), (2, []))
            self.assertIn("--allow-unauthenticated", stderr)
        status, apps, stderr = self._serve("--host", "0.0.0.0", "--allow-unauthenticated")
        self.assertEqual((status, len(apps)), (0, 1))
        self.assertIn("without authentication", stderr)

    def test_bearer_token_protects_the_responses_server(self) -> None:
        from fastapi.testclient import TestClient

        body = {"model": "default", "input": "hi"}
        for flags, name in (((), "ZHIVEX_SERVE_TOKEN"), (("--auth-token-env", "CUSTOM_TOKEN"), "CUSTOM_TOKEN")):
            status, apps, stderr = self._serve("--host", "0.0.0.0", *flags, env={name: "s3cret"})
            self.assertEqual((status, stderr), (0, ""))
            with TestClient(apps[0]) as client:
                self.assertEqual(client.post("/v1/responses", json=body).status_code, 401)
                wrong = {"authorization": "Bearer nope"}
                self.assertEqual(client.post("/v1/responses", json=body, headers=wrong).status_code, 401)
                right = {"authorization": "Bearer s3cret"}
                self.assertEqual(client.post("/v1/responses", json=body, headers=right).status_code, 200)

    @unittest.skipUnless(find_spec("a2a"), "A2A optional extra is not installed")
    def test_bearer_token_protects_the_a2a_server(self) -> None:
        from fastapi.testclient import TestClient

        status, apps, _ = self._serve("--protocol", "a2a", env={"ZHIVEX_SERVE_TOKEN": "s3cret"})
        self.assertEqual(status, 0)
        with TestClient(apps[0]) as client:
            self.assertEqual(client.get("/a2a/tasks/missing").status_code, 401)
            self.assertNotEqual(client.get("/a2a/tasks/missing", headers={"authorization": "Bearer s3cret"}).status_code, 401)

    def test_explicit_missing_token_variable_fails(self) -> None:
        status, apps, stderr = self._serve("--auth-token-env", "ZHIVEX_TEST_MISSING_TOKEN")
        self.assertEqual((status, apps), (2, []))
        self.assertIn("ZHIVEX_TEST_MISSING_TOKEN", stderr)
