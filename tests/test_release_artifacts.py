from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from unittest import TestCase
from unittest.mock import patch
import zipfile

from scripts import audit_dependencies, collect_release_evidence, verify_release_artifacts


ROOT = Path(__file__).resolve().parents[1]


def _current_version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


class ReleaseArtifactToolingTests(TestCase):
    def test_current_release_policy_matches_package_and_workflows(self) -> None:
        version = _current_version()
        policy_path = f"docs/releases/{version}-smoke-policy.json"
        policy = json.loads((ROOT / policy_path).read_text())
        self.assertEqual(policy["package_version"], version)
        self.assertIs(policy["require_artifact_sha256"], True)
        self.assertIs(policy["require_installed_package"], True)
        for name in ("publish-pypi.yml", "publish-testpypi.yml"):
            workflow = (ROOT / ".github/workflows" / name).read_text()
            references = re.findall(r"^\s*ZHIVEX_RELEASE_SMOKE_POLICY:\s*(\S+)\s*$", workflow, re.MULTILINE)
            self.assertEqual(references, [policy_path])
        self.assertTrue((ROOT / f"docs/releases/{version}.md").is_file())
        lock = tomllib.loads((ROOT / "uv.lock").read_text())
        project = next(package for package in lock["package"] if package["name"] == "zhivex-ai-sdk")
        self.assertEqual(project["version"], version)
        readme = (ROOT / "README.md").read_text()
        self.assertIn(f"Version {version}", readme)
        self.assertIn(f"docs/releases/{version}.md", readme)
        previous = json.loads((ROOT / "docs/releases/0.28.0-smoke-policy.json").read_text())
        previous["package_version"] = version
        previous["required_providers"]["openai"]["model"] = "gpt-6-luna"
        previous["required_providers"]["meta"]["model"] = "muse-spark-1.2"
        self.assertEqual(policy, previous)
        from zhivex_ai import default_model_catalog

        canaries = json.loads((ROOT / "docs/provider-release-canary-policy.json").read_text())
        for provider, probe in policy["required_providers"].items():
            entry = default_model_catalog.find(provider, probe["model"])
            self.assertEqual(entry.availability, "stable")
            target = next(t for t in canaries["targets"] if t["id"] == f"{provider}-standard")
            self.assertEqual(target["expected_model"], entry.model_id)
            self.assertCountEqual(target["required_operations"], probe["operations"])

    def test_028_policy_preserves_exact_artifact_protected_provider_gates(self) -> None:
        previous = json.loads((ROOT / "docs/releases/0.27.0-smoke-policy.json").read_text())
        current = json.loads((ROOT / "docs/releases/0.28.0-smoke-policy.json").read_text())
        self.assertEqual(current.pop("package_version"), "0.28.0")
        self.assertEqual(previous.pop("package_version"), "0.27.0")
        self.assertEqual(current, previous)

    def test_ci_and_publish_workflows_provision_the_pinned_uv_release_dependency(self) -> None:
        setup_uv = (
            "uses: astral-sh/setup-uv@20cfd1bf945f4377ade1205e4dbc17946fc9a30d "
            "# v10.0.1"
        )
        for workflow_name in ["ci.yml", "dependency-audit.yml", "publish-pypi.yml", "publish-testpypi.yml"]:
            workflow = (ROOT / ".github/workflows" / workflow_name).read_text("utf-8")
            self.assertIn(setup_uv, workflow)
            self.assertIn('version: "0.12.4"', workflow)

        ci_workflow = (ROOT / ".github/workflows/ci.yml").read_text("utf-8")
        self.assertIn("make PYTHON=python security-check", ci_workflow)

    def test_scheduled_dependency_audit_reuses_the_security_gate(self) -> None:
        workflow = (ROOT / ".github/workflows/dependency-audit.yml").read_text("utf-8")
        self.assertRegex(workflow, r'(?m)^  schedule:\n(?:\s*#.*\n)*\s+- cron: "[^"]+"$')
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("permissions:\n  contents: read\n", workflow)
        self.assertIn("persist-credentials: false", workflow)
        self.assertIn("uv sync --locked --all-extras", workflow)
        self.assertIn("uv run --no-sync make PYTHON=python security-check", workflow)
        self.assertNotIn("secrets.", workflow)
        self.assertNotIn("continue-on-error", workflow)
        action_refs = re.findall(r"uses:\s+[^@\s]+@([^\s#]+)", workflow)
        self.assertTrue(action_refs)
        for action_ref in action_refs:
            self.assertRegex(action_ref, r"^[0-9a-f]{40}$")

    def test_locked_docutils_includes_security_fixes(self) -> None:
        from packaging.version import Version

        lock = tomllib.loads((ROOT / "uv.lock").read_text("utf-8"))
        for package in lock["package"]:
            if package["name"] == "docutils":
                # CVE-2026-144963 and CVE-2026-144966 are fixed in 0.23.1.
                self.assertGreaterEqual(Version(package["version"]), Version("0.23.1"))

    def test_license_metadata_uses_spdx_expression(self) -> None:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
        self.assertEqual(project["license"], "MIT")
        self.assertEqual(project["license-files"], ["LICENSE"])
        self.assertTrue((ROOT / "LICENSE").is_file())
        self.assertFalse([c for c in project["classifiers"] if c.startswith("License ::")])

    def test_manual_validation_requires_opt_in_before_publishing(self) -> None:
        manual = (ROOT / ".github/workflows/publish-testpypi.yml").read_text("utf-8")
        controls, jobs = manual.split("jobs:", 1)
        self.assertIn("workflow_dispatch:\n    inputs:\n      publish_to_testpypi:", controls)
        self.assertIn("type: boolean", controls)
        self.assertIn("default: false", controls)
        verification, publication = jobs.split("\n  publish:\n", 1)
        self.assertTrue(publication.startswith("    if: ${{ inputs.publish_to_testpypi == true }}\n"))
        self.assertNotIn("id-token: write", verification)
        self.assertNotIn("gh-action-pypi-publish", verification)
        self.assertIn("environment: release-smoke", verification)
        self.assertIn("name: release-smoke-evidence", verification)
        for filename in ("publish-testpypi.yml", "publish-pypi.yml"):
            workflow = (ROOT / ".github/workflows" / filename).read_text("utf-8")
            before, step = workflow.split("- name: Run protected agent-first provider smoke", 1)
            smoke, after = step.split("- name: Validate exact-artifact", 1)
            self.assertIn('ZHIVEX_SMOKE_SANITIZED_DIAGNOSTICS: "1"', before)
            for key in ("ZHIVEX_RELEASE_OPENAI_API_KEY", "ZHIVEX_RELEASE_META_API_KEY"):
                self.assertNotIn(key, before + after)
                self.assertEqual(smoke.count("secrets." + key), 1)

    def test_publish_gates_use_locked_all_extras_environment(self) -> None:
        for name in ("publish-pypi.yml", "publish-testpypi.yml"):
            workflow = (ROOT / ".github/workflows" / name).read_text("utf-8")
            build_job = workflow.split("  live-agent-smoke:", 1)[0]
            self.assertIn("uv sync --locked --all-extras --python 3.12", build_job)
            self.assertIn(
                "uv run --no-sync make PYTHON=python "
                "RELEASE_ARTIFACT_FLAGS=--require-postgres-workflow-smoke release-check",
                build_job,
            )
            self.assertNotIn("pip install --upgrade", build_job)

    def test_publish_workflows_use_metadata_25_compatible_publisher(self) -> None:
        publisher = (
            "uses: pypa/gh-action-pypi-publish@dc37677b2e1c63e2034f94d8a5b11f265b73ba33 "
            "# v1.14.2"
        )
        for workflow_name in ["publish-pypi.yml", "publish-testpypi.yml"]:
            workflow = (ROOT / ".github/workflows" / workflow_name).read_text("utf-8")
            self.assertIn(publisher, workflow)

    @staticmethod
    def _write_wheel(path: Path, *, metadata_version: str, project_name: str = "zhivex-ai-sdk") -> None:
        metadata = f"Metadata-Version: 2.4\nName: {project_name}\nVersion: {metadata_version}\n"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                f"zhivex_ai_sdk-{metadata_version}.dist-info/METADATA",
                metadata,
            )

    @staticmethod
    def _write_sdist(path: Path, *, metadata_version: str, project_name: str = "zhivex-ai-sdk") -> None:
        payload = (
            "[build-system]\n"
            'requires = ["hatchling"]\n'
            'build-backend = "hatchling.build"\n\n'
            "[project]\n"
            f'name = "{project_name}"\n'
            f'version = "{metadata_version}"\n'
        ).encode("utf-8")
        member = tarfile.TarInfo(f"zhivex_ai_sdk-{metadata_version}/pyproject.toml")
        member.size = len(payload)
        with tarfile.open(path, "w:gz") as archive:
            archive.addfile(member, io.BytesIO(payload))

    def test_release_artifact_verifier_is_parseable_and_mentions_required_extras(self) -> None:
        script = ROOT / "scripts/verify_release_artifacts.py"
        source = script.read_text("utf-8")
        ast.parse(source)
        for extra in ["postgres", "mcp", "api", "a2a", "ag-ui", "otel", "docx"]:
            self.assertIn(f'"{extra}"', source)
        self.assertIn("validate_release", source)
        self.assertIn("tool_executions", source)
        self.assertIn("AgentEvaluationTrialResult", source)
        self.assertIn("WorkflowLeaseManager", source)
        self.assertIn("ResponsesEventStore", source)
        self.assertIn("create_postgres_workflow_checkpoint_store", source)
        self.assertIn("create_postgres_workflow_lease_manager", source)

    def test_installed_postgres_workflow_smoke_uses_real_durable_backends_and_cleanup(self) -> None:
        smoke = verify_release_artifacts._postgres_workflow_smoke_code()

        self.assertIn("asyncpg.create_pool", smoke)
        self.assertIn("create_postgres_workflow_checkpoint_store", smoke)
        self.assertIn("create_postgres_workflow_lease_manager", smoke)
        self.assertIn('result.status == "completed"', smoke)
        self.assertIn('metadata["execution_lease"]["fencing_token"] == 1', smoke)
        self.assertIn("migrate_workflow_run_checkpoint", smoke)
        self.assertIn("workflow-checkpoint-schema-migrated", smoke)
        self.assertIn("DROP TABLE IF EXISTS", smoke)
        self.assertIn('print("postgres-workflow-ok")', smoke)
        ast.parse(smoke)

    def test_required_postgres_workflow_smoke_fails_without_a_dsn(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "ZHIVEX_TEST_POSTGRES_DSN"):
                verify_release_artifacts._run_postgres_workflow_smoke(
                    Path("python"),
                    required=True,
                )

    def test_installed_artifact_smoke_uses_the_focused_namespaces(self) -> None:
        smoke = verify_release_artifacts._smoke_code("0.22.0")

        for namespace in [
            "zhivex_ai.evals",
            "zhivex_ai.decisions",
            "zhivex_ai.beta.models",
            "zhivex_ai.experimental",
            "zhivex_ai.integrations.protocols",
            "zhivex_ai.integrations.responses",
            "zhivex_ai.model_profiles",
            "zhivex_ai.workflows",
        ]:
            self.assertIn(f"from {namespace} import", smoke)
        self.assertIn('assert "create_meta" in STABLE_EXPORTS', smoke)
        self.assertIn('assert "meta_hosted_tool" in BETA_EXPORTS', smoke)
        self.assertIn('assert "WorkflowGraph" in STABLE_EXPORTS', smoke)
        self.assertIn('assert "migrate_workflow_checkpoint" in STABLE_EXPORTS', smoke)
        self.assertIn('assert "create_temporal_workflow_adapter" in BETA_EXPORTS', smoke)
        self.assertIn("workflow-checkpoint-v1-to-v2", smoke)
        self.assertIn("unknown-artifact-price", smoke)
        self.assertIn('"reason": "cost_unknown"', smoke)
        self.assertIn("must-not-reach-provider", smoke)

    def test_release_artifact_selection_requires_exact_version_and_clean_dist(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            dist = Path(temporary_dir)
            expected = dist / "zhivex_ai_sdk-0.12.1-py3-none-any.whl"
            stale = dist / "zhivex_ai_sdk-0.11.0-py3-none-any.whl"
            self._write_wheel(expected, metadata_version="0.12.1")
            self._write_wheel(stale, metadata_version="0.11.0")

            with self.assertRaisesRegex(RuntimeError, "Remove stale or mismatched artifacts"):
                verify_release_artifacts._select_release_artifact(dist, version="0.12.1", kind="wheel")

            stale.unlink()
            selected = verify_release_artifacts._select_release_artifact(dist, version="0.12.1", kind="wheel")

        self.assertEqual(selected.name, expected.name)

    def test_release_artifact_selection_rejects_only_wrong_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            dist = Path(temporary_dir)
            self._write_sdist(dist / "zhivex_ai_sdk-0.11.0.tar.gz", metadata_version="0.11.0")

            with self.assertRaisesRegex(RuntimeError, "Expected exactly one sdist artifact for version 0.12.1"):
                verify_release_artifacts._select_release_artifact(dist, version="0.12.1", kind="sdist")

    def test_wheel_metadata_must_match_release_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            wheel = Path(temporary_dir) / "zhivex_ai_sdk-0.12.1-py3-none-any.whl"
            self._write_wheel(wheel, metadata_version="0.11.0")

            with self.assertRaisesRegex(RuntimeError, "metadata version mismatch"):
                verify_release_artifacts._verify_wheel_metadata(wheel, expected_version="0.12.1")

    def test_sdist_pyproject_must_match_release_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            sdist = Path(temporary_dir) / "zhivex_ai_sdk-0.12.1.tar.gz"
            self._write_sdist(sdist, metadata_version="0.11.0")

            with self.assertRaisesRegex(RuntimeError, "metadata version mismatch"):
                verify_release_artifacts._verify_sdist_metadata(sdist, expected_version="0.12.1")

    def test_release_evidence_collector_and_plan_are_present(self) -> None:
        script = ROOT / "scripts/collect_release_evidence.py"
        source = script.read_text("utf-8")
        ast.parse(source)
        for gate in ["compile", "public contract", "artifact install smoke"]:
            self.assertIn(gate, source)

        version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
        release_plan = (ROOT / f"docs/releases/{version}.md").read_text("utf-8")
        self.assertIn(version, release_plan)
        self.assertIn("make release-evidence", release_plan)
        self.assertIn("Postgres run store", release_plan)

    def test_release_evidence_records_candidate_metadata_and_artifact_hashes(self) -> None:
        script = ROOT / "scripts/collect_release_evidence.py"
        with tempfile.TemporaryDirectory() as temporary_dir:
            output = Path(temporary_dir) / "evidence.md"
            process = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--dry-run",
                    "--only",
                    "compile",
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            self.assertEqual(process.returncode, 0, process.stdout)
            evidence = output.read_text("utf-8")

        self.assertRegex(evidence, r"Git commit: `[0-9a-f]{40}`")
        self.assertRegex(evidence, r"Working tree: `(clean|dirty)`")
        self.assertRegex(evidence, r"Python: `\d+\.\d+\.\d+")
        self.assertIn("## Artifact SHA256", evidence)
        self.assertIn("pip-audit==", evidence)
        self.assertIn(collect_release_evidence.PATH_SANITIZATION_NOTE, evidence)

    def test_release_evidence_sanitizes_local_paths_portably(self) -> None:
        raw = "\n".join(
            [
                "repo=/Users/alice/work/zhivex/src/example.py",
                "repo-uri=file:///Users/alice/work/zhivex/dist/package.whl",
                "home=/Users/alice/Library/Caches/pip",
                "tmp=/private/tmp/zhivex-release-a1b2c3/venv/bin/python",
                "python=/Library/Frameworks/Python.framework/Versions/3.14/lib/python3.14/asyncio.py",
                r"windows=C:\Users\alice\work\zhivex\src\example.py",
            ]
        )

        sanitized = collect_release_evidence._sanitize_evidence_output(
            raw,
            repo_root="/Users/alice/work/zhivex",
            home_dir="/Users/alice",
            temp_dirs=("/private/tmp",),
            python_prefixes=("/Library/Frameworks/Python.framework/Versions/3.14",),
        )
        sanitized = collect_release_evidence._sanitize_evidence_output(
            sanitized,
            repo_root=r"C:\Users\alice\work\zhivex",
            home_dir=r"C:\Users\alice",
            temp_dirs=(r"C:\Users\alice\AppData\Local\Temp",),
            python_prefixes=(r"C:\Python314",),
        )

        self.assertIn("repo=<repo>/src/example.py", sanitized)
        self.assertIn("repo-uri=<repo>/dist/package.whl", sanitized)
        self.assertIn("home=<home>/Library/Caches/pip", sanitized)
        self.assertIn("tmp=<tmp>/<run>/venv/bin/python", sanitized)
        self.assertIn("python=<python>/lib/python3.14/asyncio.py", sanitized)
        self.assertIn("windows=<repo>/src/example.py", sanitized)
        self.assertNotIn("alice", sanitized)
        self.assertNotIn("file:///", sanitized)

    def test_checked_in_release_evidence_contains_no_personal_local_paths(self) -> None:
        evidence = (ROOT / "docs/releases/0.16.0-evidence.md").read_text("utf-8")

        self.assertIn(collect_release_evidence.PATH_SANITIZATION_NOTE, evidence)
        self.assertNotIn(str(Path.home()), evidence)
        self.assertNotIn("/Users/", evidence)
        self.assertNotIn("/private/tmp/", evidence)
        self.assertNotIn("/var/folders/", evidence)
        self.assertNotIn("/Library/Frameworks/", evidence)
        self.assertNotRegex(evidence, r"[A-Za-z]:\\Users\\")

    def test_reconstructed_017_evidence_does_not_claim_retroactive_qwen_certification(self) -> None:
        evidence = (ROOT / "docs/releases/0.17.0-evidence.md").read_text("utf-8")

        self.assertIn("d7d0dc592c3f3dbc78bc8c4e0edf58e880f8c711", evidence)
        self.assertIn("run 31121324133", evidence)
        self.assertIn("run 31121403493", evidence)
        self.assertIn("OpenAI | yes | yes", evidence)
        self.assertIn("Qwen | no | no", evidence)
        self.assertIn("no live Qwen 3.8 Max certification", evidence)
        self.assertIn("cannot turn that later observation into evidence that existed before publication", evidence)

    def test_release_evidence_can_sanitize_an_existing_file_without_rerunning_gates(self) -> None:
        script = ROOT / "scripts/collect_release_evidence.py"
        with tempfile.TemporaryDirectory() as temporary_dir:
            output = Path(temporary_dir) / "evidence.md"
            output.write_text(
                "\n".join(
                    [
                        "# Evidence",
                        "",
                        "- Mode: `executed`",
                        "",
                        "| compile | passed | `make compile` |",
                        f"traceback: {ROOT}/src/zhivex_ai/agent.py",
                        "sha256: abc123",
                        "",
                    ]
                ),
                "utf-8",
            )
            process = subprocess.run(
                [sys.executable, str(script), "--sanitize-existing", "--output", str(output)],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            evidence = output.read_text("utf-8")

        self.assertEqual(process.returncode, 0, process.stdout)
        self.assertIn(collect_release_evidence.PATH_SANITIZATION_NOTE, evidence)
        self.assertIn("| compile | passed | `make compile` |", evidence)
        self.assertIn("traceback: <repo>/src/zhivex_ai/agent.py", evidence)
        self.assertIn("sha256: abc123", evidence)
        self.assertNotIn(str(ROOT), evidence)

    def test_release_tag_verifier_rejects_version_mismatches(self) -> None:
        script = ROOT / "scripts/verify_release_tag.py"
        version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
        accepted = subprocess.run(
            [sys.executable, str(script), "--tag", f"v{version}"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        rejected = subprocess.run(
            [sys.executable, str(script), "--tag", "v0.0.0"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        self.assertEqual(accepted.returncode, 0, accepted.stdout)
        self.assertEqual(rejected.returncode, 1, rejected.stdout)

    def test_security_dependency_floors_exclude_known_vulnerable_ranges(self) -> None:
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
        extras = pyproject["project"]["optional-dependencies"]
        self.assertIn("python-dotenv>=1.2.2", extras["dev"])
        self.assertIn("pytest>=9.0.3", extras["dev"])
        self.assertIn("pip-audit>=2.10.1", extras["dev"])
        self.assertIn("setuptools>=84.1.0", extras["dev"])
        self.assertIn("opentelemetry-api>=1.45.2", extras["otel"])
        self.assertIn("mcp>=1.30.0,!=2.0.*,!=2.1.*", extras["mcp"])
        self.assertIn("a2a-sdk[fastapi]>=1.1.2,<2", extras["a2a"])
        self.assertIn("ag-ui-protocol>=0.1.19,<0.2", extras["ag-ui"])
        for extra in ["dev", "mcp", "a2a"]:
            self.assertIn("cryptography>=50.0.0", extras[extra])

    def test_dependency_audit_resolves_and_audits_all_extras_without_reresolution(self) -> None:
        requirements = Path("/tmp/all-extras-requirements.txt")
        compile_command = audit_dependencies._compile_command(
            uv="uv",
            requirements=requirements,
            cache_dir=Path("/tmp/uv-cache"),
        )
        audit_command = audit_dependencies._audit_command(
            requirements=requirements,
            cache_dir=Path("/tmp/pip-audit-cache"),
        )

        self.assertIn("--all-extras", compile_command)
        self.assertIn("--universal", compile_command)
        self.assertIn("--generate-hashes", compile_command)
        self.assertIn("--quiet", compile_command)
        self.assertIn("--no-emit-package", compile_command)
        self.assertIn("zhivex-ai-sdk", compile_command)
        self.assertIn("--no-deps", audit_command)
        self.assertIn("--require-hashes", audit_command)
        self.assertIn("--disable-pip", audit_command)
        self.assertIn("--cache-dir", audit_command)

    def test_makefile_release_check_runs_install_verification(self) -> None:
        makefile = (ROOT / "Makefile").read_text("utf-8")
        self.assertIn("release-install-check:", makefile)
        self.assertIn("release-evidence:", makefile)
        self.assertIn("scripts/verify_release_artifacts.py", makefile)
        self.assertIn("RELEASE_ARTIFACT_FLAGS", makefile)
        self.assertIn("scripts/collect_release_evidence.py", makefile)
        self.assertIn("tests/test_agent_safety_runtime.py", makefile)
        self.assertIn("tests/test_tool_timeout_safety.py", makefile)
        dry_run = subprocess.run(
            ["make", "--dry-run", "-j2", "release-check"], cwd=ROOT,
            capture_output=True, text=True, check=True,
        ).stdout
        build_position = dry_run.index("-m build --no-isolation")
        self.assertLess(build_position, dry_run.index("scripts/verify_release_artifacts.py"))
        self.assertLess(build_position, dry_run.index("-m twine check"))
        self.assertIn("rm -rf dist build", makefile)
        self.assertIn("security-check:", makefile)
        self.assertIn("scripts/audit_dependencies.py", makefile)
        self.assertNotIn("pip_audit . --strict", makefile)
        self.assertIn("pip_audit --local --skip-editable", makefile)

    def test_sdist_includes_root_docs_linked_from_packaged_docs(self) -> None:
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
        wheel_force_include = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
        sdist = pyproject["tool"]["hatch"]["build"]["targets"]["sdist"]
        include = set(sdist["include"])
        force_include = sdist["force-include"]

        self.assertEqual(wheel_force_include["src/zhivex_ai/py.typed"], "zhivex_ai/py.typed")
        self.assertEqual(wheel_force_include["src/zhivex_ai/__init__.pyi"], "zhivex_ai/__init__.pyi")

        for path in [
            "/CHANGELOG.md",
            "/CONTRIBUTING.md",
            "/PRODUCTION_APIS.md",
            "/README.md",
            "/SECURITY.md",
            "/STABILITY.md",
            "/SUPPORT.md",
            "/VERSIONING.md",
            "/docs",
        ]:
            self.assertIn(path, include)
        self.assertEqual(force_include[".env.example"], ".env.example")

    def test_ci_matrix_and_publish_workflows_include_release_verification(self) -> None:
        ci = (ROOT / ".github/workflows/ci.yml").read_text("utf-8")
        publish = (ROOT / ".github/workflows/publish-pypi.yml").read_text("utf-8")
        test_publish = (ROOT / ".github/workflows/publish-testpypi.yml").read_text("utf-8")

        for version in ['"3.11"', '"3.12"', '"3.13"', '"3.14"']:
            self.assertIn(version, ci)
        self.assertIn("scripts/verify_release_artifacts.py", ci)
        self.assertIn("--require-postgres-workflow-smoke", ci)
        for workflow in [ci, publish, test_publish]:
            action_refs = re.findall(r"uses:\s+[^@\s]+@([^\s#]+)", workflow)
            self.assertTrue(action_refs)
            for action_ref in action_refs:
                self.assertRegex(action_ref, r"^[0-9a-f]{40}$")

        for workflow in [ci, publish, test_publish]:
            self.assertIn("persist-credentials: false", workflow)
        self.assertIn("make PYTHON=python security-check", ci)
        self.assertGreaterEqual(ci.count("uv sync --locked"), 3)
        self.assertIn("minimum-core, minimum-extras, latest", ci)
        self.assertIn("setuptools>=84.1.0", tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["dev"])
        for workflow, environment in [(publish, "pypi"), (test_publish, "testpypi")]:
            self.assertIn("actions/upload-artifact@", workflow)
            self.assertIn("actions/download-artifact@", workflow)
            self.assertIn("needs: build", workflow)
            self.assertIn(f"name: {environment}", workflow)
            self.assertEqual(workflow.count("id-token: write"), 1)
            self.assertIn("environment: release-smoke", workflow)
            self.assertIn("ZHIVEX_SMOKE_USE_INSTALLED: \"1\"", workflow)
            self.assertIn("ZHIVEX_SMOKE_PROVIDERS: openai,meta", workflow)
            self.assertIn("ZHIVEX_SMOKE_OPENAI_MODEL: gpt-6-luna", workflow)
            self.assertIn(
                "ZHIVEX_SMOKE_META_MODEL: muse-spark-1.2",
                workflow,
            )
            self.assertIn("--require-target meta-standard", workflow)
            self.assertNotIn("meta-contributor", workflow)
            self.assertNotIn("muse-spark-1.2-contributor", workflow)
            self.assertIn("ZHIVEX_SMOKE_META_CERTIFICATION: \"1\"", workflow)
            self.assertIn(f"docs/releases/{_current_version()}-smoke-policy.json", workflow)
            self.assertIn("ZHIVEX_SMOKE_ARTIFACT_PATH: dist", workflow)
            self.assertIn("release-smoke-evidence.json", workflow)
            self.assertIn("name: release-smoke-evidence", workflow)
            self.assertIn(
                "- name: Upload exact-artifact smoke evidence\n        if: ${{ always() }}",
                workflow,
            )
            self.assertIn("python scripts/run_live_smoke.py", workflow)
            self.assertIn("needs: [build, live-agent-smoke]", workflow)

        self.assertIn("scripts/verify_release_tag.py", publish)
        for workflow in [publish, test_publish]:
            self.assertIn("fetch-depth: 0", workflow)
            self.assertIn('git merge-base --is-ancestor "$GITHUB_SHA" refs/remotes/origin/main', workflow)
            self.assertIn(
                "make PYTHON=python RELEASE_ARTIFACT_FLAGS=--require-postgres-workflow-smoke release-check",
                workflow,
            )
            self.assertIn("uv sync --locked --all-extras --python 3.12", workflow)

    def test_hu7_and_hu8_provider_certification_workflow_is_exact_artifact_and_protected(
        self,
    ) -> None:
        workflow = (ROOT / ".github/workflows/provider-certification.yml").read_text("utf-8")
        expected_sha256 = "ccf02e9727edbfbd9bb4019efcfe646b21c31e97d384037ed24b723e1662a464"
        expected_revision = "b129bb5a4741dc0bc235b3b7749d647195758f7b"
        providers = ("openai", "anthropic", "azure-openai", "gemini", "vertex")

        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("environment: provider-certification", workflow)
        self.assertIn("ZHIVEX_SMOKE_PORTABLE_CERTIFICATION: \"1\"", workflow)
        self.assertIn("ZHIVEX_SMOKE_META_CERTIFICATION: \"1\"", workflow)
        self.assertIn("ZHIVEX_SMOKE_SANITIZED_DIAGNOSTICS: \"1\"", workflow)
        self.assertNotIn("0.23.0", workflow)
        self.assertIn("if: github.ref == 'refs/heads/main'", workflow)
        self.assertIn("needs: build", workflow)
        self.assertIn("python scripts/prepare_provider_certification.py", workflow)
        self.assertIn('--policy "$ZHIVEX_CERTIFICATION_POLICY"', workflow)
        self.assertNotIn("secrets.", workflow.split("  certify:")[0])
        self.assertIn("retention-days: 30", workflow)
        self.assertNotIn("id-token: write", workflow)
        action_refs = re.findall(r"uses:\s+[^@\s]+@([^\s#]+)", workflow)
        self.assertTrue(action_refs)
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{40}", ref) for ref in action_refs))
        for provider in providers:
            policy = json.loads(
                (ROOT / f"docs/releases/0.23.0-hu7-{provider}-smoke-policy.json").read_text(
                    "utf-8"
                )
            )
            self.assertEqual(policy["artifact_sha256"], expected_sha256)
            self.assertEqual(policy["source_revision"], expected_revision)
            self.assertTrue(policy["require_installed_package"])
            self.assertEqual(
                set(policy["required_providers"][provider]["operations"]),
                {"generation", "streaming", "structured-output", "agent-tool"},
            )

        hu8_targets = {
            "qwen": (
                "qwen3.8-max-0902",
                {"generation", "streaming", "structured-output", "agent-tool"},
                {"portable-retrieval"},
            ),
            "kimi": (
                "kimi-k3",
                {"generation", "streaming", "structured-output", "agent-tool"},
                {"portable-retrieval"},
            ),
            "deepseek": (
                "deepseek-v4-flash",
                {"generation", "streaming", "structured-output", "agent-tool"},
                {"portable-retrieval"},
            ),
            "meta": (
                "muse-spark-1.2",
                {
                    "generation",
                    "streaming",
                    "structured-output",
                    "portable-retrieval",
                    "agent-tool",
                },
                set(),
            ),
            "vllm": (
                "Qwen/Qwen2.5-1.5B-Instruct",
                {
                    "generation",
                    "streaming",
                    "structured-output",
                    "portable-retrieval",
                    "agent-tool",
                },
                set(),
            ),
        }
        for provider, (model, operations, unsupported) in hu8_targets.items():
            policy = json.loads(
                (ROOT / f"docs/releases/0.23.0-hu8-{provider}-smoke-policy.json").read_text(
                    "utf-8"
                )
            )
            requirement = policy["required_providers"][provider]
            self.assertEqual(policy["artifact_sha256"], expected_sha256)
            self.assertEqual(policy["source_revision"], expected_revision)
            self.assertEqual(requirement["model"], model)
            self.assertEqual(set(requirement["operations"]), operations)
            self.assertEqual(set(requirement.get("unsupported_operations", [])), unsupported)

        for name in (
            "ZHIVEX_CERT_QWEN_API_KEY",
            "ZHIVEX_CERT_MOONSHOT_API_KEY",
            "ZHIVEX_CERT_DEEPSEEK_API_KEY",
            "ZHIVEX_CERT_MODEL_API_KEY",
            "ZHIVEX_CERT_VLLM_BASE_URL",
            "ZHIVEX_CERT_VLLM_MODEL",
        ):
            self.assertIn(name, workflow)

        policy = json.loads(
            (ROOT / f"docs/releases/{_current_version()}-smoke-policy.json").read_text("utf-8")
        )
        self.assertEqual(
            policy["required_providers"]["openai"]["model"],
            "gpt-6-luna",
        )
        self.assertEqual(
            policy["required_providers"]["meta"]["model"],
            "muse-spark-1.2",
        )
