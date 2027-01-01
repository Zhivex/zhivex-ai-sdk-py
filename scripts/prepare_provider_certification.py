"""Bind the reviewed provider certification policy to one wheel and target."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.provider_certification import ExpectedArtifact, load_policy  # noqa: E402

CURRENT_POLICY_PATH = ROOT / "docs/provider-certification-current-policy.json"


def prepare(
    provider: str, *, wheel: Path, revision: str, output_dir: Path, policy_path: Path = CURRENT_POLICY_PATH,
) -> dict[str, str]:
    policy = load_policy(policy_path)
    target = next((item for item in policy.targets if item.tier1 and item.provider == provider), None)
    if target is None:
        raise ValueError(f'No Tier-1 certification target for provider "{provider}".')
    version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    if wheel.name != f"zhivex_ai_sdk-{version}-py3-none-any.whl":
        raise ValueError(f"Expected the zhivex-ai-sdk {version} wheel.")
    artifact = ExpectedArtifact(
        package_version=version,
        source_revision=revision,
        sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
    )
    requirement: dict[str, object] = {"operations": list(target.required_operations)}
    if target.unsupported_operations:
        requirement["unsupported_operations"] = list(target.unsupported_operations)
    if target.expected_model is not None:
        requirement["model"] = target.expected_model
    smoke_policy = {
        "schema_version": 1,
        "package_version": version,
        "artifact_sha256": artifact.sha256,
        "source_revision": revision,
        "require_artifact_sha256": True,
        "require_installed_package": True,
        "required_providers": {provider: requirement},
    }
    certification_policy = policy.model_copy(update={"expected_artifact": artifact})
    output_dir.mkdir(parents=True, exist_ok=True)
    smoke_path = output_dir / "smoke-policy.json"
    certification_path = output_dir / "certification-policy.json"
    smoke_path.write_text(json.dumps(smoke_policy, indent=2, sort_keys=True) + "\n", "utf-8")
    certification_path.write_text(certification_policy.model_dump_json(indent=2, exclude_none=True) + "\n", "utf-8")
    environment = {
        "ZHIVEX_SMOKE_PROVIDERS": provider,
        "ZHIVEX_SMOKE_ARTIFACT_PATH": str(wheel),
        "ZHIVEX_RELEASE_SMOKE_POLICY": str(smoke_path),
        "ZHIVEX_SMOKE_EVIDENCE_PATH": str(output_dir / f"{version}-{provider}-certification.json"),
        "ZHIVEX_CERTIFICATION_POLICY": str(certification_path),
        "ZHIVEX_CERTIFICATION_TARGET": target.id,
    }
    if target.expected_model is not None:
        environment[f"ZHIVEX_SMOKE_{provider.upper().replace('-', '_')}_MODEL"] = target.expected_model
    return environment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--revision", default=os.getenv("GITHUB_SHA"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.revision:
        parser.error("--revision is required outside GitHub Actions")
    environment = prepare(args.provider, wheel=args.wheel, revision=args.revision, output_dir=args.output_dir)
    for name, value in environment.items():
        print(f"{name}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
