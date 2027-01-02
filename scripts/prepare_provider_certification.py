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
    target_id: str | None = None,
) -> dict[str, str]:
    policy = load_policy(policy_path)
    if target_id:
        target = next((item for item in policy.targets if item.id == target_id and item.provider == provider), None)
        if target is None:
            raise ValueError(f'No certification target "{target_id}" for provider "{provider}".')
    else:
        target = next((item for item in policy.targets if item.tier1 and item.provider == provider), None)
        if target is None:
            raise ValueError(f'No Tier-1 certification target for provider "{provider}".')
    model_target = not target.tier1 and "-model-" in target.id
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
    if model_target:
        requirement["target_id"] = target.id
        requirement["surface"] = target.surface
    smoke_policy = {
        "schema_version": 1,
        "package_version": version,
        "artifact_sha256": artifact.sha256,
        "source_revision": revision,
        "require_artifact_sha256": True,
        "require_installed_package": True,
        "required_providers": {provider: requirement},
    }
    update: dict[str, object] = {"expected_artifact": artifact}
    if not model_target:
        # Canonical runs stay publishable without listing every per-model target.
        update["targets"] = [item for item in policy.targets if item.tier1 or "-model-" not in item.id]
    certification_policy = policy.model_copy(update=update)
    output_dir.mkdir(parents=True, exist_ok=True)
    smoke_path = output_dir / "smoke-policy.json"
    certification_path = output_dir / "certification-policy.json"
    smoke_path.write_text(json.dumps(smoke_policy, indent=2, sort_keys=True) + "\n", "utf-8")
    certification_path.write_text(certification_policy.model_dump_json(indent=2, exclude_none=True) + "\n", "utf-8")
    environment = {
        "ZHIVEX_SMOKE_PROVIDERS": provider,
        "ZHIVEX_SMOKE_ARTIFACT_PATH": str(wheel),
        "ZHIVEX_RELEASE_SMOKE_POLICY": str(smoke_path),
        "ZHIVEX_SMOKE_EVIDENCE_PATH": str(output_dir / f"{version}-{target.id if model_target else provider}-certification.json"),
        "ZHIVEX_CERTIFICATION_POLICY": str(certification_path),
        "ZHIVEX_CERTIFICATION_TARGET": target.id,
    }
    if target.expected_model is not None:
        environment[f"ZHIVEX_SMOKE_{provider.upper().replace('-', '_')}_MODEL"] = target.expected_model
    return environment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--target", default=None, help="Target ID. Defaults to the provider's Tier-1 target.")
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--revision", default=os.getenv("GITHUB_SHA"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.revision:
        parser.error("--revision is required outside GitHub Actions")
    environment = prepare(args.provider, wheel=args.wheel, revision=args.revision, output_dir=args.output_dir, target_id=args.target)
    for name, value in environment.items():
        print(f"{name}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
