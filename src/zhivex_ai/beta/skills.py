"""Beta namespace for packaged skill loading, installation and execution.

All objects are compatibility re-exports of the same objects available from
:mod:`zhivex_ai`.
"""

from __future__ import annotations

from ..skillpacks import (
    install_skill,
    list_installed_skills,
    publish_skill,
    run_skill,
    validate_skill,
)
from ..skills import (
    InstalledSkill,
    SkillEntrypoint,
    SkillPackageManifest,
    SkillPermissions,
    SkillRegistryIndex,
    SkillRunResult,
    load_skill_package,
)

__all__ = [
    "InstalledSkill",
    "SkillEntrypoint",
    "SkillPackageManifest",
    "SkillPermissions",
    "SkillRegistryIndex",
    "SkillRunResult",
    "install_skill",
    "list_installed_skills",
    "load_skill_package",
    "publish_skill",
    "run_skill",
    "validate_skill",
]
