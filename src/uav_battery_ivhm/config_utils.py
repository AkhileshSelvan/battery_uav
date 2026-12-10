"""Configuration and artifact path resolution helpers for uav_battery_ivhm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
# Populated at wheel-build time by setup.py (mirrors configs/ and artifacts/models/).
# Absent in editable/source-checkout installs, where REPO_ROOT is used instead.
BUNDLED_DIR = PACKAGE_DIR / "_data"
_BUNDLED_PACK_CONFIG = BUNDLED_DIR / "configs" / "battery_pack.yaml"
# Wheel installs carry the bundled copy; REPO_ROOT is only meaningful for source checkouts.
DEFAULT_PACK_CONFIG = (
    _BUNDLED_PACK_CONFIG if _BUNDLED_PACK_CONFIG.exists() else REPO_ROOT / "configs" / "battery_pack.yaml"
)


def load_pack_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load battery pack and IVHM threshold YAML configuration."""
    if config_path is not None:
        cfg_file = Path(config_path)
        if not cfg_file.is_absolute():
            for root in (Path.cwd(), BUNDLED_DIR, REPO_ROOT):
                candidate = root / cfg_file
                if candidate.exists():
                    cfg_file = candidate
                    break
            else:
                cfg_file = REPO_ROOT / cfg_file
    else:
        cfg_file = DEFAULT_PACK_CONFIG

    if not cfg_file.exists():
        raise FileNotFoundError(f"Battery pack config not found: {cfg_file}")

    with open(cfg_file, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    cfg["_config_dir"] = str(cfg_file.resolve().parent)
    cfg["_base_dir"] = str(cfg_file.resolve().parent.parent)
    return cfg


def resolve_artifact_path(
    path_like: str | Path,
    cfg: dict[str, Any] | None = None,
) -> Path:
    """Resolve an artifact or config path against CWD, config base dir, or repo root."""
    p = Path(path_like)
    if p.is_absolute():
        return p

    search_roots: list[Path] = [Path.cwd()]
    if cfg and "_base_dir" in cfg:
        search_roots.append(Path(cfg["_base_dir"]))
    search_roots.append(BUNDLED_DIR)
    search_roots.append(REPO_ROOT)

    for root in search_roots:
        cand = root / p
        if cand.exists():
            return cand

    # Fallback: check configs/<filename> and artifacts/models/<filename>
    for root in search_roots:
        for folder in ("configs", "models_artifacts", "artifacts/models"):
            cand = root / folder / p.name
            if cand.exists():
                return cand

    return (Path(cfg["_base_dir"]) if cfg and "_base_dir" in cfg else REPO_ROOT) / p


def require_artifact(path: str | Path, label: str) -> Path:
    """Return ``path`` if it is an existing file, else raise a descriptive FileNotFoundError."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Required {label} not found: {p}. Pass an explicit path to IVHMEngine, set it under "
            "'artifacts:' in the pack config, or reinstall the package so the bundled artifacts "
            "(uav_battery_ivhm/_data/) are present."
        )
    return p
