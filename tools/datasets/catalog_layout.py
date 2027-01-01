"""Resolve historical logical paths to the published catalog or local work.

Recipes and generation receipts retain their original logical paths and hashes.
The manifests route selected catalog leaves and datasets to their physical homes.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

from tools.datasets.pricing_names import public_name


# The local journal preserves historical manifests under their original names.
_HISTORICAL_ARCHIVE = Path("project_journal/evidence/maintenance-2026-12-31/archives")


@lru_cache(maxsize=8)
def _routes(root: Path) -> dict[str, str]:
    # A promoted public recipe takes precedence over a stale local row.
    manifests = (root / "work/catalog/manifest.json", root / "catalog/manifest.json")
    routes = {}
    for manifest in manifests:
        if not manifest.is_file():
            continue
        for row in json.loads(manifest.read_text())["datasets"]:
            source = row["source"]
            for name in ("generator.cpp", "recipe.yaml", "generation.yaml"):
                routes[f"catalog/{source}/{name}"] = f"{row['catalogPath']}/{name}"
            routes[f"catalog/{source}"] = row["catalogPath"]
            routes[row["originalOutput"]] = row["output"]
            routes[row["output"]] = row["output"]
    return routes


def physical_path(root: Path, relative: str, *, publication_state: bool = False) -> Path:
    """Return the physical location of a logical catalog or dataset path."""
    part = Path(relative)
    if part.parts[:1] in (("datasets",), ("catalog",)) and part.parts[1:2] == ("single_asset",):
        part = Path(part.parts[0], *part.parts[2:])
    if part.parts[1:2] in (("equity",), ("fixed_income",), ("multi_asset",)):
        part = Path(public_name(part.as_posix()))
    if part.is_absolute() or not part.parts or ".." in part.parts:
        raise ValueError(f"Expected a repository-relative path: {relative}")
    base = root.resolve()
    routes = _routes(base)
    route = routes.get(part.as_posix(), part.as_posix())
    if routes and part.as_posix() not in routes and len(part.parts) > 1:
        if part.parts[0] == "catalog" and part.parts[1] in {"parameters", "samples", "equity", "fixed_income", "multi_asset", "model", "product", "curve", "archives", "qualifications", "releases"}:
            destination = ("maintainer/evidence/catalog"
                           if part.parts[1] in {"archives", "qualifications", "releases"}
                           else "work/catalog")
            route = str(Path(destination) / Path(*part.parts[1:]))
        elif part.parts[0] == "datasets" and part.parts[1] == "prod":
            suffix = part.parts[2:]
            destination = "maintainer/evidence/datasets" if suffix and suffix[0] in {"qualifications", "releases"} else "datasets"
            route = str(Path(destination) / Path(*suffix))
        elif part.parts[0] == "datasets" and part.parts[1] == "other":
            route = str(Path("work/datasets") / Path(*part.parts[2:]))
        elif part.parts[0] == "datasets" and part.parts[1] in {"qualifications", "releases"}:
            route = str(Path("maintainer/evidence/datasets") / Path(*part.parts[1:]))
        elif part.parts[0] == "datasets" and part.parts[1] in {"model", "product", "curve"}:
            route = str(Path("work/datasets") / Path(*part.parts[1:]))
    # Historical receipts retain their original logical work paths. Their
    # bytes and hashes remain fixed while completed evidence lives outside work.
    route_parts = Path(route).parts
    if len(route_parts) >= 3 and route_parts[:2] in {
        ("work", "catalog"), ("work", "datasets")
    } and route_parts[2] in {"archives", "qualifications", "releases"}:
        route = str(Path("maintainer/evidence") / Path(*route_parts[1:]))
    legacy = Path(route)
    if legacy.parts[:2] == ("maintainer", "evidence") and (base / _HISTORICAL_ARCHIVE).is_dir():
        route = str(_HISTORICAL_ARCHIVE.joinpath(*legacy.parts[2:]))
    # Optional producer layout. Public recipe paths remain datasets/<collection>/...;
    # newly validated deliveries shadow the externally published collection.
    physical = Path(route)
    if (publication_state and len(physical.parts) > 1 and physical.parts[0] == "datasets"
            and physical.parts[1] not in {"published", "unpublished"}
            and (base / "datasets/published").is_dir()):
        suffix = Path(*physical.parts[1:])
        pending = base / "datasets/unpublished" / suffix
        published = base / "datasets/published" / suffix
        route = str((pending if pending.exists() or not published.exists()
                     else published).relative_to(base))
    path = base / route
    if path.resolve() != path:
        raise ValueError(f"Artifact path traverses a symlink: {path}")
    return path
