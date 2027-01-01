"""Read the same catalogue for CMake registration and single-dataset runs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import yaml


PARAMETER_KINDS = {"model_parameters", "curve_parameters", "product_parameters",
                   "correlation_parameters"}

# Preserve the original executable for the first mixed-model correlation matrix.
TARGET_ALIASES = {"five_equity_cir_01": "generate_five_equity_cir_correlations_01"}


@dataclass(frozen=True)
class Generator:
    cmake_target: str
    dataset_kind: str
    generator_path: str
    dataset_path: str
    row_count: int

    @property
    def recipe_yaml_path(self):
        return str(Path(self.generator_path).with_name("recipe.yaml"))

    @property
    def generation_yaml_path(self):
        return str(Path(self.generator_path).with_name("generation.yaml"))


def generators(root: Path):
    """Validate identities before building dictionaries, which could hide duplicates."""
    catalog = root / "catalog"
    manifest = json.loads((catalog / "manifest.json").read_text())
    if manifest["count"] != len(manifest["datasets"]):
        raise ValueError("Wrong dataset count in catalog/manifest.json")
    sources = {p.relative_to(root).as_posix() for p in catalog.rglob("generator.cpp")}
    targets = set()
    for row in manifest["datasets"]:
        source = row["source"]
        name = row["id"]
        kind = row["kind"]
        if (not re.fullmatch(r"[a-z0-9_]+(?:/[a-z0-9_]+)+", source)
                or name != Path(source).name or row["catalogPath"] != f"catalog/{source}"
                or row["output"] != f"datasets/{source}.json"
                or kind not in PARAMETER_KINDS | {"prices", "price_gradients", "samples"}):
            raise ValueError(f"Inconsistent catalogue identity: {source}")
        target = TARGET_ALIASES.get(name, "generate_" + name)
        spec = Generator(target, kind, f"catalog/{source}/generator.cpp", row["output"], row["rowCount"])
        if target in targets or spec.generator_path not in sources:
            raise ValueError(f"Duplicate target or missing generator: {target} ({source})")
        if not (root / spec.recipe_yaml_path).is_file():
            raise ValueError(f"Missing recipe: {spec.recipe_yaml_path}")
        targets.add(target)
        sources.remove(spec.generator_path)
        yield spec
    if sources:
        raise ValueError(f"Generators missing from catalog/manifest.json: {sorted(sources)}")


def numerical_profile(leaf: Path, recipe: dict, row_count: int) -> tuple[str, str]:
    """Use the declared profile and verify the exact row partition of a second pass."""
    profile = recipe.get("numerical_profile", {})
    primary = profile.get("primary", "default")
    secondary = profile.get("secondary", "none")
    mask = leaf / "numerical_rows.hpp"
    if (primary, secondary) not in {
        ("default", "none"), ("g2", "none"), ("stable", "none"), ("vg_log", "none"),
        ("legacy", "none"), ("legacy", "stable"), ("legacy", "gamma"), ("vg_log", "gamma"),
    }:
        raise ValueError(f"Unsupported numerical profile in {leaf}: {profile}")
    if secondary != "none":
        if (not mask.is_file() or hashlib.sha256(mask.read_bytes()).hexdigest() != profile.get("mask_sha256")
                or profile.get("total_rows") != row_count
                or not 0 < profile["selected_rows"] <= profile["total_rows"]):
            raise ValueError(f"Invalid numerical replay mask in {leaf}")
    elif mask.exists() or "mask_sha256" in profile:
        raise ValueError(f"Missing secondary numerical profile in {leaf}")
    return primary, secondary


def basket_models(recipe: dict) -> list[str]:
    """Read the actual factor roles, including the discount model, from the recipe."""
    inputs = recipe["inputs"]
    roles = [f"model_{i}" for i in range(5)] + ["rate_model"]
    models = [Path(inputs[role]).parts[-3] for role in roles]
    if any(not re.fullmatch(r"[a-z0-9_]+", name) for name in models):
        raise ValueError(f"Invalid basket model in {recipe['generator']}")
    return models


def cmake_registration(root: Path, spec: Generator) -> str:
    path = root / spec.recipe_yaml_path
    recipe = yaml.load(path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if (recipe["generator"] != spec.generator_path or recipe["kind"] != spec.dataset_kind
            or recipe["dataset_id"] != path.parent.name or recipe["output"]["path"] != spec.dataset_path):
        raise ValueError(f"Recipe differs from manifest: {path}")
    primary, secondary = numerical_profile(path.parent, recipe, spec.row_count)
    fields = [spec.cmake_target, spec.dataset_kind, spec.generator_path, primary, secondary]
    if spec.generator_path.startswith("catalog/multi_asset/"):
        fields.extend(basket_models(recipe))
    return f"ai_factory_register_generator({' '.join(fields)})"


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    for entry in generators(project):
        print(cmake_registration(project, entry))
