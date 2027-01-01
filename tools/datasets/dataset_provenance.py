"""Record generation evidence and compare dataset reuse without claiming certification."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path
import subprocess
import tarfile

import yaml

from tools.datasets.metadata_format import normalize_generation
from tools.datasets.artifact_publication import contained_path, digest
from tools.datasets.metadata_schemas import validate_document


def fingerprint(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def parameter_fingerprint(path: Path) -> tuple[str, str]:
    """Keep every non-presentation field and row order; ignore file locations."""
    document = json.loads(path.read_text())
    roles = [key for key in ("models", "products", "curves") if key in document]
    if len(roles) != 1 or not isinstance(document[roles[0]], list):
        raise ValueError(f"Unknown parameter dataset schema: {path}")
    if (type(document.get("row_count")) is not int or document["row_count"] <= 0
            or document["row_count"] != len(document[roles[0]])):
        raise ValueError(f"Invalid parameter row count: {path}")
    semantic = {key: value for key, value in document.items()
                if key not in {"catalog", "url", "timing", "title"}}
    return roles[0], fingerprint(semantic)


def input_fingerprints(root: Path, paths: list[str]) -> dict:
    result = {}
    for relative in paths:
        role, checksum = parameter_fingerprint(contained_path(root, relative))
        if role in result:
            raise ValueError(f"Ambiguous parameter role: {role}")
        result[role] = checksum
    return result


def snapshot_sources(root: Path, destination: Path) -> str:
    """Archive the actual tracked/untracked maintained implementation, not only HEAD.

    This broad archive is provenance, never a semantic-compatibility fingerprint.
    SDKs, drivers and external libraries are not bundled.
    """
    try:
        names = subprocess.check_output([
            "git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
            "src", "tools", "cmake", "CMakeLists.txt", "CMakePresets.json",
        ], cwd=root, stderr=subprocess.DEVNULL).decode().split("\0")
    except (FileNotFoundError, subprocess.CalledProcessError):
        # Source copies on the PPTI omit .git. Snapshot the maintained tree
        # directly while excluding Python bytecode created during this run.
        names = []
        for directory in ("src", "tools", "cmake"):
            source = root / directory
            if source.is_dir():
                names.extend(str(path.relative_to(root)) for path in source.rglob("*")
                             if path.is_file() and "__pycache__" not in path.parts
                             and path.suffix != ".pyc")
        names.extend(name for name in ("CMakeLists.txt", "CMakePresets.json")
                     if (root / name).is_file())
    with tarfile.open(destination, "x:gz") as archive:
        for name in sorted(set(names) - {""}):
            path = contained_path(root, name)
            if path.is_file():
                before = digest(path)
                archive.add(path, arcname=name, recursive=False)
                if digest(path) != before:
                    raise ValueError(f"Source changed during snapshot: {name}")
    return digest(destination)


SCHEMA_VERSION = 4


def readable_duration(seconds: float) -> str:
    """Render a measured wall time without leading zero units."""
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Generation wall time must be finite and non-negative")
    milliseconds = round(seconds * 1000)
    if milliseconds < 1000:
        return (f"{seconds * 1000:.3f}".rstrip("0").rstrip(".") or "0") + " ms"
    whole, ms = divmod(milliseconds, 1000)
    days, remainder = divmod(whole, 86_400)
    hours, remainder = divmod(remainder, 3_600)
    minutes, remainder = divmod(remainder, 60)
    fields = [(days, "j"), (hours, "h"), (minutes, "min"),
              (remainder, "s"), (ms, "ms")]
    first = next((i for i, (value, _) in enumerate(fields) if value), 4)
    last = 4 if ms else 3
    return " ".join(f"{value} {unit}" for value, unit in fields[first:last + 1])


def _version(command: list[str]) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=10, check=True)
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        return next((line for line in lines if "release " in line), lines[0])
    except (OSError, subprocess.SubprocessError, IndexError):
        return "unavailable"


def software_versions(build: Path) -> dict[str, str]:
    """Record the tools actually named by this build; no build hash is a reuse gate."""
    cache = {}
    cache_file = build / "CMakeCache.txt"
    if cache_file.is_file():
        for line in cache_file.read_text().splitlines():
            if "=" in line and ":" in line.split("=", 1)[0]:
                key, value = line.split("=", 1)
                cache[key.split(":", 1)[0]] = value
    cxx = cache.get("CMAKE_CXX_COMPILER", "")
    nvcc = cache.get("CMAKE_CUDA_COMPILER", "")
    # CMake records the compiler that built the binaries. Read that record
    # first: a campaign can be collected from a node without the same nvcc.
    cmake_parts = [cache.get(f"CMAKE_CACHE_{part}_VERSION")
                   for part in ("MAJOR", "MINOR", "PATCH")]
    cmake_version = ".".join(cmake_parts) if all(cmake_parts) else None
    compiler_facts = {}
    if cmake_version:
        for language in ("CXX", "CUDA"):
            description = build / "CMakeFiles" / cmake_version / f"CMake{language}Compiler.cmake"
            if description.is_file():
                compiler_facts.update(dict(re.findall(
                    r'set\((CMAKE_(?:CXX|CUDA)_COMPILER_(?:ID|VERSION)) "([^"\n]+)"\)',
                    description.read_text())))
    cxx_version = compiler_facts.get("CMAKE_CXX_COMPILER_VERSION")
    versions = {
        "cmake": cmake_version or _version(["cmake", "--version"]),
        "cxx_compiler": (
            (compiler_facts.get("CMAKE_CXX_COMPILER_ID", "") + " " + cxx_version).strip()
            if cxx_version else (_version([cxx, "--version"]) if cxx else "unavailable")),
        "cuda_compiler": compiler_facts.get("CMAKE_CUDA_COMPILER_VERSION")
            or (_version([nvcc, "--version"]) if nvcc else "unavailable"),
    }
    cuda_architectures = (cache.get("CUDA_WORKBENCH_ARCHITECTURES")
                          or cache.get("CMAKE_CUDA_ARCHITECTURES"))
    if cuda_architectures:
        versions["cuda_target_architectures"] = cuda_architectures
    json_config = Path(cache.get("nlohmann_json_DIR", "/nonexistent")) / "nlohmann_jsonConfigVersion.cmake"
    if json_config.is_file():
        match = re.search(r'PACKAGE_VERSION\s+"([^"]+)"', json_config.read_text())
        if match:
            versions["nlohmann_json"] = match.group(1)
    mathdx = cache.get("AI_FACTORY_MATHDX_ROOT", "")
    match = re.search(r'nvidia-mathdx-([0-9][^-]*)', mathdx)
    if match:
        versions["mathdx"] = match.group(1)
    return versions


def cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def known_fields(values: dict | None) -> dict:
    """Keep only technical facts that were actually recorded."""
    return {key: value for key, value in (values or {}).items()
            if value not in (None, "", "unavailable")}


def hardware_from_observation(observation: dict | None, *, cpu: bool = False) -> dict:
    observation = observation or {}
    if cpu:
        result = {"device": "cpu"}
    else:
        result = {}
    for source, target in (("cpu_model", "cpu_model"),):
        if observation.get(source):
            result[target] = observation[source]
    if cpu:
        return result
    visible = observation.get("cuda_visible_devices")
    rows = list(csv.DictReader((observation.get("stdout") or "").splitlines(), skipinitialspace=True))
    if rows:
        selected = (visible or "0").split(",")[0].strip()
        row = next((row for row in rows
                    if selected in {row.get("index", "").strip(),
                                    row.get("uuid", "").strip()}), rows[0])
        if row.get("name"):
            result["device"] = "gpu"
        for source, target in (("name", "name"),
                               ("uuid", "uuid"), ("compute_cap", "compute_capability"),
                               ("driver_version", "driver_version")):
            if row.get(source):
                result[target] = row[source].strip()
    return result

def generation_record(native: dict, recipe_path: str, dataset_path: str,
                      input_paths: dict[str, str], input_root: Path,
                      hardware: dict, software: dict,
                      wall_seconds: float | None = None) -> dict:
    """Keep a small editable receipt for the currently published JSON."""
    if not isinstance(native, dict) or native.get("status") != "complete":
        raise ValueError("Native generation receipt is incomplete")
    row_count = native.get("artifact", {}).get("row_count")
    if type(row_count) is not int or row_count < 1:
        raise ValueError("Native generation receipt lacks a valid row count")
    record = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "inputs": {role: {"path": relative,
                          "sha256": digest(contained_path(input_root, relative))}
                   for role, relative in input_paths.items()},
        "output": {"path": dataset_path,
                   "sha256": digest(contained_path(input_root, dataset_path))},
    }
    hardware = known_fields({key: value for key, value in hardware.items()
                             if key not in {"host", "index", "cuda_visible_devices"}})
    software = known_fields(software)
    if hardware:
        record["hardware"] = hardware
    if software:
        record["software"] = software
    # wall_seconds is accepted for older collection scripts; never publish it.
    # Campaign logs keep measured durations independently of this receipt.
    record = normalize_generation(record)
    validate_document(record, "generation", recipe_path)
    return record


def measured_attempt_wall_seconds(work: Path, fallback: float | None) -> float | None:
    """Sum generator invocations, including completed checkpoint attempts."""
    total = 0.0
    found = False
    for journal in sorted(work.parents[1].glob("attempt-*/progress.jsonl")):
        for line in journal.read_text().splitlines():
            event = json.loads(line)
            if event.get("event") == "generator_exited":
                value = event.get("wall_seconds")
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid measured wall time: {journal}")
                total += value
                found = True
    return total if found else fallback


def attach_generation(work: Path, job: dict, state: dict) -> None:
    """Replace a checked native receipt with the compact publication record."""
    path = contained_path(work, job["generation"])
    native = yaml.safe_load(path.read_text())
    if not isinstance(native, dict) or native.get("schema_version") != 1:
        raise ValueError("Expected the native version-one generation receipt")
    if any(key in native for key in ("recipe", "inputs", "record_sha256")):
        raise ValueError("Native generation receipt unexpectedly contains provenance")
    recipe = yaml.safe_load(contained_path(work, job["recipe"]).read_text())
    if not isinstance(recipe, dict):
        raise ValueError("Invalid frozen recipe")
    record = generation_record(
        native, job["recipe"], job["dataset"], recipe.get("inputs", {}), work,
        hardware_from_observation(
            job.get("gpu_before"),
            cpu=job["kind"] in {"model_parameters", "product_parameters", "curve_parameters",
                                 "correlation_parameters"}),
        software_versions(Path(state["build"])),
    )
    path.write_text(yaml.safe_dump(record, sort_keys=False))


def _check_published_json(recipe: dict, generation: dict, document: dict) -> None:
    if not isinstance(document, dict):
        raise ValueError("Dataset JSON must be an object")
    rows = recipe.get("candidate_row_count", recipe.get("row_count"))
    kind = recipe.get("kind")
    selected_rows = document.get("row_count")
    selection = recipe.get("row_selection")
    selected_contract = (kind in {"prices", "price_gradients"}
                         and isinstance(selection, dict)
                         and selection.get("method") in {
                             "resolved_rate_strike_above_minimum",
                             "resolved_bond_nonzero_support",
                         })
    valid_rows = (type(rows) is int and rows > 0
                  and type(selected_rows) is int
                  and (0 < selected_rows <= rows if selected_contract
                       else selected_rows == rows))
    if (not valid_rows
            or (generation.get("schema_version") not in (3, 4)
                and generation["artifact"].get("row_count") != selected_rows)
            or document.get("database_id") != recipe.get("dataset_id")):
        raise ValueError("Dataset identity or row count contradicts recipe")
    if kind == "price_gradients":
        from tools.datasets.price_gradients.contract import (
            _check_compact_outputs, _mixed_pairs, _selected_names)
        sensitivity = recipe["sensitivity"]
        names = [item["parameter"] for item in sensitivity["parameters"]]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate gradient parameter in recipe")
        orders = sensitivity.get("orders", ["first"])
        if any(order not in {"first", "diagonal_second", "mixed_second"}
               for order in orders) or len(set(orders)) != len(orders):
            raise ValueError("Invalid derivative orders in recipe")
        first = _selected_names(sensitivity, "first", names, "first" in orders)
        reconstructed = sensitivity.get("reconstructible_from_price", [])
        if reconstructed:
            if "first" not in orders or not isinstance(reconstructed, list):
                raise ValueError("Analytic gradients require first-order output")
            derived = [item.get("parameter") for item in reconstructed
                       if isinstance(item, dict)]
            if (len(derived) != len(reconstructed)
                    or any(not isinstance(name, str) or not name for name in derived)
                    or len(set(derived)) != len(derived)
                    or set(derived) & set(names)):
                raise ValueError("Invalid analytic gradient declaration")
            first = first + derived
        diagonal = _selected_names(sensitivity, "diagonal_second", names,
                                   "diagonal_second" in orders)
        mixed = ([a + "|" + b for a, b in _mixed_pairs(sensitivity, names)]
                 if "mixed_second" in orders else [])
        _check_compact_outputs(document, first, diagonal, mixed,
                               recipe.get("paths_per_price", 0),
                               "curve" in recipe.get("inputs", {}),
                               recipe.get("option_side"))
    elif kind == "prices":
        results = document.get("results")
        if not isinstance(results, list) or len(results) != selected_rows:
            raise ValueError("Price result count contradicts recipe")
        multi_asset = isinstance(document.get("model_datasets"), list)
        expected_keys = ({"model_ids", "product_id", "correlation_id", "price"}
                         if multi_asset else {"model_id", "product_id", "price"})
        if "curve" in recipe.get("inputs", {}):
            expected_keys.add("curve_id")
        if "rate_model" in recipe.get("inputs", {}):
            expected_keys.add("rate_model_id")
        has_mc_error = recipe.get("paths_per_price", 0) > 0
        if has_mc_error:
            expected_keys.add("standard_error")
        for index, row in enumerate(results, 1):
            if not isinstance(row, dict) or not expected_keys <= set(row):
                raise ValueError(f"Invalid compact price row at {index}")
            if multi_asset and "id" in row and (type(row["id"]) is not int or row["id"] != index - 1):
                raise ValueError(f"Invalid zero-based result ID at row {index}")
            if multi_asset and (not isinstance(row["model_ids"], list)
                                or len(row["model_ids"]) != len(document["model_datasets"])):
                raise ValueError(f"Invalid multi-asset model IDs at row {index}")
            outputs = row
            if not isinstance(outputs, dict):
                raise ValueError(f"Invalid price outputs at row {index}")
            value = outputs.get("price")
            error = outputs.get("standard_error")
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or (has_mc_error
                        and (type(error) not in (int, float)
                             or not math.isfinite(error) or error < 0))):
                raise ValueError(f"Invalid price or standard error at row {index}")
    elif kind in {"model_parameters", "product_parameters", "curve_parameters",
                  "correlation_parameters"}:
        role = {"model_parameters": "models", "product_parameters": "products",
                "curve_parameters": "curves",
                "correlation_parameters": "correlations"}[kind]
        if not isinstance(document.get(role), list) or len(document[role]) != rows:
            raise ValueError("Parameter result count contradicts recipe")


def generation_inputs(recipe: dict, generation: dict) -> dict:
    """Read the legacy product-shard role without editing the historical receipt."""
    inputs = generation["inputs"]
    if (recipe.get("kind") == "product_parameters" and generation["schema_version"] == 4
            and set(recipe.get("inputs", {})) == {"source_product"} and set(inputs) == {"source"}
            and "source_sha256" in recipe.get("selection", {})):
        return {"source_product": inputs["source"]}
    return inputs


def assess(recipe: dict, generation: dict, dataset: Path, root: Path | None = None) -> dict:
    """Check current metadata and JSON, without freezing historical code bytes."""
    def result(status: str, *reasons: str) -> dict:
        return {"status": status, "reasons": list(reasons),
                "certification": "not_assessed"}

    if not isinstance(recipe, dict) or not isinstance(generation, dict):
        return result("review_required", "Missing recipe or generation metadata")
    if generation.get("schema_version") not in (1, 2, 3, 4):
        return result("review_required", "Missing or unsupported generation metadata")
    try:
        validate_document(recipe, "recipe", dataset)
        validate_document(generation, "generation", dataset)
        version = generation["schema_version"]
        output = generation["output"] if version in (3, 4) else generation["artifact"]
        if output.get("sha256") != digest(dataset):
            return result("invalid", "Published JSON SHA256 differs from generation.yaml")
        if version in (1, 2) and generation["recipe"].get("path") is None:
            return result("invalid", "Generation receipt has no recipe path")
        if version in (2, 3, 4):
            if version in (2, 4) and output["path"] != recipe.get("output", {}).get("path"):
                return result("invalid", "Published JSON path contradicts recipe")
            inputs = generation_inputs(recipe, generation)
            if (version == 4 and recipe.get("kind") == "product_parameters"
                    and "source_product" in inputs and "source_sha256" in recipe.get("selection", {})
                    and inputs["source_product"]["sha256"] != recipe["selection"]["source_sha256"]):
                return result("invalid", "Product selection SHA256 differs from generation.yaml")
            declared_inputs = recipe.get("inputs", {})
            if set(inputs) != set(declared_inputs):
                return result("invalid", "Input roles contradict recipe")
            if version in (2, 4) and {
                role: item["path"] for role, item in inputs.items()
            } != declared_inputs:
                return result("invalid", "Input paths contradict recipe")
            if root is not None:
                if contained_path(root, recipe["output"]["path"]).resolve() != dataset.resolve():
                    return result("invalid", "Published JSON path contradicts recipe")
                for role, relative in declared_inputs.items():
                    input_file = contained_path(root, relative)
                    checksum = (inputs[role] if version == 3
                                else inputs[role]["sha256"])
                    if input_file.is_file() and digest(input_file) != checksum:
                        return result("review_required", f"Current {role} input differs from generation.yaml")
        if recipe.get("kind") == "samples":
            from tools.datasets.generate_catalog import check_samples
            if version in (1, 2) and output.get("row_count") != recipe.get("row_count"):
                raise ValueError("Sample row count contradicts recipe")
            check_samples(dataset, {"generation": str(Path(recipe["generator"]).with_name("generation.yaml")),
                                    "rows": recipe["row_count"]}, recipe)
            document = None
        else:
            document = json.loads(dataset.read_text())
            _check_published_json(recipe, generation, document)
        if root is not None and recipe.get("kind") in {"prices", "price_gradients"}:
            for role, relative in recipe.get("inputs", {}).items():
                input_file = contained_path(root, relative)
                if not input_file.is_file():
                    continue
                source = json.loads(input_file.read_text())
                if role.startswith("model_") and role[6:].isdigit():
                    references = document.get("model_datasets", [])
                    index = int(role[6:])
                    reference = (references[index]
                                 if isinstance(references, list)
                                 and index < len(references) else None)
                else:
                    reference = document.get(role + "_dataset")
                if (not isinstance(reference, dict)
                        or reference.get("id") != source.get("database_id")):
                    raise ValueError(f"{role} dataset reference contradicts recipe input")
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        return result("invalid", str(error))
    return result("compatible", "Current recipe and generation metadata describe the published JSON",
                  "This does not certify a numerical rerun or historical execution claims")
