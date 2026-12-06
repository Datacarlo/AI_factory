"""Published metadata tracks current content, without freezing historic code bytes."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import yaml

from tools.datasets import check_dataset_compatibility as checker
from tools.datasets import dataset_provenance as provenance
from tools.datasets import refresh_generation
from tools.datasets.artifact_publication import digest


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset_rel = "datasets/prices.json"
        self.dataset = self.root / self.dataset_rel
        self.dataset.parent.mkdir()
        self.document = {
            "database_id": "prices", "row_count": 1,
            "model_family": "test", "product_family": "test",
            "model_dataset": {"id": "model"},
            "product_dataset": {"id": "product"},
            "results": [{"model_id": "m1", "product_id": "p1",
                         "price": 1.25, "standard_error": 0.01}],
        }
        self.save_dataset()
        self.recipe_rel = "catalog/example/recipe.yaml"
        self.recipe_path = self.root / self.recipe_rel
        self.recipe_path.parent.mkdir(parents=True)
        self.recipe = {
            "schema_version": 1, "kind": "prices", "dataset_id": "prices",
            "generator": "catalog/example/generator.cpp", "row_count": 1,
            "output": {"path": self.dataset_rel, "format": "json"},
            "paths_per_price": 1_048_576, "seeds": {"dynamics": 123},
        }
        self.save_recipe()
        self.generation_path = self.root / "catalog/example/generation.yaml"
        self.native = {"schema_version": 1, "status": "complete",
                       "artifact": {"row_count": 1},
                       "execution": {"paths_per_price": 1_048_576},
                       "timing": {"wall_seconds": 1.0, "kernel_seconds": .9}}
        self.generation = provenance.generation_record(
            self.native, self.recipe_rel, self.dataset_rel, {}, self.root,
            {"device": "gpu", "name": "test GPU", "host": "test", "cpu_model": "test CPU"},
            {"cmake": "3.31", "cxx_compiler": "14.2", "cuda_compiler": "13.2"})
        self.save_generation()

    def save_dataset(self):
        self.dataset.write_text(json.dumps(self.document))

    def save_recipe(self):
        self.recipe_path.write_text(yaml.safe_dump(self.recipe))

    def save_generation(self):
        self.generation_path.write_text(yaml.safe_dump(self.generation))

    def assess(self):
        return provenance.assess(self.recipe, self.generation, self.dataset, self.root)

    def test_current_metadata_is_compatible_without_numerical_certification(self):
        result = self.assess()
        self.assertEqual(result["status"], "compatible")
        self.assertEqual(result["certification"], "not_assessed")
        self.assertNotIn("record_sha256", self.generation)
        self.assertNotIn("execution", self.generation)

    def test_execution_times_never_enter_public_receipt(self):
        record = provenance.generation_record(
            self.native, self.recipe_rel, self.dataset_rel, {}, self.root,
            {}, {}, wall_seconds=123.0)
        self.assertNotIn("timing", record)
        previous = {**record, "timing": {"wall_seconds": 123.0, "duration": "2 min 3 s"}}
        refreshed = refresh_generation.refresh(
            self.recipe, previous, self.dataset, self.root, [])
        self.assertEqual(refreshed, record)
        self.assertEqual(previous["timing"]["wall_seconds"], 123.0)

    def test_software_uses_build_compilers_without_executing_remote_tools(self):
        build = self.root / "historical_build"
        compiler_dir = build / "CMakeFiles" / "3.31.6"
        compiler_dir.mkdir(parents=True)
        (build / "CMakeCache.txt").write_text(
            "CMAKE_CACHE_MAJOR_VERSION:INTERNAL=3\n"
            "CMAKE_CACHE_MINOR_VERSION:INTERNAL=31\n"
            "CMAKE_CACHE_PATCH_VERSION:INTERNAL=6\n"
            "CMAKE_CXX_COMPILER:FILEPATH=/remote/g++\n"
            "CMAKE_CUDA_COMPILER:FILEPATH=/remote/nvcc\n"
            "CMAKE_CUDA_ARCHITECTURES:STRING=70\n")
        for language, identity, version in [("CXX", "GNU", "14.2.0"), ("CUDA", "NVIDIA", "12.9.41")]:
            (compiler_dir / f"CMake{language}Compiler.cmake").write_text(
                f'set(CMAKE_{language}_COMPILER_ID "{identity}")\n'
                f'set(CMAKE_{language}_COMPILER_VERSION "{version}")\n')
        with patch.object(provenance, "_version", side_effect=AssertionError("must use build records")):
            software = provenance.software_versions(build)
        self.assertEqual(software["cxx_compiler"], "GNU 14.2.0")
        self.assertEqual(software["cuda_compiler"], "12.9.41")
        self.assertEqual(software["cuda_target_architectures"], "70")

    def test_multi_asset_prices_and_standard_errors(self):
        self.document.pop("model_dataset")
        self.document["model_datasets"] = [{"id": "model_a"}, {"id": "model_b"}]
        self.document["results"] = [{
            "id": 0, "model_ids": ["m1", "m2"], "product_id": "p1",
            "correlation_id": "c1", "price": 1.25, "standard_error": 0.01,
        }]
        self.save_dataset()
        self.generation["output"]["sha256"] = digest(self.dataset)
        self.assertEqual(self.assess()["status"], "compatible")
        self.document["results"][0]["id"] = 1
        self.save_dataset()
        self.generation["output"]["sha256"] = digest(self.dataset)
        self.assertEqual(self.assess()["status"], "invalid")
        self.document["results"][0]["id"] = 0
        self.document["results"][0]["standard_error"] = -0.01
        self.save_dataset()
        self.generation["output"]["sha256"] = digest(self.dataset)
        self.assertEqual(self.assess()["status"], "invalid")

    def test_recipe_and_hardware_may_change_without_generation_gate(self):
        self.recipe["seeds"]["dynamics"] = 124
        self.generation["hardware"]["name"] = "corrected GPU name"
        self.assertEqual(self.assess()["status"], "compatible")

    def test_json_edit_needs_only_current_output_sha(self):
        self.document["results"][0]["price"] = 1.5
        self.save_dataset()
        self.assertEqual(self.assess()["status"], "invalid")
        self.generation["output"]["sha256"] = digest(self.dataset)
        self.assertEqual(self.assess()["status"], "compatible")

    def test_recipe_must_describe_current_json(self):
        self.recipe["row_count"] = 2
        self.assertEqual(self.assess()["status"], "invalid")
        self.recipe["row_count"] = 1
        self.recipe["output"]["path"] = "datasets/another.json"
        self.assertEqual(self.assess()["status"], "invalid")

    def test_selected_result_count_is_bounded_by_candidate_count(self):
        self.recipe.pop("row_count")
        self.recipe["candidate_row_count"] = 2
        self.recipe["row_selection"] = {
            "method": "resolved_bond_nonzero_support"}
        self.assertEqual(self.assess()["status"], "compatible")
        self.recipe.pop("row_selection")
        self.assertEqual(self.assess()["status"], "invalid")
        self.recipe["row_selection"] = {
            "method": "resolved_bond_nonzero_support"}
        self.recipe["candidate_row_count"] = 0
        self.assertEqual(self.assess()["status"], "invalid")

    def test_input_sha_is_current_metadata_not_an_immutable_gate(self):
        relative = "datasets/model/example.json"
        parameter = self.root / relative
        parameter.parent.mkdir(parents=True)
        parameter.write_text('{"database_id":"example","row_count":1,'
                             '"models":[{"id":"000001","parameters":{"x":1}}]}')
        self.document["model_dataset"] = {"id": "example"}
        self.save_dataset()
        self.generation["output"]["sha256"] = digest(self.dataset)
        self.recipe["inputs"] = {"model": relative}
        self.generation["inputs"] = {"model": {"path": relative, "sha256": digest(parameter)}}
        self.assertEqual(self.assess()["status"], "compatible")
        parameter.write_text('{"database_id":"example","row_count":1,'
                             '"models":[{"id":"000001","parameters":{"x":2}}]}')
        self.assertEqual(self.assess()["status"], "review_required")
        self.generation["inputs"]["model"]["sha256"] = digest(parameter)
        self.assertEqual(self.assess()["status"], "compatible")

    def test_refresh_preserves_historical_input_hash_after_parameter_replacement(self):
        relative = "datasets/model/example.json"
        parameter = self.root / relative
        parameter.parent.mkdir(parents=True)
        parameter.write_text('{"database_id":"example","row_count":1,'
                             '"models":[{"id":"000001","parameters":{"x":1}}]}')
        old_hash = digest(parameter)
        self.recipe["inputs"] = {"model": relative}
        self.generation["inputs"] = {"model": {"path": relative, "sha256": old_hash}}
        self.document["model_dataset"] = {
            "id": "example"
        }
        self.save_dataset()
        self.generation["output"]["sha256"] = digest(self.dataset)
        parameter.write_text('{"database_id":"example","row_count":1,'
                             '"models":[{"id":"000001","parameters":{"x":2}}]}')
        refreshed = refresh_generation.refresh(
            self.recipe, self.generation, self.dataset, self.root, []
        )
        self.assertEqual(refreshed["inputs"]["model"], {"path": relative, "sha256": old_hash})
        self.assertEqual(
            provenance.assess(self.recipe, refreshed, self.dataset, self.root)["status"],
            "review_required",
        )

    def test_gradients_can_be_curated_with_recipe_and_sha_update(self):
        self.recipe["kind"] = "price_gradients"
        self.recipe["sensitivity"] = {"parameters": [
            {"parameter": "model.spot"}, {"parameter": "model.risk_free_rate"}]}
        self.document = {
            "database_id": "prices", "model_family": "test",
            "product_family": "european_option",
            "row_count": 1,
            "model_dataset": {"id": "model"},
            "product_dataset": {"id": "product"},
            "results": [{"model_id": "m1", "product_id": "p1", "price": 1.25,
                         "standard_error": .01,
                         "gradients": {"model.spot": .4,
                                       "model.risk_free_rate": -.1},
                         "gradient_standard_errors": {"model.spot": .02,
                                                      "model.risk_free_rate": .03}}],
        }
        self.save_dataset()
        self.generation["output"]["sha256"] = digest(self.dataset)
        self.assertEqual(self.assess()["status"], "compatible")
        self.recipe["sensitivity"]["parameters"].pop()
        row = self.document["results"][0]
        row["gradients"].pop("model.risk_free_rate")
        row["gradient_standard_errors"].pop("model.risk_free_rate")
        self.save_dataset()
        self.generation["output"]["sha256"] = digest(self.dataset)
        self.assertEqual(self.assess()["status"], "compatible")
        row["gradients"]["model.risk_free_rate"] = -.1
        self.save_dataset()
        self.generation["output"]["sha256"] = digest(self.dataset)
        self.assertEqual(self.assess()["status"], "invalid")

    def test_reconstructed_gradient_is_declared_and_present(self):
        self.recipe["kind"] = "price_gradients"
        self.recipe["sensitivity"] = {
            "parameters": [{"parameter": "model.variance"}],
            "reconstructible_from_price": [
                {"parameter": "model.spot", "formula": "price / model.spot"}],
        }
        row = self.document["results"][0]
        row["gradients"] = {"model.variance": .2, "model.spot": 1.25}
        row["gradient_standard_errors"] = {
            "model.variance": .03, "model.spot": .01}
        self.save_dataset()
        self.generation["output"]["sha256"] = digest(self.dataset)
        self.assertEqual(self.assess()["status"], "compatible")
        row["gradients"].pop("model.spot")
        row["gradient_standard_errors"].pop("model.spot")
        self.save_dataset()
        self.generation["output"]["sha256"] = digest(self.dataset)
        self.assertEqual(self.assess()["status"], "invalid")

    def test_legacy_receipt_does_not_lock_recipe_or_execution(self):
        old = {**self.native, "recipe": {"path": self.recipe_rel,
                                          "sha256": "a" * 64},
               "artifact": {"row_count": 1, "sha256": digest(self.dataset)},
               "inputs": {}, "provenance": {}, "record_sha256": "b" * 64}
        self.generation = old
        self.recipe["seeds"]["dynamics"] = 456
        self.assertEqual(self.assess()["status"], "compatible")

    def test_invalid_or_missing_receipt(self):
        for receipt in (None, {}, {"schema_version": 99}):
            self.generation = receipt
            self.assertEqual(self.assess()["status"], "review_required")

    def test_refresh_migrates_legacy_receipt_without_inventing_versions(self):
        previous = {**self.native,
                    "recipe": {"path": self.recipe_rel, "sha256": "a" * 64},
                    "artifact": {"row_count": 1, "sha256": digest(self.dataset)},
                    "provenance": {"runtime_observation": {
                        "stdout": "index, name, uuid, driver_version\n"
                                  "0, Test GPU, gpu-1, 123.45\n"}},
                    "record_sha256": "b" * 64}
        record = refresh_generation.refresh(
            self.recipe, previous, self.dataset, self.root, [])
        self.assertEqual(record["schema_version"], 4)
        self.assertEqual(record["hardware"]["name"], "Test GPU")
        self.assertNotIn("software", record)
        self.assertEqual(record["output"]["sha256"], digest(self.dataset))

    def test_refresh_accepts_a_coherent_json_edit_without_special_permission(self):
        self.document["results"][0]["price"] = 1.5
        self.save_dataset()
        record = refresh_generation.refresh(
            self.recipe, self.generation, self.dataset, self.root, [])
        self.assertEqual(record["output"]["sha256"], digest(self.dataset))
        self.assertNotIn("curation", record)

    def test_samples_are_checked_as_a_stream(self):
        self.recipe.update(kind="samples", dataset_id="prices", row_count=2,
                           shape={"parameter_count": 1, "paths_per_parameter": 2},
                           maturity_sampling={"minimum_days": 1,
                                              "maximum_days": 10})
        self.dataset.write_text("""{
"database_id": "prices",
"model_family": "test",
"row_count": 2,
"time_convention": {"days_per_year":252},
"results": [
{"id":0,"parameters":{"spot":1.0},"maturity_days":1,"values":{"spot":1.0}},
{"id":1,"parameters":{"spot":1.0},"maturity_days":2,"values":{"spot":1.1}}
]
}""")
        self.generation["output"]["sha256"] = digest(self.dataset)
        self.assertEqual(self.assess()["status"], "compatible")

    def test_native_receipt_cannot_be_enriched_twice(self):
        work = self.root
        job = {"generation": "catalog/example/generation.yaml"}
        with self.assertRaisesRegex(ValueError, "native version-one"):
            provenance.attach_generation(work, job, {"build": str(self.root)})

    def test_source_archive_preserves_actual_bytes(self):
        (self.root / "src").mkdir()
        source = self.root / "src/changed.cuh"
        source.write_text("// dirty and untracked content\n")
        archive = self.root / "sources.tar.gz"
        with patch.object(
            provenance.subprocess, "check_output", return_value=b"src/changed.cuh\0"
        ):
            checksum = provenance.snapshot_sources(self.root, archive)
        self.assertEqual(checksum, digest(archive))
        with tarfile.open(archive) as snapshot:
            self.assertEqual(snapshot.extractfile("src/changed.cuh").read(), source.read_bytes())

    def test_source_archive_from_copy_without_git(self):
        (self.root / "src").mkdir()
        (self.root / "src/engine.cuh").write_text("// copied source\n")
        cache = self.root / "tools/__pycache__"
        cache.mkdir(parents=True)
        (self.root / "tools/controller.py").write_text("# controller\n")
        (cache / "controller.pyc").write_bytes(b"temporary bytecode")
        (self.root / "CMakeLists.txt").write_text("# build configuration\n")
        archive = self.root / "sources-no-git.tar.gz"
        with patch.object(
            provenance.subprocess, "check_output",
            side_effect=provenance.subprocess.CalledProcessError(128, "git"),
        ):
            provenance.snapshot_sources(self.root, archive)
        with tarfile.open(archive) as snapshot:
            self.assertEqual(snapshot.getnames(), [
                "CMakeLists.txt", "src/engine.cuh", "tools/controller.py",
            ])

    def test_cli_is_read_only_and_does_not_need_build(self):
        args = ["checker", "--recipe", str(self.recipe_path),
                "--generation", str(self.generation_path),
                "--dataset", str(self.dataset), "--root", str(self.root)]
        before = (digest(self.recipe_path), digest(self.generation_path),
                  digest(self.dataset))
        with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(checker.main(), 0)
        self.assertEqual((digest(self.recipe_path), digest(self.generation_path),
                          digest(self.dataset)), before)


if __name__ == "__main__":
    unittest.main()
