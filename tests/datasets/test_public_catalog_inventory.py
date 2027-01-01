"""Small structural checks for the public catalogue."""

import json
from pathlib import Path
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[2]


class PublicCatalogInventoryTest(unittest.TestCase):
    def test_manifest_entries_point_to_generators_and_recipes(self):
        manifest = json.loads((ROOT / "catalog/manifest.json").read_text())
        rows = manifest["datasets"]
        self.assertEqual(len(rows), manifest["count"])
        self.assertEqual(len({row["source"] for row in rows}), len(rows))
        for row in rows:
            with self.subTest(source=row["source"]):
                leaf = ROOT / row["catalogPath"]
                generator = leaf / "generator.cpp"
                recipe_path = leaf / "recipe.yaml"
                self.assertTrue(generator.is_file())
                self.assertTrue(recipe_path.is_file())
                recipe = yaml.safe_load(recipe_path.read_text())
                self.assertEqual(recipe["generator"], generator.relative_to(ROOT).as_posix())
                self.assertEqual(recipe["output"]["path"], row["output"])

    def test_single_generator_covers_public_recipes_and_all_parent_paths(self):
        from tools.run_generator import SPECS, OUTPUT_SPECS, PARAMETER_KINDS, recipe_for
        manifest = json.loads((ROOT / "catalog/manifest.json").read_text())
        for row in manifest["datasets"]:
            spec = OUTPUT_SPECS[row["output"]]
            self.assertEqual(spec.generator_path, row["catalogPath"] + "/generator.cpp")
            self.assertEqual(SPECS[spec.cmake_target], spec)
            recipe = recipe_for(spec)
            self.assertEqual(recipe["kind"], spec.dataset_kind)
            for parent in recipe.get("inputs", {}).values():
                self.assertIn(OUTPUT_SPECS[parent].dataset_kind, PARAMETER_KINDS)

    def test_shard_provenance_is_bound_to_the_source_receipt(self):
        from tools.datasets.dataset_provenance import generation_inputs
        for path in (ROOT / 'catalog/parameters/product').glob('*/*_shard*/recipe.yaml'):
            recipe = yaml.safe_load(path.read_text())
            receipt = yaml.safe_load(path.with_name('generation.yaml').read_text())
            parent = generation_inputs(recipe, receipt)['source_product']
            source = Path(recipe['inputs']['source_product']).relative_to('datasets')
            full = ROOT / 'catalog' / source.with_suffix('') / 'generation.yaml'
            self.assertEqual(parent, yaml.safe_load(full.read_text())['output'])
            self.assertEqual(recipe['selection']['source_sha256'], parent['sha256'])

    def test_publish_checks_the_parent_outside_the_run_directory(self):
        import shutil
        import sys
        import tempfile
        from unittest.mock import patch
        from tools import run_generator as runner

        target = "generate_european_options_01_shard00"
        spec = runner.SPECS[target]
        source = runner.recipe_for(spec)["inputs"]["source_product"]

        def finish_run(spec, recipe, stage, *args):
            output = stage / spec.dataset_path
            output.parent.mkdir(parents=True)
            output.write_text("{}")
            receipt = stage / spec.generation_yaml_path
            receipt.write_text("{}")
            return receipt

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copyfile(ROOT / "CMakePresets.json", root / "CMakePresets.json")
            (root / "CMakeCache.txt").touch()
            recipe = root / spec.recipe_yaml_path
            recipe.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / spec.recipe_yaml_path, recipe)
            args = ["run_generator.py", "local-sm89", target, "--build-dir", tmp, "--publish"]
            with patch.object(runner, "ROOT", root), patch.object(sys, "argv", args), \
                    patch.object(runner, "ensure_input"), patch.object(runner, "build_target"), \
                    patch.object(runner, "run_binary"), patch.object(runner, "enrich_receipt", finish_run), \
                    patch.object(runner, "publish_pair") as publish:
                with self.assertRaisesRegex(ValueError, "only in the staged run"):
                    runner.main()
                publish.assert_not_called()
                parent = root / "datasets/published" / Path(source).relative_to("datasets")
                parent.parent.mkdir(parents=True)
                parent.touch()
                self.assertEqual(runner.main(), 0)
                publish.assert_called_once()

    def test_missing_shard_builds_its_parent_first(self):
        import tempfile
        from unittest.mock import patch
        from tools import run_generator as runner
        shard = 'datasets/parameters/product/european_option/european_options_01_shard00.json'
        targets = []

        def run(build, target, stage, gpu):
            targets.append(target)
            destination = stage / runner.SPECS[target].dataset_path
            destination.parent.mkdir(exist_ok=True, parents=True)
            destination.write_text('{}')
            return 0.

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            original = runner.input_path
            def isolated(path):
                return directory / path if path.startswith('datasets/') else original(path)
            with patch.object(runner, 'input_path', side_effect=isolated), \
                 patch.object(runner, 'build_target'), patch.object(runner, 'run_binary', side_effect=run), \
                 patch.object(runner, 'enrich_receipt'):
                runner.ensure_input(shard, directory, directory, None)
                runner.ensure_input(shard, directory, directory, None)
        self.assertEqual(targets, ['generate_european_options_01', 'generate_european_options_01_shard00'])

    def test_public_pricing_names(self):
        from tools.datasets.pricing_names import registered_names
        names = registered_names()
        self.assertEqual(len(names), len(set(names.values())))
        self.assertTrue(all("__" not in name for name in names.values()))
        self.assertEqual(names["bates_01__down_and_in_puts_01__01_cartesian_shard00_price_gradient"],
                         "bates_down_and_in_puts_01")
        for row in json.loads((ROOT / "catalog/manifest.json").read_text())["datasets"]:
            if row["kind"] in {"prices", "price_gradients"}:
                self.assertEqual(row["id"], Path(row["output"]).stem)
                self.assertEqual(row["id"], Path(row["catalogPath"]).name)
                self.assertRegex(row["id"], r"^[a-z0-9_]+_[0-9]{2,}$")

    def test_public_samples_are_iid_only(self):
        manifest = json.loads((ROOT / "catalog/manifest.json").read_text())
        samples = [row for row in manifest['datasets'] if row['kind'] == 'samples']
        self.assertTrue(samples)
        self.assertEqual(len(samples), len({row["id"] for row in samples}))
        for row in samples:
            recipe = yaml.safe_load((ROOT / row['catalogPath'] / 'recipe.yaml').read_text())
            self.assertEqual(recipe['shape']['paths_per_parameter'], 1)
            self.assertEqual(recipe['shape']['parameter_count'], 3_000_000)
            expected = recipe['model'] + '_samples_01'
            self.assertEqual(row['id'], expected)
            self.assertEqual(recipe['dataset_id'], expected)
            self.assertEqual(Path(row['output']).stem, expected)

    def test_bermudan_gradients_declare_their_replay_variant(self):
        manifest = json.loads((ROOT / "catalog/manifest.json").read_text())
        for row in manifest["datasets"]:
            if (row["kind"] == "price_gradients"
                    and "/fixed_income/" in row["source"]
                    and "/bermudan_" in row["source"]):
                with self.subTest(source=row["source"]):
                    recipe = yaml.safe_load(
                        (ROOT / row["catalogPath"] / "recipe.yaml").read_text()
                    )
                    strategy = recipe["exercise_replay"]
                    self.assertIn(strategy, {"frozen_exercise_time", "frozen_regression_policy"})
                    self.assertEqual(recipe["dataset_id"], Path(row["output"]).stem)
                    generator = ROOT / row["catalogPath"] / "generator.cpp"
                    self.assertIn("ExerciseReplayStrategy::" + strategy, generator.read_text())

    def test_pricing_quotes_match_their_product_recipe(self):
        from tools.codegen.pricing_bindings.product_quote import quote_convention

        for path in (*(ROOT / "catalog/equity").rglob("recipe.yaml"),
                     *(ROOT / "catalog/fixed_income").rglob("recipe.yaml")):
            recipe = yaml.safe_load(path.read_text())
            if recipe.get("kind") not in {"prices", "price_gradients"}:
                continue
            with self.subTest(recipe=str(path.relative_to(ROOT))):
                self.assertEqual(recipe["quote_convention"],
                                 quote_convention(recipe["inputs"]["product"]))
                self.assertNotIn("source_price_recipe", recipe.get("sensitivity", {}))

    def test_fixed_income_prices_request_no_bumps(self):
        for generator in (ROOT / "catalog/fixed_income").rglob("generator.cpp"):
            if "prices" not in generator.parts:
                continue
            with self.subTest(generator=str(generator.relative_to(ROOT))):
                source = generator.read_text()
                self.assertNotIn("pg::BumpScale::", source)
                recipe = yaml.safe_load(generator.with_name("recipe.yaml").read_text())
                self.assertNotIn("sensitivity", recipe)
                self.assertNotIn("internal_sensitivity_plan", recipe)
                self.assertNotIn("exercise_replay", recipe)


if __name__ == "__main__":
    unittest.main()
