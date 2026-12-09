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
