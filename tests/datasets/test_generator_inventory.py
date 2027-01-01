"""Cross-check catalogue leaves, configured targets and numerical replay settings."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from tools.datasets.generator_inventory import basket_models, generators, numerical_profile


ROOT = Path(__file__).resolve().parents[2]


class GeneratorInventoryTest(unittest.TestCase):
    def test_registered_targets(self):
        specs = list(generators(ROOT))
        self.assertEqual(len(specs), len({s.cmake_target for s in specs}))
        # CTest supplies the actual build tree. Plain Python runs still audit the leaves.
        if "AI_FACTORY_BUILD_DIR" not in os.environ:
            return
        build = Path(os.environ["AI_FACTORY_BUILD_DIR"])
        enabled = (build / "generators.txt").read_text().splitlines()
        cache = (build / "CMakeCache.txt").read_text().splitlines()
        with_fft = any(s.startswith("AI_FACTORY_MATHDX_ROOT:") and s.split("=", 1)[1] for s in cache)
        expected = set()
        for spec in specs:
            if not with_fft:
                source = spec.generator_path
                if source.startswith("catalog/multi_asset/"):
                    continue
                if source.startswith(("catalog/equity/rough/", "catalog/samples/equity/rough/")):
                    if not any(f"/{model}/" in source for model in ("rough_heston", "quadratic_rough_heston")):
                        continue
            expected.add(spec.cmake_target)
        self.assertEqual(sorted(expected), enabled)

    def test_new_series_needs_no_target_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = root / "catalog"
            entries = []
            for series in ("01", "05"):
                name = f"quadratic_rough_heston_european_calls_{series}"
                source = f"equity/rough/quadratic_rough_heston/european_calls/{name}"
                leaf = catalog / source
                leaf.mkdir(parents=True)
                (leaf / "generator.cpp").touch()
                (leaf / "recipe.yaml").touch()
                entries.append(dict(id=name, source=source, output=f"datasets/{source}.json",
                                    kind="price_gradients", rowCount=100000, catalogPath=f"catalog/{source}"))
            manifest = catalog / "manifest.json"
            manifest.write_text(json.dumps(dict(count=2, datasets=entries)))
            self.assertEqual([s.cmake_target for s in generators(root)],
                             ["generate_" + r["id"] for r in entries])
            for rows in (entries[:1], entries * 2):
                manifest.write_text(json.dumps(dict(count=len(rows), datasets=rows)))
                with self.assertRaises(ValueError):
                    list(generators(root))

    def test_mask_is_bound_to_retained_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            leaf = Path(tmp)
            mask = leaf / "numerical_rows.hpp"
            mask.write_bytes(b"frozen rows")
            recipe = {"candidate_row_count": 100000, "numerical_profile": {
                "primary": "legacy", "secondary": "gamma", "total_rows": 98500,
                "selected_rows": 19, "mask_sha256": hashlib.sha256(mask.read_bytes()).hexdigest()}}
            self.assertEqual(numerical_profile(leaf, recipe, 98500), ("legacy", "gamma"))
            with self.assertRaises(ValueError):
                numerical_profile(leaf, recipe, 100000)
            with self.assertRaises(ValueError):
                numerical_profile(leaf, {}, 98500)
            mask.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                numerical_profile(leaf, recipe, 98500)
            with self.assertRaises(ValueError):
                numerical_profile(leaf, {"numerical_profile": {"primary": "unknown"}}, 98500)

    def test_basket_uses_the_discount_model_from_the_recipe(self):
        inputs = {f"model_{i}": f"equity/kou/factor_parameters/slot{i}.json" for i in range(5)}
        inputs["rate_model"] = "fixed_income/g2/factor_parameters/rate.json"
        self.assertEqual(basket_models({"inputs": inputs}), ["kou"] * 5 + ["g2"])
