"""Create compact training leaves for single-asset pricing datasets."""
from pathlib import Path
import argparse
from .data import inspect_dataset, input_specification
from .io import repository_root, write_json, write_yaml
from .recipes import ARCHITECTURES, LAMBDAS, ENTRYPOINT, make_recipe


LOW_LAMBDAS = (0.0001, 0.0003, 0.001)
RATE_LAMBDAS = {
    'caplets': (0.1, 1., 10.), 'floorlets': (0.1, 1., 10.),
    'european_payer_swaptions': (0.01, 0.1, 1.), 'european_receiver_swaptions': (0.01, 0.1, 1.),
    'bermudan_payer_swaptions': (0.001, 0.01, 1.), 'bermudan_receiver_swaptions': (0.001, 0.01, 1.),
    'zero_coupon_bond_calls': (0.01, 0.1, 1.), 'zero_coupon_bond_puts': (0.01, 0.1, 1.),
    'zero_coupon_bond_up_and_out_calls': (0.0001, 0.001, 0.01),
}


def sobolev_weights(model: str, product: str, asset_class: str, *,
                    curve_family=None, exercise_replay=None):
    """Defaults for new grids. Existing training recipes retain their recorded weights."""
    if asset_class == 'fixed_income':
        if (model == 'cir_plus_plus' and product == 'bermudan_receiver_swaptions'
                and curve_family == 'Flat' and exercise_replay == 'frozen_regression_policy'):
            return LOW_LAMBDAS
        return RATE_LAMBDAS[product]
    if product in ('american_calls', 'american_puts'):
        return (0.01, 0.1, 1.)
    if model == 'variance_gamma':
        if product == 'asset_or_nothing_puts':
            return LOW_LAMBDAS
        if product in ('digital_calls', 'digital_puts', 'asset_or_nothing_calls'):
            return (0.001, 0.01, 0.1)
    return LAMBDAS


def add_dataset(root: Path, logical_path: str):
    context = inspect_dataset(root, logical_path, snapshot='unpublished')
    record = dict(id=context['header']['database_id'], logical_path=logical_path,
                  model=context['model'], kind=context['kind'], product=context['product'],
                  rows=context['header']['row_count'], recipes=[])
    inputs = input_specification(context)
    variants = [('price', 0.)]
    if record['kind'] == 'price_gradients':
        grid = sobolev_weights(
            record['model'], record['product'], Path(logical_path).parts[1],
            curve_family=context['header'].get('curve_family'),
            exercise_replay=context['recipe'].get('exercise_replay'),
        )
        variants += [('sobolev', value) for value in grid]
    for size in ARCHITECTURES:
        for method, value in variants:
            recipe = make_recipe(record, inputs, size, method, value)
            leaf = root/'catalog_unpublished'/Path(recipe['training']).relative_to('catalog').parent
            leaf.mkdir(parents=True, exist_ok=True)
            # Updating a completed training recipe must be an explicit operation.
            if (leaf/'generation.yaml').exists():
                import yaml
                if yaml.safe_load((leaf/'recipe.yaml').read_text()) != recipe:
                    raise ValueError('Completed training leaf differs: ' + str(leaf))
            else:
                (leaf/'training.py').write_text(ENTRYPOINT)
                write_yaml(leaf/'recipe.yaml', recipe)
            record['recipes'].append(str((leaf/'recipe.yaml').relative_to(root)))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', help='Logical paths under datasets/equity/ or datasets/fixed_income/')
    parser.add_argument('--root', type=Path, default=repository_root(Path(__file__)))
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    if args.manifest.resolve().is_relative_to((args.root / 'catalog').resolve()):
        parser.error('Choose a manifest outside the public catalogue')
    records = [add_dataset(args.root, name) for name in args.datasets]
    write_json(args.manifest, dict(schema_version=1, datasets=records))


if __name__ == '__main__':
    main()
