"""Catalogue relocation, shared entry points and local model publication paths."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from learning.fast_pricing.io import pricer_output_path, sha256
from learning.fast_pricing.recipes import ENTRYPOINT, make_recipe, run_recipe
from tools.datasets.metadata_schemas import catalogue_documents

ROOT = Path(__file__).resolve().parents[2]


def test_catalogue_reproduces_all_network_recipes():
    manifest = json.loads((ROOT/'catalog/fast_pricers/manifest.json').read_text())
    paths = set()
    for record in manifest['datasets']:
        assert record['recipes']
        for relative in record['recipes']:
            assert relative.startswith('catalog/fast_pricers/')
            assert relative not in paths
            paths.add(relative)
            path = ROOT/relative
            recipe = yaml.safe_load(path.read_text())
            size = path.parent.parent.name
            objective = recipe['objective']
            assert recipe == make_recipe(record, recipe['inputs'], size,
                                         objective['method'], objective.get('lambda', 0.))
            assert ROOT/recipe['training'] == path.with_name('training.py')
            assert path.with_name('training.py').read_text() == ENTRYPOINT
    assert paths == {str(p.relative_to(ROOT)) for p in
                     (ROOT/'catalog/fast_pricers').rglob('recipe.yaml')}
    assert not (ROOT/'learning/fast_pricing/catalog').exists()


def test_dataset_metadata_scan_keeps_its_own_scope():
    documents = list(catalogue_documents(ROOT))
    assert documents
    assert not any('fast_pricers' in p.relative_to(ROOT/'catalog').parts for _, p in documents)


def test_catalogue_entrypoint_works_outside_repository(tmp_path):
    leaf = next((ROOT/'catalog/fast_pricers').rglob('training.py'))
    result = subprocess.run([sys.executable, str(leaf), '--help'], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert '--output-root' in result.stdout


@pytest.mark.parametrize('folder, model, curve', [
    ('equity/rough/rough_sabr/european_calls', 'Rough SABR', None),
    ('fixed_income/cir/caplets', 'CIR', None),
    ('fixed_income/hull_white/flat/bermudan_payer_swaptions', 'Hull–White (one factor)', 'Flat'),
    ('fixed_income/g2_plus_plus/nelson_siegel/floorlets', 'G2++', 'Nelson–Siegel'),
    ('fixed_income/cir_plus_plus/svensson/zero_coupon_bond_calls', 'CIR++', 'Svensson'),
])
def test_price_metadata_identifies_model_and_optional_curve(folder, model, curve):
    from learning.common.inference import price_metadata

    record = dict(id='test', logical_path=f'datasets/{folder}/test.json')
    recipe = make_recipe(record, {'features': ['product.strike']}, 'medium', 'sobolev', 0.1)
    info = price_metadata(recipe)
    assert info['model'] == model
    assert info.get('curve') == curve
    assert info['lambda'] == 0.1


@pytest.mark.parametrize('isolated', [False, True])
def test_recipe_exports_model_and_receipt_to_selected_destination(tmp_path, isolated):
    record = dict(id='test', logical_path='datasets/equity/markovian/heston/prices/european_calls/test.json')
    inputs = {'features':['product.strike']}
    recipe = make_recipe(record, inputs, 'small', 'price')
    path = tmp_path/Path(recipe['training']).with_name('recipe.yaml')
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(recipe))
    path.with_name('generation.yaml').write_text('status: complete')
    prepared = SimpleNamespace(schema=SimpleNamespace(database_id='test'),
        manifest=dict(dataset=record['logical_path'], inputs=inputs,
                      identity={'dataset_sha256': 'a'*64}, mother_paths={}))
    selection = SimpleNamespace(manifest=lambda: {'train': 8, 'validation': 1, 'test': 1})
    output_root = tmp_path/'isolated' if isolated else None
    run_root = output_root if isolated else tmp_path/'work/learning/fast_pricing/published'

    def train(_prepared, _selection, _config, run_directory, **kwargs):
        assert run_directory == run_root/'runs'/recipe['id']
        run_directory.mkdir(parents=True)
        import torch
        from learning.common.networks import build_network
        network = build_network(recipe['network'], input_dimension=1, output_dimension=1)
        torch.save(dict(model_state_dict=network.state_dict(), network=recipe['network'],
                        tensor_schema={'feature_names':inputs['features']}, representation={'name':'identity'},
                        transform={'feature_mean':[1.], 'feature_scale':[1.], 'value_mean':[0.], 'value_scale':[1.]},
                        input_policy=inputs), run_directory/'best_model.pt')
        return SimpleNamespace(manifest=dict(metrics=dict(validation={}, test={}, strata={}),
                               initial_model_hash='initial', runtime={'parameter_count': 1}))

    with patch('learning.fast_pricing.recipes.split_dataset', return_value=selection), \
         patch('learning.fast_pricing.recipes.configuration', return_value={}), \
         patch('learning.fast_pricing.recipes.train_experiment', side_effect=train), \
         patch('learning.fast_pricing.recipes.environment', return_value={'hardware': {}, 'software': {}}):
        run_recipe(path, tmp_path, prepared=prepared, output_root=output_root)

    assert path.with_name('generation.yaml').read_text() == 'status: complete'
    receipt = yaml.safe_load((run_root/recipe['training']).with_name('generation.yaml').read_text())
    for name, logical in recipe['output'].items():
        physical = pricer_output_path(tmp_path, logical, output_root=output_root)
        assert physical.is_file()
        assert receipt['output'][name] == {'path': logical, 'sha256': sha256(physical)}
        if not isolated:
            assert physical.is_relative_to(run_root/'fast_pricers')
    model = pricer_output_path(tmp_path, recipe['output']['model'], output_root=output_root)
    import torch
    from learning.fast_pricing.predict import FastPricer
    files = {'metadata.json':''}
    portable = torch.jit.load(str(model), _extra_files=files)
    info = json.loads(files['metadata.json'])
    assert info['model'] == 'Heston' and info['product'] == 'European call'
    assert 'curve' not in info
    example = torch.tensor([[0.5], [1.25]], requires_grad=True)
    expected = FastPricer(run_root/'runs'/recipe['id']/'best_model.pt')(example)
    assert torch.equal(portable(example), expected) and torch.equal(FastPricer(model)(example), expected)
    expected_grad, = torch.autograd.grad(expected.sum(), example)
    actual_grad, = torch.autograd.grad(portable(example).sum(), example)
    torch.testing.assert_close(actual_grad, expected_grad)
    assert receipt['inputs']['dataset']['sha256'] == 'a'*64
    assert not (tmp_path/'fast_pricers/published').exists()


def test_model_output_requires_logical_collection_path(tmp_path):
    for bad in ('../outside.pt', '/tmp/outside.pt', 'datasets/test.json', 'fast_pricers'):
        with pytest.raises(ValueError):
            pricer_output_path(tmp_path, bad)


def test_snapshot_keeps_same_name_revisions_separate(tmp_path):
    from learning.common.io import dataset_leaf, recipe_snapshot, check_dataset_hash
    from learning.fast_pricing.io import dataset_path

    logical = 'datasets/equity/rough/rough_heston/european_calls/a.json'
    for state, folder, data in [('published', 'catalog', 'old'), ('unpublished', 'catalog_unpublished', 'new')]:
        file = tmp_path / 'datasets' / state / Path(logical).relative_to('datasets')
        file.parent.mkdir(parents=True)
        file.write_text(data)
        leaf = tmp_path / folder / Path(logical).relative_to('datasets').with_suffix('')
        leaf.mkdir(parents=True)
        (leaf / 'recipe.yaml').write_text('{}')
        receipt = {'output': {'path': logical, 'sha256': sha256(file)}}
        (leaf / 'generation.yaml').write_text(yaml.safe_dump(receipt))
    for state, folder, data in [('published', 'catalog', 'old'), ('unpublished', 'catalog_unpublished', 'new')]:
        path = tmp_path / folder / 'fast_pricers/test/recipe.yaml'
        assert recipe_snapshot(tmp_path, path) == state
        assert dataset_leaf(tmp_path, logical, state).is_relative_to(tmp_path / folder)
        source = dataset_path(tmp_path, logical, snapshot=state)
        assert source.read_text() == data
        check_dataset_hash(tmp_path, logical, state, sha256(source))
    with pytest.raises(ValueError, match='Dataset differs'):
        check_dataset_hash(tmp_path, logical, 'unpublished', sha256(dataset_path(tmp_path, logical)))
    source.unlink()
    assert dataset_path(tmp_path, logical, snapshot='unpublished').read_text() == 'old'
    assert dataset_leaf(tmp_path, logical, 'unpublished').is_relative_to(tmp_path / 'catalog')


@pytest.mark.parametrize('name', ['.', 'GANS', 'catalog', 'catalog_unpublished/fast_pricers',
                                  'datasets/published', 'fast_pricers/unpublished'])
def test_protected_training_roots(tmp_path, name):
    from learning.common.io import training_root
    with pytest.raises(ValueError, match='separate'):
        training_root(tmp_path, 'gan', 'published', tmp_path / name)


def test_small_rate_weights_require_the_flat_cir_receiver_and_frozen_policy():
    from learning.fast_pricing.catalogue import sobolev_weights

    case = dict(model='cir_plus_plus', product='bermudan_receiver_swaptions',
                asset_class='fixed_income', curve_family='Flat',
                exercise_replay='frozen_regression_policy')
    assert sobolev_weights(**case) == (.0001, .0003, .001)
    for other in (
        dict(product='bermudan_payer_swaptions'), dict(model='hull_white'),
        dict(curve_family='Nelson-Siegel'), dict(curve_family='Svensson'),
        dict(exercise_replay='frozen_exercise_time'), dict(exercise_replay=None),
        dict(curve_family=None),
    ):
        assert sobolev_weights(**(case | other)) == (.001, .01, 1.)


@pytest.mark.parametrize('replay, weights', [
    ('frozen_regression_policy', {0., .0001, .0003, .001}),
    ('frozen_exercise_time', {0., .001, .01, 1.}),
])
def test_catalogue_reads_curve_and_replay_when_building_all_sizes(tmp_path, replay, weights):
    from learning.fast_pricing import catalogue

    product = 'bermudan_receiver_swaptions'
    path = f'datasets/fixed_income/cir_plus_plus/flat/{product}/test.json'
    context = dict(header=dict(database_id='test', row_count=100, curve_family='Flat'),
                   recipe=dict(exercise_replay=replay), model='cir_plus_plus',
                   product=product, kind='price_gradients')
    with patch.object(catalogue, 'inspect_dataset', return_value=context), \
         patch.object(catalogue, 'input_specification', return_value={'features': ['curve.rate']}):
        record = catalogue.add_dataset(tmp_path, path)
    assert len(record['recipes']) == 12
    expected = {f'test_{size}_{w:g}' for size in ('small', 'medium', 'large') for w in weights}
    assert {yaml.safe_load((tmp_path / p).read_text())['id'] for p in record['recipes']} == expected


def test_new_variance_gamma_weights_are_limited_to_four_products():
    from learning.fast_pricing.catalogue import sobolev_weights

    assert sobolev_weights('variance_gamma', 'asset_or_nothing_puts', 'equity') == (.0001, .0003, .001)
    assert tuple(sobolev_weights('heston', 'asset_or_nothing_puts', 'equity')) == (.1, 1., 10.)
    for product in ('digital_calls', 'digital_puts', 'asset_or_nothing_calls'):
        assert tuple(sobolev_weights('variance_gamma', product, 'equity')) == (.001, .01, .1)
        assert tuple(sobolev_weights('heston', product, 'equity')) == (.1, 1., 10.)
    assert tuple(sobolev_weights('variance_gamma', 'american_puts', 'equity')) == (.01, .1, 1.)
    assert tuple(sobolev_weights('variance_gamma', 'european_calls', 'equity')) == (.1, 1., 10.)


def test_resume_checks_exported_receipt_and_model(tmp_path):
    from learning.fast_pricing.run_catalog import completed
    from learning.common.io import receipt_path, run_path, write_json, write_yaml
    recipe = dict(id='test', training='catalog/fast_pricers/test/training.py',
                  output={'model':'fast_pricers/test/model.pt'})
    source = tmp_path / 'catalog/fast_pricers/test/recipe.yaml'
    write_yaml(source, recipe)
    write_yaml(source.with_name('generation.yaml'), {'status': 'complete'})
    base = tmp_path / 'output'
    output = recipe['output']['model']
    model = base / output
    model.parent.mkdir(parents=True)
    model.write_bytes(b'network')
    receipt = receipt_path(base, recipe)
    write_yaml(receipt, {'status': 'complete'})
    write_json(run_path(base, recipe) / 'published.json',
               dict(recipe_sha256=sha256(source), dataset_fingerprint='v2',
                    receipt_sha256=sha256(receipt), outputs={output:sha256(model)}))
    assert completed(source, base, 'v2')
    assert not completed(source, base, 'v1')
    receipt.write_text('status: invalid')
    assert not completed(source, base, 'v2')
