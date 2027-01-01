"""A compact recipe per network; one shared preparation and training engine."""
from __future__ import annotations
from pathlib import Path

import numpy as np
import torch
import yaml

from learning.common.data.transforms import fit_standardization
from .data import prepare_dataset, split_dataset
from .engine import train_experiment
from learning.common.environment import environment
from learning.common.io import check_dataset_hash, recipe_snapshot, receipt_path, run_path, training_root
from .io import pricer_output_path, sha256, write_json, write_yaml
from .supervision import gradient_statistics

ARCHITECTURES = {'small': [64] * 3, 'medium': [128] * 4, 'large': [512] * 4}
LAMBDAS = (0.1, 1.0, 10.0)
TRAINING = dict(seed=4242, epochs=500, min_epochs=50, batch_size=1024,
    learning_rate=0.001, optimizer='adam', weight_decay=0., scheduler='plateau',
    lr_factor=0.5, lr_patience=10, min_learning_rate=1e-6,
    improvement_threshold=1e-4, early_stopping_patience=40,
    validation_interval=1, checkpoint_interval=10, deterministic=True,
    resident=True, device='cuda', evaluate_test=True)


def make_recipe(record, inputs, size, method, lam=0.):
    suffix = 'price' if method == 'price' else f'sobolev_lambda_{lam:g}'
    identity = f"{record['id']}_{size}_{lam:g}"
    logical = record['logical_path']
    dataset_rel = Path(*Path(logical).parts[1:]).with_suffix('')
    leaf = Path('catalog/fast_pricers') / dataset_rel / size / suffix
    output = Path('fast_pricers') / dataset_rel / size / suffix
    return dict(schema_version=1, kind='fast_pricer', id=identity,
        training=str(leaf / 'training.py'),
        dataset={'id': record['id'], 'path': logical},
        inputs=inputs,
        data=dict(max_rows=100000, split='model_groups', split_seed=20261023,
                  selection_seed=1729, core_model_count=900,
                  validation_fraction=0.1, test_fraction=0.1),
        network=dict(name='mlp', hidden_sizes=ARCHITECTURES[size], activation='silu'),
        objective=dict(method=method, **({'lambda': lam, 'gradient_weighting': 'train_rms',
                       'Rj_threshold': 0.04, 'cell_mask': False} if method == 'sobolev' else {})),
        training_options=dict(TRAINING),
        output={'model': str(output/f'fast_pricer_{identity}.pt'), 'metrics': str(output/'metrics.json')})


ENTRYPOINT = '''"""Train this network using the shared fast-pricing routine."""
from pathlib import Path
import sys

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "learning/fast_pricing").is_dir())
sys.path.insert(0, str(ROOT))
from learning.fast_pricing.train import recipe_main

if __name__ == "__main__":
    recipe_main(Path(__file__).with_name("recipe.yaml"))
'''


def configuration(recipe, prepared, selection):
    objective = recipe['objective']
    config = dict(network=recipe['network'], representation={'name': 'identity'},
                  training=dict(recipe['training_options']), method=objective['method'])
    terms = [{'name': 'value_mse', 'weight': 1.}]
    if objective['method'] == 'sobolev':
        if objective.get('cell_mask', False):
            raise ValueError('This campaign uses Rj only, including VG')
        transform = fit_standardization(prepared.features, prepared.values, selection.train_indices)
        names = [g.wrt_name for g in prepared.schema.gradients]
        indices = np.array([g.wrt_index for g in prepared.schema.gradients], dtype=np.int64)
        statistics = gradient_statistics(prepared.gradients, prepared.gradient_standard_errors,
            selection.train_indices, names, transform.normalized_gradient_scales(indices),
            threshold=objective['Rj_threshold'], closed_formula=prepared.manifest['closed_formula'])
        terms.append(dict(name='rms_gradient_mse', weight=objective['lambda'],
                          weights=statistics['squared_error_weights']))
        config['supervision'] = statistics
    elif objective['method'] != 'price':
        raise ValueError('Unknown training objective')
    config['loss'] = {'terms': terms}
    return config


def run_recipe(recipe_path: Path, root: Path, *, cache_root=None, prepared=None,
               output_root=None, resident=None, resume=False, snapshot=None):
    snapshot = recipe_snapshot(root, recipe_path, snapshot)
    output_root = training_root(root, 'fast_pricing', snapshot, output_root)
    recipe = yaml.safe_load(recipe_path.read_text())
    cache_root = training_root(root, 'fast_pricing', snapshot,
                               cache_root or root/'work/learning/fast_pricing/cache')
    if prepared is None:
        prepared = prepare_dataset(root, recipe['dataset']['path'], cache_root,
                                  row_limit=recipe['data']['max_rows'], snapshot=snapshot)
    if (prepared.schema.database_id != recipe['dataset']['id']
            or prepared.manifest['dataset'] != recipe['dataset']['path']):
        raise ValueError('Prepared dataset identity mismatch')
    check_dataset_hash(root, recipe['dataset']['path'], snapshot,
                       prepared.manifest['identity']['dataset_sha256'])
    receipt = receipt_path(output_root, recipe)
    if prepared.manifest['inputs'] != recipe['inputs']:
        raise ValueError('Input specification changed; update the recipe explicitly')
    selection = split_dataset(prepared, recipe['data'])
    config = configuration(recipe, prepared, selection)
    model_path = pricer_output_path(root, recipe['output']['model'], output_root=output_root)
    run_directory = run_path(output_root, recipe)
    result = train_experiment(prepared, selection, config, run_directory,
                              resident=resident, resume=resume)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    from learning.common.inference import export_model
    export_model(run_directory/'best_model.pt', model_path, recipe)
    metrics_path = pricer_output_path(root, recipe['output']['metrics'], output_root=output_root)
    write_json(metrics_path, dict(validation=result.manifest['metrics']['validation'],
        test=result.manifest['metrics']['test'], strata=result.manifest['metrics']['strata'],
        selection=selection.manifest(),
        initial_model_hash=result.manifest['initial_model_hash'],
        parameter_count=result.manifest['runtime']['parameter_count']))
    inputs = {'dataset': dict(path=recipe['dataset']['path'],
                             sha256=prepared.manifest['identity']['dataset_sha256'])}
    for role, path in prepared.manifest['mother_paths'].items():
        inputs[role] = dict(path=path, sha256=prepared.manifest['identity']['inputs'][role])
    generation = dict(schema_version=1, status='complete', inputs=inputs,
        output={name: dict(path=recipe['output'][name], sha256=sha256(path))
                for name,path in [('model',model_path),('metrics',metrics_path)]}, **environment())
    write_yaml(receipt, generation)
    return result
