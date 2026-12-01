"""Portable PyTorch models for the standalone DataCarlo notebooks."""
import json
from pathlib import Path
import tempfile
import zipfile

import torch


MODELS = dict(black_scholes='Black–Scholes', heston='Heston', heston_3_2='3/2 Heston',
              sabr='SABR', cev='CEV', cir='CIR', cir_plus_plus='CIR++', g2='G2', g2_plus_plus='G2++',
              hull_white='Hull–White (one factor)', ornstein_uhlenbeck='Ornstein–Uhlenbeck',
              rough_sabr='Rough SABR', rough_stein_stein='Rough Stein–Stein', schobel_zhu='Schöbel–Zhu',
              rough_heston='Rough Heston', rough_bergomi='Rough Bergomi', quadratic_rough_heston='Quadratic rough Heston',
              log_modulated_rough_bergomi='Log-modulated rough Bergomi', variance_gamma='Variance Gamma',
              normal_inverse_gaussian='Normal inverse Gaussian')
CURVES = dict(flat='Flat', nelson_siegel='Nelson–Siegel', svensson='Svensson')

def model_label(name):
    return MODELS.get(name, name.replace('_', ' ').capitalize())


def price_metadata(recipe):
    path = Path(recipe['dataset']['path']).parts
    equity = path[2] == 'equity'
    model = path[4] if equity else path[3]
    slug = path[-2]
    product = slug.removesuffix('touches') + 'touch' if slug.endswith('touches') else slug.removesuffix('s')
    product = product.replace('_', ' ').capitalize()
    features = recipe['inputs']['features']
    short = [name.split('.', 1)[1] for name in features]
    columns = []
    for name, field in zip(features, short):
        role = name.split('.')[0]
        key = role + '_' + field if short.count(field) > 1 else field
        if slug.endswith('swaptions') and field == 'strike':
            key = 'strike_spread'
        absolute = name in recipe['inputs'].get('absolute_contract_levels', [])
        description = 'Absolute ' + field.replace('_', ' ') + ' in spot units.' if absolute else field.replace('_', ' ').capitalize() + '.'
        columns.append(dict(key=key, group=role.capitalize(), description=description))
    info = dict(kind='Fast pricer', model=model_label(model), product=product,
                inputs=columns, features=features, output=product+' price in dataset units.')
    if not equity and path[-3] in CURVES:
        info['curve'] = CURVES[path[-3]]
    if recipe['objective']['method'] == 'sobolev':
        info.update(training='Prices and gradients', **{'lambda':recipe['objective']['lambda']})
    else:
        info['training'] = 'Prices only'
    return info


class TerminalSampler(torch.nn.Module):
    def __init__(self, saved):
        super().__init__()
        from learning.common.data.terminal_transforms import TerminalTransform
        from learning.gan.networks import build_generator
        schema = saved['tensor_schema']
        self.generator = build_generator(saved['generator'], condition_dimension=len(schema['conditioning_names']),
                                         observation_dimension=len(schema['observable_names']))
        self.generator.load_state_dict(saved['ema_generator_state_dict'])
        self.transform = TerminalTransform.from_dict(saved['transform'])

    def forward(self, conditions, noise):
        normalized = self.transform.normalize_conditions(conditions)
        return self.transform.denormalize_observations(self.generator(normalized, noise))


def is_portable(path):
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return any(name.endswith('/extra/metadata.json') for name in archive.namelist())


def export_model(source, destination, recipe):
    """Trace the best checkpoint and verify it after serialization before publication."""
    saved = torch.load(source, map_location='cpu', weights_only=True)
    if recipe['kind'] == 'fast_pricer':
        from learning.fast_pricing.predict import FastPricer
        model = FastPricer(source)
        metadata = price_metadata(recipe)
        if tuple(metadata['features']) != model.feature_names:
            raise ValueError('Recipe and checkpoint have different input coordinates')
        center = model.feature_mean.reshape(1, -1)
        args = (torch.cat((center, center + 0.1 * model.feature_scale)),)
        fixed = recipe['inputs'].get('fixed_inputs', {})
    else:
        model = TerminalSampler(saved).eval()
        schema = saved['tensor_schema']
        names = recipe['inputs']['conditions']
        if list(schema['conditioning_names']) != names:
            raise ValueError('Recipe and checkpoint have different conditioning coordinates')
        gen = model.generator
        if (gen.noise_distribution, gen.noise_minimum, gen.noise_maximum) != ('uniform', 0., 1.):
            raise ValueError('Unexpected generator noise distribution')
        output = {'spot':'Terminal spot','state':'Terminal short rate',
                  'state_x':'Terminal Gaussian factors X and Y'}[schema['observable_names'][0]]
        metadata = dict(kind='Conditional generator', model=model_label(recipe['model']), output=output,
                        inputs=[dict(key=n, description=n.replace('_', ' ').capitalize()+'.') for n in names],
                        noise=dict(dimension=gen.latent_dimension, distribution='Independent uniforms on [0, 1)'),
                        training=output+' simulations')
        center = torch.tensor(saved['transform']['condition_mean'], dtype=torch.float32).reshape(1, -1)
        args = (center.expand(2, -1), torch.rand(2, gen.latent_dimension,
                                                     generator=torch.Generator().manual_seed(53)))
        fixed = recipe['inputs']['fixed']
    state = {k:saved[k] for k in ('transform','tensor_schema','input_policy') if k in saved}
    metadata.update(version=1, network=recipe['network'], dataset=recipe['dataset']['id'],
                    fixed=', '.join(f'{key} = {value}' for key,value in fixed.items()) or 'No fixed input parameters.')
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp, torch.inference_mode():
        path = Path(temp)/'model.pt'
        module = torch.jit.trace(model.eval(), args, check_trace=False)
        torch.jit.save(module, str(path), _extra_files={'metadata.json':json.dumps(metadata, ensure_ascii=False),
                                                   'coordinates.json':json.dumps(state)})
        files = {'metadata.json':''}
        check = torch.jit.load(str(path), map_location='cpu', _extra_files=files)
        if json.loads(files['metadata.json']) != metadata:
            raise ValueError('Inconsistent saved model metadata')
        for example in (args, tuple(x[:1] for x in args)):
            expected = model(*example)
            if not torch.isfinite(expected).all() or not torch.equal(check(*example), expected):
                raise ValueError('Saved predictions differ from the original checkpoint')
        path.replace(destination)
