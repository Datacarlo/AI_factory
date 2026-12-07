"""Build standalone tutorial introductions from the model, product and curve READMEs."""
from functools import lru_cache
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
GITHUB = 'https://github.com/Datacarlo/AI_factory/blob/main/'
HEADING = '## Model dynamics'


@lru_cache(maxsize=None)
def read(path):
    return (ROOT / path).read_text(encoding='utf-8')


def section(text, start, end):
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f'Expected one section delimited by {start} and {end}')
    return text.split(start, 1)[1].split(end, 1)[0].strip()


def table(text):
    match = re.search(r'^\|[^\n]*\n(?:\|[^\n]*(?:\n|$))+', text, re.M)
    if not match:
        raise ValueError('Missing parameter table')
    return match[0].strip()


def markdown(text, path):
    # Jupyter uses dollar delimiters. Preserve the TeX between them verbatim.
    text = re.sub(
        r'(?ms)^```math\n(.*?)\n```[ \t]*$', lambda m: '$$\n' + m[1] + '\n$$', text)
    text = re.sub(r'\$`([^`]+)`\$', lambda m: '$' + m[1] + '$', text)

    def link(match):
        target = (ROOT / path.parent / match[1]).resolve().relative_to(ROOT)
        return '](' + GITHUB + target.as_posix() + ')'

    return re.sub(r'\]\(((?![a-z]+:|#)[^ )]+)\)', link, text)


def product_family(name):
    if name.endswith('_swaptions'):
        return name.split('_')[0] + '_swaption'
    if name in ('caplets', 'floorlets'):
        return 'rate_option'
    if name == 'zero_coupon_bond_up_and_out_calls':
        return 'zero_coupon_bond_up_and_out'
    if name.endswith(('_calls', '_puts')):
        return name.rsplit('_', 1)[0] + '_option'
    return name.removesuffix('es') if name.endswith('touches') else name.removesuffix('s')


def introduction(path):
    parts = Path(path).parts
    gan = 'GANS' in parts
    start = parts.index('equity') if 'equity' in parts else parts.index('fixed_income')
    model_end = start + (3 if parts[start] == 'equity' else 2)
    model = Path('src/model', *parts[start:model_end], 'README.md')
    doc = read(model)
    dynamics = section(doc, '<!-- model-dynamics -->', '<!-- /model-dynamics -->')
    blocks = [HEADING, markdown(dynamics, model), markdown(table(doc), model)]
    if not gan and len(parts[model_end:-2]) == 1:
        curve = Path('src/curve', parts[model_end], 'README.md')
        doc = read(curve)
        curve_math = re.findall(r'(?ms)^```math\n.*?\n```$', doc)
        blocks.extend(['## Initial curve', markdown('\n\n'.join(curve_math), curve), markdown(table(doc), curve)])
    if gan:
        output = ('terminal spot $S_T$' if parts[start] == 'equity' else
                  'terminal factors $(x_T,y_T)$' if model.parent.name == 'g2' else 'terminal short rate $r_T$')
        blocks.extend(['## Terminal observable', f'The generator samples the {output}. The conditioning input `T` is maturity in years (252 business days per year).'])
    else:
        name = parts[-2]
        product = Path('src/product', product_family(name), 'README.md')
        doc = read(product)
        definition, parameters = doc.split('## Dataset parameters', 1)
        summary = definition.split('\n\n')[1].strip()
        family = product.parent.name
        if name.endswith(('_calls', '_puts')) and family != 'zero_coupon_bond_up_and_out':
            side = '+1' if name.endswith('_calls') else '-1'
            summary += f' Here $s={side}$.'
        elif name.endswith('_swaptions') or name in ('caplets', 'floorlets'):
            side = '+1' if 'payer' in name or name == 'caplets' else '-1'
            summary += f' Here $e={side}$.'
        equations = re.findall(r'(?ms)^```math\n.*?\n```$', definition)
        if not equations:
            raise ValueError(f'Missing payoff formula in {product}')
        if model.parent.name in ('cev', 'sabr', 'rough_sabr'):
            # These networks take spot as an input and use absolute spot-linked levels.
            quoted = re.search(r'When spot is a network input, pass (.*?) in absolute spot units', parameters)
            if quoted:
                summary += f' Pass {quoted[1]} in absolute spot units.'
            if 'autocall' in family:
                summary += ' Set `reference_spot` to the spot fixed at issue.'
        blocks.extend(['## Contract payoff', markdown(summary, product),
                       markdown('\n\n'.join(equations), product), markdown(table(parameters), product)])
    return '\n\n'.join(blocks)


def update_intro(text, path):
    return text.split('\n\n' + HEADING, 1)[0].rstrip() + '\n\n' + introduction(path)
