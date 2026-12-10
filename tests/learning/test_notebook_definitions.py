"""Public tutorials embed the same equations as the source documentation."""
import json
from pathlib import Path

import pytest

from tools.notebooks.definitions import ROOT, introduction, update_intro


@pytest.mark.parametrize(('public', 'logical'), [
    ('fast_pricing/heston_european_calls.ipynb',
     'fast_pricers/equity/markovian/heston/european_calls/heston_european_calls.ipynb'),
    ('gan/gan_heston.ipynb', 'GANS/equity/markovian/heston/gan_heston.ipynb'),
])
def test_public_tutorial_matches_readmes(public, logical):
    cells = json.loads((ROOT / 'learning' / public).read_text())['cells']
    opening = ''.join(cells[0]['source'])
    assert opening == update_intro(opening, Path(logical))
    assert '```math' not in opening and '$`' not in opening
    targets = cells[1]
    assert targets['cell_type'] == 'markdown'
    if public.startswith('fast_pricing/'):
        assert '## Sensitivities used in Sobolev training' in ''.join(targets['source'])
        assert '- `strike`' in ''.join(targets['source']).splitlines()
    else:
        assert 'learns from terminal samples' in ''.join(targets['source'])
    describe = ''.join(cells[2]['source'])
    assert 'Inputs in tensor order:' in describe
    assert "column['description']" not in describe and 'column.get("group")' not in describe


def test_curve_and_payoff_are_distinct():
    text = introduction('fast_pricers/fixed_income/hull_white/svensson/bermudan_receiver_swaptions/hull_white_bermudan_receiver_swaptions_svensson.ipynb')
    assert text.index('## Model dynamics') < text.index('## Initial curve') < text.index('## Contract payoff')
    assert '`tau2`' in text and '`strike_spread`' in text and '$e=-1$' in text
    assert '## In this folder' not in text


def test_contract_section_contains_formula_and_source_parameter_table():
    base = 'fast_pricers/equity/markovian/'
    def payoff(model):
        path = f'{base}{model}/european_calls/{model}_european_calls.ipynb'
        return introduction(path).split('## Contract payoff\n\n')[1]

    heston = payoff('heston')
    assert heston.count('$$') == 2
    assert '| Symbol | Dataset field | Meaning |' in heston
    assert '| $K/S_0$ | `strike` |' in heston
    assert '###' not in heston and 'spot bump' not in heston
    assert 'absolute spot units' not in heston
    assert 'Pass `strike` in absolute spot units.' in payoff('sabr')
