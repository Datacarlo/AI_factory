"""A rate bump holds both absolute contract levels fixed."""
import numpy as np
import torch

from learning.fast_pricing.fixed_income import normalized_derivatives, quote_corrections


def test_flat_curve_barrier_directions_in_normalized_coordinates():
    names = ['curve.rate', 'product.strike', 'product.barrier',
             'product.option_expiry_years', 'product.bond_maturity_years']
    raw = np.array([[.02, 1.01, 1.10, .5, 2.]], dtype=np.float64)
    quotes = {'strike': {'mode': 'ratio_to_initial_forward_bond_price'},
              'barrier': {'mode': 'ratio_to_initial_bond_price'}}
    corrections = quote_corrections(raw, names, [0, 1, 2], 'hull_white', quotes)
    expected = np.array([[[1.01 * 1.5, 1.10 * 2.], [0., 0.], [0., 0.]]])
    np.testing.assert_allclose(corrections, expected, rtol=1e-6)
    # V = r + 2 qK + 3 qB. Use deliberately different input scales.
    scale = torch.tensor([.01, .1, .2, 1., 2.])
    partials = torch.tensor([[1., 2., 3., 0., 0.]]) * scale
    indices = torch.tensor([0, 1, 2])
    batch = {'quote_corrections': torch.tensor(corrections), 'quote_indices': torch.tensor([1, 2])}
    result = normalized_derivatives(partials, indices, scale, batch) / scale[indices]
    torch.testing.assert_close(result, torch.tensor([[1. + 2 * 1.01 * 1.5 + 3 * 1.10 * 2., 2., 3.]]))
