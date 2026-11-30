"""Fixed-contract derivatives for networks using quoted strikes and barriers."""
import numpy as np
import torch


def discount_factor(x, names, model, time):
    def value(name):
        return x[:, names.index(name)]

    def loading(speed):
        return -torch.expm1(-speed * time) / speed

    if 'curve.rate' in names:
        return torch.exp(-value('curve.rate') * time)
    if 'curve.beta0' in names:
        tau = value('curve.tau' if 'curve.tau' in names else 'curve.tau1')
        u = time / tau
        slope = -torch.expm1(-u) / u
        rate = value('curve.beta0') + value('curve.beta1') * slope
        rate += value('curve.beta2') * (slope - torch.exp(-u))
        if 'curve.beta3' in names:
            u = time / value('curve.tau2')
            rate += value('curve.beta3') * (-torch.expm1(-u) / u - torch.exp(-u))
        return torch.exp(-time * rate)

    def parameters(*keys):
        return [value('model.' + k) for k in keys]

    if model == 'cir':
        speed, mean, vol, initial = parameters('mean_reversion', 'long_term_mean', 'volatility', 'initial_state')
        gamma = torch.sqrt(speed * speed + 2 * vol * vol)
        d = 2 * vol * vol / (gamma + speed)
        decay = -torch.expm1(-gamma * time)
        log_a = 2 * speed * mean / (vol * vol) * (-torch.log1p(-d * decay / (2 * gamma)) - .5 * d * time)
        return torch.exp(log_a - 2 * decay / (2 * gamma - d * decay) * initial)
    if model in ('vasicek', 'ornstein_uhlenbeck'):
        a, vol, initial = parameters('mean_reversion', 'volatility', 'initial_state')
        mean = value('model.long_term_mean') if model == 'vasicek' else 0.
        b = loading(a)
        variance = vol * vol / (a * a) * (time - 2 * b + loading(2 * a))
        return torch.exp(-initial * b - mean * (time - b) + .5 * variance)
    if model == 'g2':
        a, sigma, b, eta, rho, x0, y0 = parameters('mean_reversion_x', 'volatility_x', 'mean_reversion_y',
                                                   'volatility_y', 'correlation', 'initial_state_x', 'initial_state_y')
        variance = sigma**2 / a**2 * (time - 2 * loading(a) + loading(2 * a))
        variance += eta**2 / b**2 * (time - 2 * loading(b) + loading(2 * b))
        variance += 2 * rho * sigma * eta / (a * b) * (time - loading(a) - loading(b) + loading(a + b))
        return torch.exp(-x0 * loading(a) - y0 * loading(b) + .5 * variance)
    raise ValueError(f'Unsupported discount model {model}')


def reference_level(x, names, model, mode):
    def field(name):
        return x[:, names.index('product.' + name)]

    def bond(t):
        return discount_factor(x, names, model, t)

    if mode == 'ratio_to_initial_forward_bond_price':
        return bond(field('bond_maturity_years')) / bond(field('option_expiry_years'))
    if mode == 'ratio_to_initial_bond_price':
        return bond(field('bond_maturity_years'))
    if mode == 'additive_to_initial_simple_forward_rate':
        fixing, payment = field('fixing_time_years'), field('payment_time_years')
        return (bond(fixing) / bond(payment) - 1) / (payment - fixing)
    if mode in ('additive_to_initial_first_exercise_par_swap_rate', 'additive_to_initial_par_swap_rate'):
        start = field('first_exercise_time_years' if 'product.first_exercise_time_years' in names else 'exercise_time_years')
        delta, duration = field('payment_interval_years'), field('swap_duration_years')
        count = torch.round(duration / delta)
        annuity = torch.zeros_like(start)
        for j in range(1, int(count.max()) + 1):
            annuity += torch.where(count >= j, delta * bond(start + j * delta), 0.)
        return (bond(start) - bond(start + duration)) / annuity
    raise ValueError(f'Unsupported quote convention {mode}')


def quote_corrections(features, names, indices, model, quotes):
    """Derivative of each quote required to hold the absolute contract fixed."""
    columns = [names.index('product.' + field) for field in quotes]
    result = np.empty((len(features), len(indices), len(columns)), np.float32)
    for start in range(0, len(features), 2048):
        x = torch.tensor(features[start:start + 2048], dtype=torch.float64, requires_grad=True)
        for j, convention in enumerate(quotes.values()):
            mode = convention['mode']
            ref = reference_level(x, names, model, mode)
            jac = torch.autograd.grad(ref.sum(), x)[0]
            scale = x[:, columns[j]] / ref if mode.startswith('ratio_') else torch.ones_like(ref)
            result[start:start + len(x), :, j] = (-jac[:, indices] * scale[:, None]).detach().numpy()
    return result


def normalized_derivatives(derivatives, indices, feature_scales, batch):
    selected = derivatives.index_select(1, indices)
    if 'quote_corrections' in batch:
        quotes = batch['quote_indices']
        quote_partials = derivatives.index_select(1, quotes) / feature_scales[quotes]
        selected = selected + torch.einsum('bgq,bq->bg', batch['quote_corrections'], quote_partials) * feature_scales[indices]
    return selected
