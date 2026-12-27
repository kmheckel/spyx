import math

import jax
import jax.numpy as jnp
import pytest

from spyx import axn


def _check_forward_is_heaviside(act):
    x = jnp.array([-1.0, -0.01, 0.0, 0.01, 1.0])
    y = act(x)
    # Heaviside with our convention: x > 0 -> 1, else 0.
    assert jnp.array_equal(y, jnp.array([0.0, 0.0, 0.0, 1.0, 1.0]))


def _check_grad_is_finite_and_positive_at_zero(act):
    g = jax.grad(lambda u: jnp.sum(act(u)))(jnp.array([-0.5, 0.0, 0.5]))
    assert jnp.all(jnp.isfinite(g))
    assert g[1] > 0  # surrogate gradient at threshold should pass signal


def test_heaviside_module_level():
    x = jnp.array([-2.0, 0.0, 2.0])
    assert jnp.array_equal(axn.heaviside(x), jnp.array([0.0, 0.0, 1.0]))


def test_custom_default_is_straight_through():
    act = axn.custom()
    _check_forward_is_heaviside(act)
    x = jnp.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    # The incoming gradient passes through unchanged, whatever the input is.
    cotangent = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
    _, vjp = jax.vjp(act, x)
    assert jnp.array_equal(vjp(cotangent)[0], cotangent)


@pytest.mark.parametrize(
    ("act", "peak", "area"),
    [
        (axn.tanh(), 1.0, 2.0),
        (axn.arctan(), 1 / math.pi, 1 / (2 * math.pi)),
        (axn.superspike(), 1.0, 2 / 25),
        (axn.triangular(), 1.0, 0.5),
        (axn.boxcar(), 0.5, 1.0),
    ],
    ids=["tanh", "arctan", "superspike", "triangular", "boxcar"],
)
def test_surrogate_scale(act, peak, area):
    """Trained models and learning rates depend on these documented scales."""
    # x = tan(u) maps the real line, heavy tails included, to a finite interval.
    n = 200_001
    u = (jnp.arange(n) + 0.5) * (math.pi / n) - math.pi / 2
    x = jnp.tan(u)
    _, vjp = jax.vjp(act, x)
    g = vjp(jnp.ones_like(x))[0]
    assert float(g.max()) == pytest.approx(peak, rel=1e-3)
    integral = float(jnp.sum(g * (1 + x**2)) * math.pi / n)
    assert integral == pytest.approx(area, rel=1e-2)


def test_superspike():
    act = axn.superspike()
    _check_forward_is_heaviside(act)
    _check_grad_is_finite_and_positive_at_zero(act)


def test_arctan():
    act = axn.arctan()
    _check_forward_is_heaviside(act)
    _check_grad_is_finite_and_positive_at_zero(act)


def test_triangular():
    act = axn.triangular()
    _check_forward_is_heaviside(act)
    _check_grad_is_finite_and_positive_at_zero(act)


def test_boxcar():
    act = axn.boxcar()
    _check_forward_is_heaviside(act)
    _check_grad_is_finite_and_positive_at_zero(act)


def test_tanh():
    act = axn.tanh()
    _check_forward_is_heaviside(act)
    _check_grad_is_finite_and_positive_at_zero(act)


def test_boxcar_zero_outside_window():
    act = axn.boxcar(width=2, height=0.5)
    g = jax.grad(lambda u: jnp.sum(act(u)))(jnp.array([-2.0, 0.0, 2.0]))
    # Outside |x| > width/2 the surrogate gradient should be zero.
    assert g[0] == 0.0
    assert g[2] == 0.0
    assert g[1] == 0.5
