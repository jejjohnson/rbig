"""Tests for marginal transforms."""

import numpy as np
import pytest
from scipy import stats

from rbig import (
    AnnealedRBIG,
    MarginalGaussianize,
    MarginalKDEGaussianize,
    MarginalUniformize,
)


def test_marginal_uniformize_shape(simple_2d):
    t = MarginalUniformize()
    Xt = t.fit_transform(simple_2d)
    assert Xt.shape == simple_2d.shape


def test_marginal_uniformize_range(simple_2d):
    t = MarginalUniformize()
    Xt = t.fit_transform(simple_2d)
    assert np.all(Xt > 0)
    assert np.all(Xt < 1)


def test_marginal_gaussianize_shape(simple_2d):
    t = MarginalGaussianize()
    Xt = t.fit_transform(simple_2d)
    assert Xt.shape == simple_2d.shape


def test_marginal_gaussianize_mean(simple_2d):
    t = MarginalGaussianize()
    Xt = t.fit_transform(simple_2d)
    # Transformed data should be approximately Gaussian (zero mean)
    assert abs(np.mean(Xt)) < 0.5


def test_marginal_gaussianize_inverse(simple_2d):
    t = MarginalGaussianize()
    t.fit(simple_2d)
    Xt = t.transform(simple_2d)
    Xr = t.inverse_transform(Xt)
    # Inverse should recover original data approximately
    assert Xr.shape == simple_2d.shape


def test_marginal_kde_gaussianize_shape(simple_2d):
    t = MarginalKDEGaussianize()
    Xt = t.fit_transform(simple_2d)
    assert Xt.shape == simple_2d.shape


def test_marginal_kde_gaussianize_normal(simple_2d):
    t = MarginalKDEGaussianize()
    Xt = t.fit_transform(simple_2d)
    # Transformed data should be approximately Gaussian
    assert abs(np.mean(Xt)) < 0.5
    assert abs(np.std(Xt) - 1.0) < 0.5


@pytest.mark.parametrize("cls", [MarginalUniformize, MarginalGaussianize])
def test_empirical_marginal_training_round_trip(cls):
    """The inverse uses the same plotting positions, including in the tails."""
    rng = np.random.default_rng(0)
    X = rng.standard_t(df=3, size=(2000, 2))
    transform = cls().fit(X)
    np.testing.assert_allclose(
        transform.inverse_transform(transform.transform(X)), X, atol=1e-10, rtol=0
    )


@pytest.mark.parametrize("cls", [MarginalUniformize, MarginalGaussianize])
def test_empirical_marginal_tied_training_values(cls):
    """All ties map to the midpoint of their probability mass and back."""
    X = np.array([[3], [0], [1], [0], [3], [3]], dtype=float)
    expected = np.array([[0.75], [1 / 6], [5 / 12], [1 / 6], [0.75], [0.75]])
    transform = cls().fit(X)
    actual = transform.transform(X)
    if cls is MarginalGaussianize:
        actual = stats.norm.cdf(actual)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        transform.inverse_transform(transform.transform(X)), X, atol=1e-12, rtol=0
    )


def test_empirical_gaussianize_discrete_centering():
    """Midranks avoid systematic negative bias on skewed discrete data."""
    X = np.random.default_rng(0).poisson(3, size=(5000, 1)).astype(float)
    Z = MarginalGaussianize().fit_transform(X)
    assert abs(Z.mean()) < 0.05


def test_empirical_marginal_inverse_in_rbig_stack():
    """Composed marginal inverses also recover the fitted training points."""
    X = np.random.default_rng(42).standard_t(df=3, size=(300, 2))
    model = AnnealedRBIG(n_layers=3, rotation="pca", random_state=0).fit(X)
    np.testing.assert_allclose(
        model.inverse_transform(model.transform(X)), X, atol=1e-10, rtol=0
    )
    samples = model.sample(20)
    assert samples.shape == (20, 2)
    assert np.isfinite(samples).all()


def test_empirical_uniformize_unseen_values():
    """Keep the existing forward map between and outside training values."""
    transform = MarginalUniformize().fit(np.array([[1], [3]]))
    X = np.array([[0], [1], [2], [3], [4]])
    np.testing.assert_allclose(
        transform.transform(X), [[0.25], [0.25], [0.75], [0.75], [1 - transform.eps]]
    )
    np.testing.assert_allclose(
        transform.inverse_transform(np.array([[0], [1]])), [[1], [3]]
    )
