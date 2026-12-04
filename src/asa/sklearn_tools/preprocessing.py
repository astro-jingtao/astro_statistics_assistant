"""Composed sklearn-style transformers: stacked QuantileTransformer + PCA layers, and Cartesian/spherical coordinate conversion."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer


class PCA_QT_Layer:
    """One normalization layer: a QuantileTransformer followed by a PCA.

    Exposes fit/transform/inverse_transform; the quantile transformer must
    not subsample, or the layer would not be invertible.
    """

    def __init__(self, *, n_quantiles: int = 100, output_distribution: str = "uniform") -> None:
        """Build the layer's QuantileTransformer and PCA step."""
        # subsample shoul be None, or the transformation is not invertible
        self.qt = QuantileTransformer(
            n_quantiles=n_quantiles, output_distribution=output_distribution
        )
        self.pca = PCA()

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit both steps on X and return the PCA-transformed data."""
        X_1 = self.qt.fit_transform(X)
        return self.pca.fit_transform(X_1)

    def fit(self, X: np.ndarray) -> None:
        """Fit both steps on X (through the quantile step's fit_transform)."""
        X_1 = self.qt.fit_transform(X)
        self.pca.fit(X_1)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the fitted quantile mapping followed by the fitted PCA."""
        X_1 = self.qt.transform(X)
        return self.pca.transform(X_1)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Invert the PCA and then the quantile mapping."""
        X_1 = self.pca.inverse_transform(X)
        return self.qt.inverse_transform(X_1)


class PCA_QT_Transformer:
    """A stack of n_layers PCA_QT_Layer transformations applied sequentially."""

    def __init__(
        self,
        *,
        n_quantiles: int = 100,
        output_distribution: str = "uniform",
        n_layers: int = 100,
    ) -> None:
        """Build n_layers identical PCA_QT_Layer instances."""
        self.layers = [
            PCA_QT_Layer(n_quantiles=n_quantiles, output_distribution=output_distribution)
            for _ in range(n_layers)
        ]

    def fit_transform(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """Fit the layers in turn (each on the output of the previous one) and return the fully transformed X."""
        for layer in self.layers:
            X = layer.fit_transform(X)
        return X

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> None:
        """Fit the layers in turn (each on the output of the previous one); returns None."""
        for layer in self.layers:
            X = layer.fit_transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Pass X through all fitted layers."""
        for layer in self.layers:
            X = layer.transform(X)
        return X

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Pass X backwards through the layers in reverse order."""
        for layer in self.layers[::-1]:
            X = layer.inverse_transform(X)
        return X

    def transform_each_layer(self, X: np.ndarray) -> list[np.ndarray]:
        """Return the representation of X after each layer, in stack order."""
        result = []
        for layer in self.layers:
            X = layer.transform(X)
            result.append(X)
        return result

    def inverse_transform_each_layer(self, X: np.ndarray) -> list[np.ndarray]:
        """Invert X through the layers in reverse order, returning each intermediate result."""
        result = []
        for layer in self.layers[::-1]:
            X = layer.inverse_transform(X)
            result.append(X)
        return result


class SphericalCoordinatesTransformer:
    """Convert N-dimensional Cartesian coordinates to spherical coordinates (r, theta_1, ..., theta_{N-1}) and back, in sklearn transformer style."""

    def __init__(self) -> None:
        """Start with no recorded dimension (set by fit)."""
        self.dimension: Any = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> None:
        """Record the input dimension."""
        self.dimension = X.shape[1]

    def fit_transform(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """Record the input dimension and return the spherical coordinates of X."""
        self.dimension = X.shape[1]
        return self.transform(X)

    def inverse_transform(self, X_trans: np.ndarray) -> np.ndarray:
        """Convert spherical coordinates to Cartesian coordinates."""

        if self.dimension is None:
            raise ValueError("The transformer has not been fitted yet.")

        r, angles = X_trans[:, 0], X_trans[:, 1:]

        coords = []
        k = r
        for i in range(angles.shape[1]):
            angle = angles[:, i]
            coords.append(k * np.cos(angle))
            if i == angles.shape[1] - 1:
                coords.append(k * np.sin(angle))
            else:
                k = k * np.sin(angle)

        return np.array(coords).T

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Convert Cartesian coordinates to spherical coordinates."""

        if self.dimension is None:
            raise ValueError("The transformer has not been fitted yet.")

        r = np.linalg.norm(X, axis=1)
        k = r
        angles = []
        for i in range(self.dimension - 1):
            theta_i, k = spherical_coordinates_trans(X[:, i], k)
            angles.append(theta_i)
        angles[-1] *= np.sign(X[:, -1])
        return np.c_[r, np.array(angles).T]

    def jacobian(self, r: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """Jacobian of the spherical-to-Cartesian map, per sample.

        With the convention of inverse_transform (x_0 = r cos(theta_0),
        x_i = r (prod_{j < i} sin theta_j) cos(theta_i) for 1 <= i <= N - 2,
        x_{N-1} = r prod_{j < N-1} sin theta_j), the entry [i, 0] is
        d x_i / d r and [i, j + 1] is d x_i / d theta_j:

        - d x_i / d r = x_i / r
        - d x_i / d theta_i = -r (prod_{j < i} sin theta_j) sin(theta_i)
        - d x_i / d theta_j = x_i cot(theta_j) for j < i, and 0 for j > i.

        The map is singular where a sin(theta_j) is 0 (the corresponding
        entries are inf or nan).

        Parameters
        ----------
        r : array_like
            Radii, shape (n,) (or a scalar for one sample).
        angles : array_like
            Angles, shape (n, N - 1) (or (N - 1,) for one sample), in radians.

        Returns
        -------
        ndarray
            Shape (n, N, N); (N, N) for a single sample.
        """

        if self.dimension is None:
            raise ValueError("The transformer has not been fitted yet.")
        n_dim = self.dimension

        r = np.asarray(r, dtype=float)
        angles = np.asarray(angles, dtype=float)
        single = r.ndim == 0 and angles.ndim == 1
        r = np.atleast_1d(r)
        angles = np.atleast_2d(angles)
        if angles.shape[1] != n_dim - 1:
            raise ValueError(f"angles should have {n_dim - 1} columns, got shape {angles.shape}")
        if r.size not in (1, angles.shape[0]):
            raise ValueError(f"r should have 1 or {angles.shape[0]} entries, got shape {r.shape}")
        r = np.broadcast_to(r, (angles.shape[0],))

        sin = np.sin(angles)
        cos = np.cos(angles)
        # S[:, i] = prod_{j < i} sin(theta_j)
        S = np.ones((angles.shape[0], n_dim))
        for i in range(1, n_dim):
            S[:, i] = S[:, i - 1] * sin[:, i - 1]

        J = np.zeros((angles.shape[0], n_dim, n_dim))
        # x_0 = r cos(theta_0)
        J[:, 0, 0] = cos[:, 0]
        J[:, 0, 1] = -r * sin[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            for i in range(1, n_dim - 1):
                # x_i = r S_i cos(theta_i)
                J[:, i, 0] = S[:, i] * cos[:, i]
                J[:, i, 1 : i + 1] = (
                    r[:, None] * S[:, i : i + 1] * cos[:, i : i + 1] * cos[:, :i] / sin[:, :i]
                )
                J[:, i, i + 1] = -r * S[:, i] * sin[:, i]
            # x_{N-1} = r S_{N-1}
            J[:, n_dim - 1, 0] = S[:, n_dim - 1]
            J[:, n_dim - 1, 1:] = r[:, None] * S[:, n_dim - 1 : n_dim] * cos / sin

        return J[0] if single else J


def spherical_coordinates_trans(x: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute one spherical angle theta = arccos(x / k) and the remaining radius k * sin(theta); theta is 0 where k is 0 (k is floored to eps to avoid the division)."""
    eps = 1e-32
    is_k_zero = k == 0
    k = np.where(is_k_zero, eps, k)
    theta = np.where(~is_k_zero, np.arccos(x / k), 0)
    r_new = k * np.sin(theta)
    return theta, r_new
