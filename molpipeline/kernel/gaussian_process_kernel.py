"""Kernel objects for use with sklearn GaussianProcess models."""

from numbers import Real
from typing import Literal

try:
    from typing import override  # type: ignore
except ImportError:
    from typing_extensions import override

import numpy as np
from numpy import typing as npt
from scipy import sparse
from sklearn.gaussian_process.kernels import (
    Hyperparameter,
    Kernel,
    StationaryKernelMixin,
)

from molpipeline.kernel.tanimoto_functions import tanimoto_similarity_sparse


class TanimotoKernel(StationaryKernelMixin, Kernel):
    """Tanimoto kernel which can be used with sklearn GaussianProcess models."""

    def __init__(self) -> None:
        """Initialize the Tanimoto kernel."""

    @override
    def __call__(
        self,
        X: npt.NDArray[np.int_],
        Y: npt.NDArray[np.int_] | None = None,
        eval_gradient: bool = False,
    ) -> (
        npt.NDArray[np.float64]
        | tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
    ):
        """Calculate the Tanimoto similarity between X and Y.

        Parameters
        ----------
        X : npt.NDArray[np.int_], shape (n_samples_X, n_features)
            First input data.
        Y : npt.NDArray[np.int_], shape (n_samples_Y, n_features), optional
            Second input data. If None, Y is set to X.
        eval_gradient: bool, default: False
            Whether to compute the gradient with respect to the kernel hyperparameters.

        Returns
        -------
        K : array, shape (n_samples_X, n_samples_Y)
            Kernel matrix.
        K_gradient : array, shape (n_samples_X, n_samples_Y, n_hyperparameters)
            The gradient of the kernel matrix with respect to the hyperparameters.
            Only returned when eval_gradient is True.

        """
        if Y is None:
            Y = X  # ruff: ignore[non-lowercase-variable-in-function]
        sim = tanimoto_similarity_sparse(X, Y)
        if not eval_gradient:
            return sim
        return sim, np.empty((X.shape[0], Y.shape[0], 0))

    @override
    def diag(
        self,
        X: npt.NDArray[np.int_],
    ) -> npt.NDArray[np.float64]:
        """Return the diagonal of the kernel k(X, X).

        Parameters
        ----------
        X : array-like, shape (n_samples_X, n_features)
            Input data.

        Returns
        -------
        npt.NDArray[np.float64]
            Diagonal of the kernel matrix.

        """
        return np.ones(X.shape[0])


class ExponentialTanimotoKernel(StationaryKernelMixin, Kernel):
    """Kernel which can be used with sklearn GaussianProcess models.

    In contrast to the TanimotoKernel, for this kernel the similarity is raised to the
    power of the hyperparameter `exponent`. Exponents greater than 1 decrease small
    similarities stronger than large ones. Thus lead to more broadly distributed
    similarity values. Exponents smaller than 1 lead to similarity values which are
    closer to 1 with a more narrow distribution.

    """

    @property
    def hyperparameter_exponent(self) -> Hyperparameter:
        """The hyperparameter representing the exponent of the kernel."""
        return Hyperparameter("exponent", "numeric", self.exponent_bounds)

    def __init__(
        self,
        exponent: float = 1.0,
        exponent_bounds: tuple[float, float] = (0.001, 5),
    ) -> None:
        """Initialize the Tanimoto kernel.

        Parameters
        ----------
        exponent : float, default = 1.0
            Exponent to which the Tanimoto similarity is raised.
        exponent_bounds : tuple[float, float], default = (0.001, 5)
            Bounds for the exponent hyperparameter during optimization.

        """
        self.exponent = exponent
        self.exponent_bounds = exponent_bounds

    def __repr__(self) -> str:
        """Return string representation of the kernel.

        Returns
        -------
        str
            String representation of the kernel.

        """
        return f"{self.__class__.__name__}(exponent={self.exponent:.3g})"

    @override
    def __call__(
        self,
        X: npt.NDArray[np.int_],
        Y: npt.NDArray[np.int_] | None = None,
        eval_gradient: bool = False,
    ) -> (
        npt.NDArray[np.float64]
        | tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
    ):
        """Calculate the Tanimoto similarity between X and Y.

        Parameters
        ----------
        X : npt.NDArray[np.int_], shape (n_samples_X, n_features)
            First input data.
        Y : npt.NDArray[np.int_], shape (n_samples_Y, n_features), optional
            Second input data. If None, Y is set to X.
        eval_gradient: bool, default: False
            Whether to compute the gradient with respect to the kernel hyperparameters.

        Returns
        -------
        K : array, shape (n_samples_X, n_samples_Y)
            Kernel matrix.
        K_gradient : array, shape (n_samples_X, n_samples_Y, n_hyperparameters)
            The gradient of the kernel matrix with respect to the hyperparameters.
            Only returned when eval_gradient is True.

        """
        if Y is None:
            Y = X  # ruff: ignore[non-lowercase-variable-in-function]
        tanimoto = tanimoto_similarity_sparse(X, Y)
        sim = np.power(tanimoto, self.exponent)
        if not eval_gradient:
            return sim
        grad = np.power(tanimoto, self.exponent) * np.log10(tanimoto)
        grad += np.eye(X.shape[0]) * 1e-9
        sim += np.eye(X.shape[0]) * 1e-9
        return sim, grad[:, :, np.newaxis]

    @override
    def diag(
        self,
        X: npt.NDArray[np.int_],
    ) -> npt.NDArray[np.float64]:
        """Return the diagonal of the kernel k(X, X).

        Parameters
        ----------
        X : array-like, shape (n_samples_X, n_features)
            Input data.

        Returns
        -------
        npt.NDArray[np.float64]
            Diagonal of the kernel matrix.

        """
        return np.ones(X.shape[0])


def _binary_fingerprints(
    features: npt.ArrayLike | sparse.csr_matrix,
) -> npt.NDArray[np.int64] | sparse.csr_matrix:
    """Validate binary fingerprints and widen the dtype before counting bits.

    Parameters
    ----------
    features : array-like or csr_matrix
        Binary fingerprints, one per row.

    Returns
    -------
    ndarray or csr_matrix
        Fingerprints with integer arithmetic for intersections.

    Raises
    ------
    ValueError
        If the input is not a binary matrix or the CSR format is not canonical.

    """
    if isinstance(features, sparse.csr_matrix):
        if not features.has_canonical_format:
            raise ValueError("Expected canonical CSR fingerprints.")
        values = features.data
    else:
        features = np.asarray(features)
        values = features
    matrix_ndim = 2
    if (
        features.ndim != matrix_ndim
        or values.dtype.kind not in "biuf"
        or not np.all((values == 0) | (values == 1))
    ):
        raise ValueError("Expected a two-dimensional binary fingerprint matrix.")
    return features.astype(np.int64, copy=False)


class TanimotoDecayKernel(Kernel):
    """Apply exponential decay to the Tanimoto similarity of binary fingerprints.

    For similarity `T`, the covariance is `T * exp(-gamma * (1 - T))`.
    Disjoint fingerprints have zero covariance. An empty fingerprint has zero
    covariance with every fingerprint, including itself.

    The kernel is positive semidefinite because its series expansion is a sum
    of elementwise powers `T**(n + 1)` with nonnegative coefficients
    `exp(-gamma) * gamma**n / n!` for n >= 0.
    """

    def __init__(
        self,
        gamma: float = 1.0,
        gamma_bounds: tuple[float, float] | Literal["fixed"] = (0.001, 5.0),
    ) -> None:
        """Initialize the decay kernel.

        Parameters
        ----------
        gamma : float, default=1.0
            Positive decay rate. Larger values reduce intermediate similarities.
        gamma_bounds : tuple of float or "fixed", default=(0.001, 5.0)
            Bounds for optimizing gamma, or "fixed" to keep it constant.

        """
        self.gamma = gamma
        self.gamma_bounds = gamma_bounds

    @property
    def hyperparameter_gamma(self) -> Hyperparameter:
        """The decay rate hyperparameter.

        Raises
        ------
        ValueError
            If the rate or bounds are invalid for log-space optimization.

        """
        if (
            not isinstance(self.gamma, Real)
            or not np.isfinite(self.gamma)
            or self.gamma <= 0
        ):
            raise ValueError("gamma must be finite and positive.")
        if isinstance(self.gamma_bounds, str):
            if self.gamma_bounds != "fixed":
                raise ValueError("Use 'fixed' or a pair of positive gamma_bounds.")
        else:
            lower, upper = self.gamma_bounds
            if not 0 < lower < upper < np.inf:
                raise ValueError(
                    "gamma_bounds must be finite, positive and increasing.",
                )
        return Hyperparameter("gamma", "numeric", self.gamma_bounds)

    def __repr__(self) -> str:
        """Return the kernel name and decay rate.

        Returns
        -------
        str
            String representation of the kernel.

        """
        return f"{self.__class__.__name__}(gamma={self.gamma:.3g})"

    @override
    def is_stationary(self) -> bool:
        """Return whether the kernel depends only on the input difference.

        Returns
        -------
        bool
            False because the union size depends on both fingerprints.

        """
        return False

    @override
    def __call__(
        self,
        X: npt.ArrayLike | sparse.csr_matrix,
        Y: npt.ArrayLike | sparse.csr_matrix | None = None,
        eval_gradient: bool = False,
    ) -> (
        npt.NDArray[np.float64]
        | tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
    ):
        """Compute the kernel matrix and optionally its log-gamma gradient.

        Parameters
        ----------
        X : array-like or csr_matrix
            Binary fingerprints, one per row.
        Y : array-like or csr_matrix, optional
            Second set of fingerprints. Defaults to X.
        eval_gradient : bool, default=False
            Whether to return the derivative with respect to `log(gamma)`.

        Returns
        -------
        K : ndarray of shape (n_samples_X, n_samples_Y)
            Kernel matrix.
        K_gradient : ndarray of shape (n_samples_X, n_samples_Y, n_dims)
            Only returned if requested. The last axis is empty for fixed gamma.

        """
        parameter = self.hyperparameter_gamma
        first = _binary_fingerprints(X)
        second = first if Y is None or Y is X else _binary_fingerprints(Y)
        similarity = tanimoto_similarity_sparse(first, second)
        log_decay = self.gamma * (similarity - 1.0)
        matrix = similarity * np.exp(log_decay)
        if not eval_gradient:
            return matrix
        if parameter.fixed:
            return matrix, np.empty((*matrix.shape, 0))
        return matrix, (matrix * log_decay)[:, :, np.newaxis]

    @override
    def diag(
        self,
        X: npt.ArrayLike | sparse.csr_matrix,
    ) -> npt.NDArray[np.float64]:
        """Return the diagonal without building the full kernel matrix.

        Parameters
        ----------
        X : array-like or csr_matrix
            Binary fingerprints, one per row.

        Returns
        -------
        ndarray of shape (n_samples_X,)
            One for nonempty fingerprints and zero for empty fingerprints.

        """
        counts = np.asarray(_binary_fingerprints(X).sum(axis=1)).ravel()
        return (counts != 0).astype(np.float64)
