"""Unit tests for Gaussian process kernels using the Tanimoto similarity."""

import abc
import unittest

import numpy as np
import numpy.typing as npt
from scipy import sparse
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Kernel, Sum

from molpipeline import Pipeline
from molpipeline.any2mol import AutoToMol
from molpipeline.kernel.gaussian_process_kernel import (
    ExponentialTanimotoKernel,
    TanimotoDecayKernel,
    TanimotoKernel,
)
from molpipeline.kernel.tanimoto_functions import tanimoto_similarity_sparse
from molpipeline.mol2any import MolToMorganFP


class GPKernelTestMixin(abc.ABC):
    """Test case for Gaussian process kernels using Tanimoto similarity."""

    kernel: Kernel
    feature_matrix_a: npt.NDArray[np.int_]
    feature_matrix_b: npt.NDArray[np.int_]
    smiles_list: list[str]
    label: list[int]

    def setUp(self) -> None:
        """Create small integer fingerprint matrices."""
        self.feature_matrix_a = np.array(
            [
                [1, 0, 1, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 0],
            ],
            dtype=int,
        )
        self.feature_matrix_b = np.array(
            [
                [1, 0, 1, 1],
                [1, 1, 0, 0],
            ],
            dtype=int,
        )

        self.smiles_list = [
            "CCO",  # Ethanol
            "CCN",  # Ethylamine
            "CCC",  # Propane
        ]
        self.label = [
            1,
            1,
            0,  # Binary label (contains hetero atom or not) for testing
        ]

    def test_addition_with_rbf(self) -> None:
        """Test addition of TanimotoKernel with RBF kernel."""
        combined_kernel = self.kernel + RBF(length_scale=1.0)
        self.assertIsInstance(combined_kernel, Sum)  # type: ignore

    def build_classification_pipeline(self) -> Pipeline:
        """Build a simple pipeline for testing.

        Returns
        -------
        Pipeline
            A Pipeline with AutoToMol, MolToMorganFP, and GaussianProcessClassifier

        """
        return Pipeline(
            [
                ("smiles2mol", AutoToMol()),
                (
                    "fingerprint",
                    MolToMorganFP(radius=2, n_bits=1024, return_as="dense"),
                ),
                ("gp_classifier", GaussianProcessClassifier(kernel=self.kernel)),
            ],
        )

    def build_regression_pipeline(self) -> Pipeline:
        """Build a simple regression pipeline for testing.

        Returns
        -------
        Pipeline
            A Pipeline with AutoToMol, MolToMorganFP, and GaussianProcessRegressor

        """
        return Pipeline(
            [
                ("smiles2mol", AutoToMol()),
                (
                    "fingerprint",
                    MolToMorganFP(radius=2, n_bits=1024, return_as="dense"),
                ),
                ("gp_regressor", GaussianProcessRegressor(kernel=self.kernel)),
            ],
        )

    def test_classification_pipeline_fit_and_predict(self) -> None:
        """Test fitting the pipeline with sample data."""
        pipeline = self.build_classification_pipeline()
        pipeline.fit(self.smiles_list, self.label)
        predictions = pipeline.predict(self.smiles_list)
        proba = pipeline.predict_proba(self.smiles_list)
        self.assertEqual(len(predictions), len(self.smiles_list))  # type: ignore
        self.assertEqual(len(proba), len(self.smiles_list))  # type: ignore

    def test_regression_pipeline_fit_and_predict(self) -> None:
        """Test fitting the regression pipeline with sample data."""
        pipeline = self.build_regression_pipeline()
        pipeline.fit(self.smiles_list, self.label)
        predictions = pipeline.predict(self.smiles_list)
        self.assertEqual(len(predictions), len(self.smiles_list))  # type: ignore
        predictions, std = pipeline.predict(self.smiles_list, return_std=True)
        self.assertEqual(len(std), len(self.smiles_list))  # type: ignore


class TestTanimotoKernel(GPKernelTestMixin, unittest.TestCase):
    """Tests for TanimotoKernel."""

    def setUp(self) -> None:
        """Create small integer fingerprint matrices."""
        super().setUp()
        self.kernel = TanimotoKernel()

    def test_call_self_no_gradient(self) -> None:
        """Test similarity matrix when Y is None (self-similarity)."""
        kernel_matrix = self.kernel(self.feature_matrix_a)
        expected = tanimoto_similarity_sparse(
            self.feature_matrix_a,
            self.feature_matrix_a,
        )
        self.assertTrue(np.allclose(kernel_matrix, expected))

    def test_call_with_y_and_gradient(self) -> None:
        """Test call with external Y and gradient path."""
        kernel_matrix, grad = self.kernel(
            self.feature_matrix_a,
            self.feature_matrix_b,
            eval_gradient=True,
        )
        kernel_matrix_expected = tanimoto_similarity_sparse(
            self.feature_matrix_a,
            self.feature_matrix_b,
        )
        self.assertTrue(np.allclose(kernel_matrix, kernel_matrix_expected))
        self.assertEqual(grad.shape, (*kernel_matrix.shape, 0))

    def test_diag(self) -> None:
        """Test diag returns vector of ones."""
        d = self.kernel.diag(self.feature_matrix_a)
        np.testing.assert_array_equal(d, np.ones(self.feature_matrix_a.shape[0]))


class TestExponentialTanimotoKernel(GPKernelTestMixin, unittest.TestCase):
    """Tests for ExponentialTanimotoKernel."""

    def setUp(self) -> None:
        """Create fingerprints without zero pairwise similarity."""
        # Ensure no zero similarities: cumulative feature inclusion
        super().setUp()
        self.kernel = ExponentialTanimotoKernel(exponent=2.0)

    def test_repr(self) -> None:
        """Test string representation includes exponent."""
        rep = repr(self.kernel)
        self.assertIn("ExponentialTanimotoKernel", rep)
        self.assertIn("exponent=2", rep)

    def test_hyperparameter_exponent_property(self) -> None:
        """Test hyperparameter_exponent exposes correct bounds."""
        hp = self.kernel.hyperparameter_exponent
        self.assertEqual(hp.name, "exponent")
        self.assertTrue(np.allclose(hp.bounds, [[1e-3, 5]]))

    def test_call_no_gradient(self) -> None:
        """Test kernel matrix without gradient equals powered similarity."""
        kernel_matrix = self.kernel(self.feature_matrix_a)

        tanimoto = tanimoto_similarity_sparse(
            self.feature_matrix_a,
            self.feature_matrix_a,
        )
        kernel_matrix_expected = tanimoto**self.kernel.exponent

        self.assertTrue(np.allclose(kernel_matrix, kernel_matrix_expected))
        # Exponent effect: off-diagonal value decreases (since exponent>1)
        self.assertTrue(
            np.all(
                kernel_matrix[np.triu_indices_from(kernel_matrix, 1)]
                < tanimoto[np.triu_indices_from(tanimoto, 1)],
            ),
        )

    def test_call_with_gradient(self) -> None:
        """Test kernel matrix and gradient computation."""
        tanimoto = tanimoto_similarity_sparse(
            self.feature_matrix_a,
            self.feature_matrix_a,
        )
        kernel_matrix, grad = self.kernel(self.feature_matrix_a, eval_gradient=True)
        # Expected sim includes small diagonal epsilon (1e-9)
        expected_sim = (
            tanimoto**self.kernel.exponent
            + np.eye(self.feature_matrix_a.shape[0]) * 1e-9
        )
        self.assertTrue(np.allclose(kernel_matrix, expected_sim))
        # Gradient shape
        self.assertEqual(
            grad.shape,
            (self.feature_matrix_a.shape[0], self.feature_matrix_a.shape[0], 1),
        )
        base_grad = (tanimoto**self.kernel.exponent) * np.log10(tanimoto)
        expected_grad = base_grad + np.eye(self.feature_matrix_a.shape[0]) * 1e-9
        self.assertTrue(np.allclose(grad[:, :, 0], expected_grad))
        self.assertFalse(np.isnan(grad).any(), "Gradient contains NaN values.")

    def test_diag(self) -> None:
        """Test diag returns ones."""
        d = self.kernel.diag(self.feature_matrix_a)
        np.testing.assert_array_equal(d, np.ones(self.feature_matrix_a.shape[0]))


class TestTanimotoDecayKernel(GPKernelTestMixin, unittest.TestCase):
    """Tests for TanimotoDecayKernel."""

    def setUp(self) -> None:
        """Create a kernel for the shared pipeline tests."""
        super().setUp()
        self.kernel = TanimotoDecayKernel()

    def test_known_similarities(self) -> None:
        """At gamma=log(4), similarity 1/2 gives covariance 1/4."""
        features = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])
        kernel = TanimotoDecayKernel(gamma=np.log(4.0))
        matrix, grad = kernel(features, eval_gradient=True)
        expected = np.array(
            [
                [1, 0.25, 0, 0],
                [0.25, 1, 0.25, 0],
                [0, 0.25, 1, 0],
                [0, 0, 0, 0],
            ],
            dtype=float,
        )
        np.testing.assert_allclose(matrix, expected)
        np.testing.assert_array_equal(kernel.diag(features), matrix.diagonal())
        endpoints = np.isin(expected, [0, 1])
        np.testing.assert_array_equal(grad[:, :, 0][endpoints], 0)
        self.assertFalse(kernel.is_stationary())

    def test_gradient(self) -> None:
        """Check the derivative in log space against central differences."""
        features = self.feature_matrix_a
        step = 1e-5
        for gamma in (0.1, 2.0):
            with self.subTest(gamma=gamma):
                kernel = TanimotoDecayKernel(gamma=gamma)
                matrix, grad = kernel(features, eval_gradient=True)
                np.testing.assert_array_equal(matrix, kernel(features))
                np.testing.assert_allclose(kernel.theta, [np.log(gamma)])
                theta = kernel.theta
                kernel.theta = theta + step
                upper = kernel(features)
                kernel.theta = theta - step
                lower = kernel(features)
                expected = np.subtract(upper, lower) / (2 * step)
                self.assertEqual(grad.shape, (*matrix.shape, 1))
                np.testing.assert_allclose(grad[:, :, 0], expected, atol=1e-10)

    def test_fixed_gamma(self) -> None:
        """Fixed gamma contributes no dimensions to a composite kernel."""
        kernel = TanimotoDecayKernel(gamma=2.0, gamma_bounds="fixed")
        self.assertEqual(kernel.n_dims, 0)
        matrix, grad = kernel(self.feature_matrix_a, self.feature_matrix_b, True)
        self.assertEqual(grad.shape, (3, 2, 0))
        np.testing.assert_allclose(
            matrix,
            np.transpose(kernel(self.feature_matrix_b, self.feature_matrix_a)),
        )
        combined = kernel + RBF()
        self.assertEqual(
            combined(self.feature_matrix_a, eval_gradient=True)[1].shape,
            (3, 3, 1),
        )

    def test_binary_dtypes(self) -> None:
        """Intersection counts must neither overflow nor use boolean arithmetic."""
        features = np.tile([[1, 0], [1, 1], [0, 0]], (1, 300))
        expected = np.asarray(self.kernel(features))
        for dtype in (bool, np.uint8):
            dense = features.astype(dtype)
            for matrix in (dense, sparse.csr_matrix(dense)):
                np.testing.assert_array_equal(self.kernel(matrix), expected)
                np.testing.assert_array_equal(
                    self.kernel.diag(matrix),
                    expected.diagonal(),
                )

    def test_positive_semidefinite(self) -> None:
        """Exercise all four-bit fingerprints, including an empty row and a repeat."""
        features = np.array([[n >> i & 1 for i in range(4)] for n in range(16)])
        features = np.vstack((features, features[1]))
        for gamma in (0.001, 0.5, 5.0):
            matrix = TanimotoDecayKernel(gamma=gamma)(features)
            self.assertGreaterEqual(np.linalg.eigvalsh(matrix).min(), -1e-12)

    def test_invalid_inputs(self) -> None:
        """Reject invalid rates, bounds and nonbinary fingerprints."""
        for gamma in (0.0, -1.0, np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "gamma"):
                TanimotoDecayKernel(gamma=gamma)(self.feature_matrix_a)
        for bounds in ((0.0, 5.0), (2.0, 1.0), (1.0, np.inf)):
            with self.assertRaisesRegex(ValueError, "gamma_bounds"):
                TanimotoDecayKernel(gamma_bounds=bounds)(self.feature_matrix_a)
        for invalid in ([[2, 0]], [[0.5, 1]], [[np.nan, 0]], [1, 0]):
            with self.assertRaisesRegex(ValueError, "binary"):
                self.kernel(invalid)
        duplicate = sparse.csr_matrix(([1, 1], [0, 0], [0, 2]), shape=(1, 2))
        with self.assertRaisesRegex(ValueError, "canonical"):
            self.kernel(duplicate)
