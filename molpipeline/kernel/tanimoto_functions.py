"""Contains functions for molecular similarity."""

import numpy as np
import numpy.typing as npt
from scipy import sparse


def tanimoto_similarity_sparse(
    matrix_a: sparse.csr_matrix | npt.NDArray[np.int_] | list[list[int]],
    matrix_b: sparse.csr_matrix | npt.NDArray[np.int_] | list[list[int]],
) -> npt.NDArray[np.float64]:
    """Calculate a matrix of tanimoto similarities between feature matrix a and b.

    Parameters
    ----------
    matrix_a : sparse.csr_matrix | npt.NDArray[np.int_] | list[list[int]]
        Binary feature matrix A.
    matrix_b : sparse.csr_matrix | npt.NDArray[np.int_] | list[list[int]]
        Binary feature matrix B.

    Returns
    -------
    npt.NDArray[np.float64]
        Matrix of similarity values between instances of A (rows/first dim) ,
        and instances of B (columns/second dim).

    """
    same_input = matrix_a is matrix_b
    if isinstance(matrix_a, (np.ndarray, list)):
        matrix_a = sparse.csr_matrix(matrix_a)
    if same_input:
        matrix_b = matrix_a
    elif isinstance(matrix_b, (np.ndarray, list)):
        matrix_b = sparse.csr_matrix(matrix_b)
    intersection = matrix_a.dot(matrix_b.transpose()).toarray()
    norm_1 = np.array(matrix_a.sum(axis=1))
    norm_2 = norm_1 if same_input else np.array(matrix_b.sum(axis=1))
    union = norm_1 + norm_2.T - intersection
    # avoid division by zero https://stackoverflow.com/a/37977222
    return np.divide(
        intersection,
        union,
        out=np.zeros(intersection.shape, dtype=float),
        where=union != 0,
    )


def tanimoto_distance_sparse(
    matrix_a: sparse.csr_matrix | npt.NDArray[np.int_],
    matrix_b: sparse.csr_matrix | npt.NDArray[np.int_],
) -> npt.NDArray[np.float64]:
    """Calculate a matrix of tanimoto distance between feature matrix a and b.

    Tanimoto distance is defined as 1-similarity.

    Parameters
    ----------
    matrix_a : sparse.csr_matrix | npt.NDArray[np.int_]
        Feature matrix A.
    matrix_b : sparse.csr_matrix | npt.NDArray[np.int_]
        Feature matrix B.

    Returns
    -------
    npt.NDArray[np.float64]
        Matrix of similarity values between instances of A (rows/first dim)
        and instances of B (columns/second dim).

    """
    return 1 - tanimoto_similarity_sparse(matrix_a, matrix_b)


def pairwise_tanimoto_similarity(
    matrix_a: sparse.csr_matrix | npt.NDArray[np.int_],
    matrix_b: sparse.csr_matrix | npt.NDArray[np.int_],
) -> np.float64:
    """Calculate the tanimoto similarity between singles rows of feature matrix a and b.

    This function is required for sklean metrics which expect a single similarity value
    between two instances. The input matrices must have exactly one row.

    Parameters
    ----------
    matrix_a : sparse.csr_matrix | npt.NDArray[np.int_]
        Feature matrix A.
    matrix_b : sparse.csr_matrix | npt.NDArray[np.int_]
        Feature matrix B.

    Returns
    -------
    np.float64
        Tanimoto similarity between the two rows.

    Raises
    ------
    ValueError
        If either matrix does not have exactly one row.

    """
    if isinstance(matrix_a, np.ndarray):
        matrix_a = sparse.csr_matrix(matrix_a)
    if isinstance(matrix_b, np.ndarray):
        matrix_b = sparse.csr_matrix(matrix_b)
    if matrix_a.shape[0] != 1 or matrix_b.shape[0] != 1:
        raise ValueError("Both matrices must have exactly one row.")
    return tanimoto_similarity_sparse(matrix_a, matrix_b)[0, 0]


def pairwise_tanimoto_distance(
    matrix_a: sparse.csr_matrix | npt.NDArray[np.int_],
    matrix_b: sparse.csr_matrix | npt.NDArray[np.int_],
) -> np.float64:
    """Calculate the tanimoto distance between singles rows of feature matrix a and b.

    Tanimoto distance is defined as 1-similarity.


    This function is required for sklean metrics which expect a single similarity value
    between two instances. The input matrices must have exactly one row.

    Parameters
    ----------
    matrix_a : sparse.csr_matrix | npt.NDArray[np.int_]
        Feature matrix A.
    matrix_b : sparse.csr_matrix | npt.NDArray[np.int_]
        Feature matrix B.

    Returns
    -------
    np.float64
        Tanimoto distance between the two rows.

    """
    return 1 - pairwise_tanimoto_similarity(matrix_a, matrix_b)


def self_tanimoto_similarity(
    matrix_a: sparse.csr_matrix | npt.NDArray[np.int_],
) -> npt.NDArray[np.float64]:
    """Calculate a matrix of tanimoto similarity between feature matrix a and itself.

    Parameters
    ----------
    matrix_a : Union[sparse.csr_matrix, npt.NDArray[np.int_]]
        Feature matrix.

    Returns
    -------
    npt.NDArray[np.float64]
        Square matrix of similarity values between all instances in the matrix.

    Raises
    ------
    TypeError
        If the matrix is not a sparse matrix or a numpy array.

    """
    if isinstance(matrix_a, np.ndarray):
        sparse_matrix = sparse.csr_matrix(matrix_a)
    elif isinstance(matrix_a, sparse.csr_matrix):
        sparse_matrix = matrix_a
    else:
        raise TypeError(f"Unsupported type: {type(matrix_a)}")
    return tanimoto_similarity_sparse(sparse_matrix, sparse_matrix)


def self_tanimoto_distance(
    matrix_a: sparse.csr_matrix | npt.NDArray[np.int_],
) -> npt.NDArray[np.float64]:
    """Calculate a matrix of tanimoto distance between feature matrix a and itself.

    Parameters
    ----------
    matrix_a : Union[sparse.csr_matrix, npt.NDArray[np.int_]]
        Feature matrix.

    Returns
    -------
    npt.NDArray[np.float64]
        Square matrix of similarity values between all instances in the matrix.

    """
    return 1 - self_tanimoto_similarity(matrix_a)
