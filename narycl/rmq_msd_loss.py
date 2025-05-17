# type: ignore
r"""Initial implementation of the loss by RMQ, here for reference"""
import numpy as np
from numpy.typing import NDArray


def msd_norm(matrix: NDArray[np.float64]) -> np.float64:
    """*O(N)* Mean square deviation (MSD) calculation for *n*-ary objects.

    Parameters
    ----------
    matrix : array-like of shape (n_samples, n_features)
        A feature array.

    Returns
    -------
    float
        MSD value.

    """
    N = len(matrix)
    if N == 1:
        return np.float64(0.0)
    c_sum = np.sum(matrix, axis=0)
    msd_val = np.sum(c_sum**2) / (N**2)
    return msd_val


def inter_msd_norm(
    matrix_a: NDArray[np.float64], matrix_b: NDArray[np.float64]
) -> np.float64:
    matrix_c = np.vstack((matrix_a, matrix_b))

    Na = len(matrix_a)
    Nb = len(matrix_b)
    Nc = Na + Nb

    inter_msd = (
        msd_norm(matrix_c) * Nc**2
        - (msd_norm(matrix_a) * Na**2 + msd_norm(matrix_b) * Nb**2)
    ) / (Na * Nb)

    return inter_msd


def msd_loss(clusters: NDArray[np.float64], temp: float) -> np.float64:
    """
    clusters: list, each element is a 2D np.array with the latent-space representations
    of the molecules that belong to one cluster temp: the temperature (tau)
    hyperparameter in standard CL loss
    """
    L = np.float64(0.0)
    for i, clust_i in enumerate(clusters):
        Ni = len(clust_i)
        denominator = 0
        numerator = np.exp(msd_norm(clust_i) / temp)
        for j, clust_j in enumerate(clusters):
            # denominator = 0
            if j == i:  # I'm not including i,i terms in the denominator
                pass
            else:
                denominator += np.exp(inter_msd_norm(clust_i, clust_j) / temp)
        # This is the 'out' Loss of Khosla [2021]
        L += (1 / Ni) * np.log(numerator / denominator)

        # If no weights are included
        # L += -np.log(numerator/denominator)
    return -L


def generate_normalized_array(n, m):
    # Generate a random array with values from a normal distribution
    arr = np.random.randn(n, m)

    # Compute the L2 norm (Euclidean norm) of each row
    norms = np.linalg.norm(arr, axis=1, keepdims=True)

    # Normalize each row (avoid division by zero)
    arr = arr / np.where(norms == 0, 1, norms)

    return arr


clusters = []
for _ in range(10):
    test = generate_normalized_array(100, 128)
    # print(msd(test) - msd_norm(test))
    clusters.append(test)

print(msd_loss(clusters, 1))
# a=np.array([[2,1,3,4,5],[1,2,3,4,5],[1,2,3,4,5]])
# norms = np.linalg.norm(a, axis=1, keepdims=True)
# an = a/norms
# print(msd(an))
