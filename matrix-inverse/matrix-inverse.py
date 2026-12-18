import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    A = np.asarray(A, dtype=float)

    n = A.shape[0]
    I = np.eye(n)

    aug = np.concatenate((A, I), axis=1)

    for i in range(n):
        pivot = i + np.argmax(np.abs(aug[i:, i]))

        if abs(aug[pivot, i]) < 1e-12:
            return None

        aug[[i, pivot]] = aug[[pivot, i]]
        aug[i] /= aug[i, i]

        for j in range(n):
            if j != i:
                factor = aug[j, i]
                aug[j] -= factor * aug[i]

    return aug[:, n:]