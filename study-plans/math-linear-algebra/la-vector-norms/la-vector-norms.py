import numpy as np

def vector_norms(v: list) -> np.ndarray:
    """
    Returns a float64 array containing the L1, L2, and infinity norms.
    """
    v = np.asarray(v, dtype=float)

    norm1 = np.sum(np.abs(v))
    norm2 = np.sqrt(np.sum(v ** 2))
    norm_inf = np.max(np.abs(v))

    return norm1, norm2, norm_inf