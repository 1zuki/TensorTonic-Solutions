import numpy as np

def projection_matrix(A: list) -> np.ndarray:
    """
    Returns the float64 projector onto the column space of A.
    """
    A = np.asarray(A, dtype=np.float64)

    gram = A.T @ A
    coeff = np.linalg.solve(gram, A.T)
    
    return np.asarray(A @ coeff, dtype=np.float64)