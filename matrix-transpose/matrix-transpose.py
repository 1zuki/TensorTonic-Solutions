import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    A = np.asarray(A, dtype=np.float64)
    m, n = A.shape; AT = np.empty((n, m))
    
    for i in range(m):
        for j in range(n):
            AT[j, i] = A[i, j]

    return AT