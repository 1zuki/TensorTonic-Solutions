import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    A = np.asarray ( A, dtype = np.float64 )
    # Write code here
    m, n = len (A), len (A[0])
    arr = np.empty (( n, m ) )
    for i in range ( n ): #2
        for j in range ( m ): #3
            arr[i, j] = A[j, i]

    return arr 
    pass
