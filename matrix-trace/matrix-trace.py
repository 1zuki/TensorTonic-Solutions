import numpy as np

def matrix_trace(A: list) -> float:
    """
    Returns the trace as a float.
    """
    # Write code here
    m, trace = len(A), 0

    for i in range(m):
        trace += A[i][i]

    return trace