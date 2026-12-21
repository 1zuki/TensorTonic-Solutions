import numpy as np

def vector_norms(v: list) -> np.ndarray:
    """
    Returns a float64 array containing the L1, L2, and infinity norms.
    """

    L1, L2, L3 = 0.0, 0.0, 0.0
    for i in range(len(v)): 
        L1 += abs ( v[i] )
        L2 += v[i]**2
        L3 = max ( L3, abs(v[i]))

    return L1, L2 **(1/2), L3
    
    pass