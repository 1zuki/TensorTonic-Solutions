import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # Write code here

    L1 = 0.0

    a = np.asarray ( a, dtype = np.float64 )
    b = np.asarray ( b, dtype = np.float64 )
    
    for i in range (len(a)):
        L1 += a[i] * b[i]
        
    norms = (np.sqrt ( np.sum (a ** 2))) * (np.sqrt ( np.sum (b ** 2)))

    return L1/norms if norms else 0.0
    pass