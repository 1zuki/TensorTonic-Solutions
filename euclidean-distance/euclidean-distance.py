import numpy as np

def euclidean_distance(x: list, y: list) -> float:
    """
    Returns the Euclidean distance as a Python float.
    """

    x = np.asarray ( x, dtype = np.float64 )
    y = np.asarray ( y, dtype = np.float64 )
    # Write code here
    
    return np. sqrt ( np.sum ( (x - y ) ** 2) )
    pass