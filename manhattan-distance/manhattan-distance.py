import numpy as np

def manhattan_distance(x: list, y: list) -> float:
    """
    Returns the Manhattan distance as a Python float.
    """
    x = np.asarray ( x, dtype = np.float64 )
    y = np.asarray ( y, dtype = np.float64 )
    # Write code here
    
    return ( np.sum ( np.abs( x - y ) ) )
    pass