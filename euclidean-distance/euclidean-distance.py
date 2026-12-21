import numpy as np

def euclidean_distance(x: list, y: list) -> float:
    """
    Returns the Euclidean distance as a Python float.
    """
    # Write code here
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64); return np.linalg.norm(y - x)