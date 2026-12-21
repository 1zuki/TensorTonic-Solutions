import numpy as np

def manhattan_distance(x: list, y: list) -> float:
    """
    Returns the Manhattan distance as a Python float.
    """
    # Write code here
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64); return np.linalg.norm(y - x, ord=1)