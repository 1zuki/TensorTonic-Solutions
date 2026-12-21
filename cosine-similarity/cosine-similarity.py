import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # Write code here
    a = np.asarray ( a, dtype = np.float64 )
    b = np.asarray ( b, dtype = np.float64 )

    deno = np.linalg.norm(a) * np.linalg.norm(b)
    return np.dot(a, b) / deno if deno != 0 else 0.0