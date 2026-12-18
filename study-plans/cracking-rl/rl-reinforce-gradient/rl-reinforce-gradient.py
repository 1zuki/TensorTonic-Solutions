import numpy as np

def reinforce_loss(log_probs: list, returns: list) -> float:
    """
    Returns the REINFORCE loss as a float. Rounding to four decimals is optional.
    """
    log_probs = np.asarray(log_probs, dtype=np.float64)
    returns= np.asarray(returns, dtype=np.float64)
    T = log_probs.shape[0]
    
    return (-1 / T) * np.sum(log_probs * returns)