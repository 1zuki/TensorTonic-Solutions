def reinforce_loss(log_probs: list, returns: list) -> float:
    """
    Returns the REINFORCE loss as a float. Rounding to four decimals is optional.
    """
    T = len(log_probs)
    sum = 0.0

    for i in range(T):
        sum += log_probs[i] * returns[i]

    return (-1 / T) * sum 