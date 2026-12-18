def reinforce_baseline_loss(log_probs: list, returns: list, baselines: list) -> float:
    """
    Returns the baseline-adjusted loss as a float. Rounding to four decimals is optional.
    """
    loss, T = 0.0, len(log_probs)

    for t in range(T):
        loss += log_probs[t] * (returns[t] - baselines[t])

    return -1 / T * loss