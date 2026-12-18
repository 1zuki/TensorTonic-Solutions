def a2c_loss(log_probs: list, advantages: list, values: list, returns: list, entropies: list, value_coef: float = 0.5, entropy_coef: float = 0.01) -> float:
    """
    Returns the total A2C loss as a float. Rounding to four decimals is optional.
    """
    L_pol, L_val, H_bar, T = 0.0, 0.0, 0.0, len(log_probs)

    for t in range(T):
        H_bar += entropies[t]
        L_pol += -1 / T * log_probs[t] * advantages[t]
        L_val += 1 / T * (returns[t] - values[t]) ** 2

    return L_pol + value_coef * L_val - entropy_coef * (H_bar / T)