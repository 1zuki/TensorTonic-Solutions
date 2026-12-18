def gae_advantages(rewards: list, values: list, gamma: float, lam: float, last_value: float = 0.0) -> list:
    """
    Returns the advantage list in timestep order. Rounding to four decimals is optional.
    """
    T = len(rewards)
    At = [0.0] * T
    next_adv = 0.0

    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else values[t + 1]

        delta = rewards[t] + gamma * next_value - values[t]

        At[t] = delta + gamma * lam * next_adv
        next_adv = At[t]

    return At