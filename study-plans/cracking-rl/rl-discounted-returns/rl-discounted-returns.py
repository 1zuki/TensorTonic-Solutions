def discounted_returns(rewards: list, gamma: float) -> list:
    """
    Returns one discounted return per reward. Rounding to four decimals is optional.
    """
    T, Gt = len(rewards), []
    
    for t in range(T):
        total = 0.0
        discount = 1.0

        for k in range(t, T):
            total += discount * rewards[k]
            discount *= gamma

        Gt.append(total)

    return Gt