import math

def ppo_clipped_loss(log_probs_new: list, log_probs_old: list, advantages: list, clip_eps: float) -> float:
    """
    Returns the PPO clipped loss as a float. Rounding to four decimals is optional.
    """
    T, loss = len(advantages), 0.0

    for t in range(T):
        r_t = math.exp(log_probs_new[t] - log_probs_old[t])
        loss += min(advantages[t] * r_t, max(1 - clip_eps, min(1 + clip_eps, r_t)) * advantages[t])

    return -1 / T * loss