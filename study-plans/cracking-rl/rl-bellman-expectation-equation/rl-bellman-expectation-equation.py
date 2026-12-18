def bellman_expectation_backup(P: list, R: list, policy: list, gamma: float, V: list) -> list:
    """
    Returns one updated state value per state. Rounding to four decimals is optional.
    """
    S = len(V)
    A = len(policy[0])
    V_new = [0.0] * S
    
    for s in range(S):
        v = 0.0
        
        for a in range(A):
            for sp in range(S):
                v += policy[s][a] * P[s][a][sp] * (R[s][a][sp] + gamma * V[sp])
        
        V_new[s] = round(v, 4)
        
    return V_new
    