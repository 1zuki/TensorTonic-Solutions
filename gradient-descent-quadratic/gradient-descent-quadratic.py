def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    # Write code here
    x = None

    for _ in range(steps):
        x0 = x if x is not None else x0
        grad = 2 * a * x0 + b

        x = x0 - lr * grad

    return x
        