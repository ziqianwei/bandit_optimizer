"""Core implementation of the two-point feedback optimizer."""

import numpy as np

def _unit_sphere(d, rng):
    """Generate a random unit vector."""
    u = rng.normal(size=d)
    norm = np.linalg.norm(u)
    return u / norm if norm > 0 else u

def project_l2_ball(x, radius):
    """Project a point onto an L2 ball."""
    if radius is None or np.linalg.norm(x) <= radius:
        return x
    return x * radius / np.linalg.norm(x)

def two_point_optimizer(f, x0, step_size, delta, iterations, l2_radius=None, random_state=None, log_every=1):
    """
    Shamir's two-point feedback optimizer for zero-order convex optimization.

    Parameters
    ----------
    f : callable
        The objective function to minimize.
    x0 : np.ndarray
        The initial point.
    step_size : float
        The learning rate (eta).
    delta : float
        The smoothing parameter for the gradient estimator.
    iterations : int
        The number of iterations.
    l2_radius : float, optional
        If not None, project iterates onto an L2 ball of this radius.
    random_state : int, optional
        Seed for the random number generator for reproducibility.
    log_every : int, optional
        Log history every `log_every` iterations.

    Returns
    -------
    dict
        A dictionary containing:
        - 'x_hist': List of iterates.
        - 'f_hist': List of function values.
        - 'x_avg': The average of all iterates.
        - 'config': A dictionary with optimizer parameters.
    """
    rng = np.random.default_rng(random_state)
    x = np.copy(x0)
    d = len(x0)
    
    x_hist = []
    f_hist = []

    for t in range(iterations):
        u = _unit_sphere(d, rng)
        f_plus = f(x + delta * u)
        f_minus = f(x - delta * u)
        g_hat = (d * (f_plus - f_minus) / (2 * delta)) * u
        
        x -= step_size * g_hat
        
        if l2_radius is not None:
            x = project_l2_ball(x, l2_radius)
            
        if t % log_every == 0:
            x_hist.append(np.copy(x))
            f_hist.append(f(x))

    x_avg = np.mean(x_hist, axis=0) if x_hist else x

    return {
        'x_hist': x_hist,
        'f_hist': f_hist,
        'x_avg': x_avg,
        'config': {
            'step_size': step_size,
            'delta': delta,
            'iterations': iterations,
            'l2_radius': l2_radius,
            'random_state': random_state
        }
    }

if __name__ == '__main__':
    # Demo: Minimize a simple quadratic function f(x) = ||x - x_star||^2
    d = 5
    x_star = np.ones(d) * 2
    
    def quadratic(x):
        return np.sum((x - x_star)**2)

    # Optimizer settings
    x0 = np.zeros(d)
    iterations = 1000
    step_size = 0.1
    delta = 0.05
    
    # Run the optimizer
    result = two_point_optimizer(
        quadratic, 
        x0, 
        step_size=step_size, 
        delta=delta, 
        iterations=iterations, 
        random_state=42
    )

    # Print results
    print("Optimizer finished.")
    print(f"Initial f(x0): {quadratic(x0):.4f}")
    print(f"Final f(x): {result['f_hist'][-1]:.4f}")
    print(f"Final x: {result['x_hist'][-1]}")
    print(f"Average x: {result['x_avg']}")

    # Check convergence
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    plt.plot(result['f_hist'])
    plt.title("Convergence of two_point_optimizer")
    plt.xlabel("Iteration")
    plt.ylabel("f(x)")
    plt.grid(True)
    plt.show()
