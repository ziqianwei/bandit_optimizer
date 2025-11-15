"""Baseline optimizer using SciPy's Nelder-Mead."""

import numpy as np
from scipy.optimize import minimize

def nelder_mead_baseline(f, x0, maxiter=1000, tol=1e-6):
    """
    A baseline optimizer using SciPy's Nelder-Mead method.

    Parameters
    ----------
    f : callable
        The objective function to minimize.
    x0 : np.ndarray
        The initial point.
    maxiter : int, optional
        Maximum number of iterations to perform.
    tol : float, optional
        Tolerance for termination.

    Returns
    -------
    dict
        A dictionary containing the optimization results.
    """
    result = minimize(
        f, 
        x0, 
        method='Nelder-Mead', 
        options={'maxiter': maxiter}, 
        tol=tol
    )
    return {
        'x': result.x,
        'f': result.fun,
        'nfev': result.nfev,
        'success': result.success,
        'message': result.message
    }

if __name__ == '__main__':
    # Benchmark on the same quadratic test as core.py
    d = 5
    x_star = np.ones(d) * 2
    
    def quadratic(x):
        return np.sum((x - x_star)**2)

    x0 = np.zeros(d)

    # Run the Nelder-Mead baseline
    baseline_results = nelder_mead_baseline(quadratic, x0)

    # Print the results
    print("Nelder-Mead Baseline Benchmark")
    print(f"Initial f(x0): {quadratic(x0):.4f}")
    print(f"Final f(x): {baseline_results['f']:.4f}")
    print(f"Final x: {baseline_results['x']}")
    print(f"Number of function evaluations (nfev): {baseline_results['nfev']}")
