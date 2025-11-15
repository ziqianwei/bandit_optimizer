"""
Framework for running and comparing optimization experiments.
"""

from typing import Callable, Dict, List, Any, TypedDict

import numpy as np

from core import two_point_optimizer
from baselines import nelder_mead_baseline

class ExperimentResult(TypedDict):
    """A dictionary to store the results of an optimization experiment."""
    method: str
    f_hist: List[float]
    x_hist: List[np.ndarray]
    nfev: int
    final_x: np.ndarray
    final_f: float
    success: bool
    message: str

def run_shamir(
    f: Callable[[np.ndarray], float],
    x0: np.ndarray,
    step_size: float,
    delta: float,
    iterations: int,
    l2_radius: float = None,
    random_state: int = None,
    log_every: int = 1,
) -> ExperimentResult:
    """
    Runs the two-point feedback optimizer and formats the results.

    The number of function evaluations (nfev) is calculated as the sum of
    evaluations for gradient estimation (2 per iteration) and for logging
    the function value history.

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
    ExperimentResult
        A dictionary containing the optimization results.
    """
    result = two_point_optimizer(
        f,
        x0,
        step_size=step_size,
        delta=delta,
        iterations=iterations,
        l2_radius=l2_radius,
        random_state=random_state,
        log_every=log_every,
    )

    # nfev calculation: 2 evals per iteration for gradient, 1 per log.
    # If iterations > 0, logging happens at least once at t=0.
    if iterations > 0:
        nfev = (2 * iterations) + ((iterations - 1) // log_every + 1)
    else:
        nfev = 0
    
    final_x = result['x_hist'][-1] if result['x_hist'] else x0
    
    if result['f_hist']:
        final_f = result['f_hist'][-1]
    else:
        # If no logging, evaluate f once for the final result.
        final_f = f(final_x)
        if iterations > 0: # If there were iterations but no logging
             nfev += 1

    return {
        'method': 'Shamir',
        'f_hist': result['f_hist'],
        'x_hist': result['x_hist'],
        'nfev': nfev,
        'final_x': final_x,
        'final_f': final_f,
        'success': True,
        'message': "Finished all iterations.",
    }

def run_nelder_mead(
    f: Callable[[np.ndarray], float],
    x0: np.ndarray,
    maxiter: int = 1000,
    tol: float = 1e-6,
) -> ExperimentResult:
    """
    Runs the Nelder-Mead baseline optimizer and formats the results.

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
    ExperimentResult
        A dictionary containing the optimization results.
    """
    result = nelder_mead_baseline(
        f,
        x0,
        maxiter=maxiter,
        tol=tol,
    )

    return {
        'method': 'Nelder-Mead',
        'f_hist': [result['f']],
        'x_hist': [result['x']],
        'nfev': result['nfev'],
        'final_x': result['x'],
        'final_f': result['f'],
        'success': result['success'],
        'message': result['message'],
    }

if __name__ == '__main__':
    # Example usage with a simple quadratic function
    d = 5
    x_star = np.ones(d) * 3
    
    def quadratic(x: np.ndarray) -> float:
        """A simple quadratic function."""
        return np.sum((x - x_star)**2)

    x0 = np.zeros(d)

    print("Running Shamir's Optimizer...")
    shamir_result = run_shamir(
        f=quadratic,
        x0=x0,
        step_size=0.01,
        delta=0.01,
        iterations=1000,
        random_state=42,
    )
    print(f"  Method: {shamir_result['method']}")
    print(f"  Final f(x): {shamir_result['final_f']:.4f}")
    print(f"  NFEV: {shamir_result['nfev']}")
    print(f"  Final x: {shamir_result['final_x']}")
    
    print("\nRunning Nelder-Mead Optimizer...")
    nelder_mead_result = run_nelder_mead(
        f=quadratic,
        x0=x0,
        maxiter=1000,
    )
    print(f"  Method: {nelder_mead_result['method']}")
    print(f"  Final f(x): {nelder_mead_result['final_f']:.4f}")
    print(f"  NFEV:. {nelder_mead_result['nfev']}")
    print(f"  Final x: {nelder_mead_result['final_x']}")
