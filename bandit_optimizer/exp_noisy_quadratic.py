"""
Experiment on a noisy quadratic function.

This script evaluates the Shamir and Nelder-Mead optimizers on a noisy
quadratic function: f(x) = ||x - x*||^2 + epsilon, where epsilon is
drawn from N(0, 0.1^2) at each function call.

It assesses the stability of the Shamir optimizer by computing the mean and
variance of the objective function over the last 50 iterations.

The script generates:
1. A plot of noisy f(x) vs. iterations for the Shamir optimizer.
2. A plot of f(x) vs. function evaluations for both optimizers.
3. A summary table with performance and stability metrics.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from experiments import run_shamir, run_nelder_mead

def main():
    """Main function to run the experiment."""
    # 1. Define experiment parameters
    d = 5
    x_star = np.ones(d)
    
    # Create a seeded random number generator for the noise
    noise_rng = np.random.default_rng(42)
    
    def noisy_quadratic(x: np.ndarray) -> float:
        """The noisy quadratic objective function."""
        noise = noise_rng.normal(0, 0.1)
        return np.linalg.norm(x - x_star)**2 + noise

    # Use a random initial point for a more informative experiment
    x0_rng = np.random.default_rng(123)
    x0 = x0_rng.normal(size=d, scale=3)

    shamir_iterations = 800
    nelder_mead_maxiter = 800

    # 2. Run experiments
    print("Running experiments...")
    shamir_result = run_shamir(
        f=noisy_quadratic,
        x0=x0,
        step_size=0.01,
        delta=0.1,
        iterations=shamir_iterations,
        random_state=42,
        log_every=1
    )

    nelder_mead_result = run_nelder_mead(
        f=noisy_quadratic,
        x0=x0,
        maxiter=nelder_mead_maxiter
    )
    print("Experiments finished.")

    # 3. Compute stability metrics for Shamir
    last_50_f_hist = shamir_result['f_hist'][-50:]
    mean_last50 = np.mean(last_50_f_hist)
    var_last50 = np.var(last_50_f_hist)

    # 4. Create and print pandas table
    data = [
        {
            'method': 'Shamir',
            'final_f': shamir_result['final_f'],
            'mean_last50': mean_last50,
            'var_last50': var_last50,
            'nfev': shamir_result['nfev']
        },
        {
            'method': 'Nelder-Mead',
            'final_f': nelder_mead_result['final_f'],
            'mean_last50': np.nan,
            'var_last50': np.nan,
            'nfev': nelder_mead_result['nfev']
        }
    ]
    df = pd.DataFrame(data)
    print("\n--- Comparison ---")
    print(df.to_string())

    # 5. Save the table
    table_filename = "noisy_quadratic_experiment_results.csv"
    df.to_csv(table_filename, index=False)
    print(f"\nResults table saved to {table_filename}")

    # 6. Generate plots
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: f(x) vs iterations (Shamir)
    ax1.plot(shamir_result['f_hist'], color='b', alpha=0.7, label='Noisy f(x)')
    # Add a moving average to show the trend
    f_hist_series = pd.Series(shamir_result['f_hist'])
    moving_avg = f_hist_series.rolling(window=50).mean()
    ax1.plot(moving_avg, color='r', label='Moving Average (50 iter)')
    ax1.set_title("Shamir: Noisy f(x) vs. Iterations", fontsize=14)
    ax1.set_xlabel("Iterations", fontsize=12)
    ax1.set_ylabel("f(x)", fontsize=12)
    ax1.legend()
    ax1.set_yscale('log')

    # Plot 2: f(x) vs function evaluations
    shamir_nfev_hist = [3 * (i + 1) for i in range(len(shamir_result['f_hist']))]
    ax2.plot(shamir_nfev_hist, shamir_result['f_hist'], label='Shamir (raw)', color='b', alpha=0.3)
    ax2.plot(shamir_nfev_hist, moving_avg, label='Shamir (smoothed)', color='b')

    f0 = noisy_quadratic(x0)
    ax2.plot(
        [1, nelder_mead_result['nfev']],
        [f0, nelder_mead_result['final_f']],
        'o-',
        label='Nelder-Mead',
        color='r'
    )

    ax2.set_title("f(x) vs. Function Evaluations", fontsize=14)
    ax2.set_xlabel("Number of Function Evaluations (nfev)", fontsize=12)
    ax2.set_ylabel("f(x)", fontsize=12)
    ax2.set_yscale('log')
    ax2.legend()

    fig.tight_layout()
    plt.savefig("noisy_quadratic_experiment.png")
    print(f"Plots saved to noisy_quadratic_experiment.png")
    plt.show()


if __name__ == '__main__':
    main()
