"""
Experiment on a simple quadratic function.

This script runs the Shamir and Nelder-Mead optimizers on the function
f(x) = ||x - x*||^2, where d=5 and x* is a vector of 2s.

It records and prints the final function value, distance to the optimum,
and the number of function evaluations. It also generates two plots:
1. f(x) vs. iterations for the Shamir optimizer.
2. f(x) vs. function evaluations for both optimizers.

Finally, it prints a summary table using pandas.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from experiments import run_shamir, run_nelder_mead

def main():
    """Main function to run the experiment."""
    # 1. Define experiment parameters
    d = 5
    x_star = np.ones(d) * 2
    
    def quadratic(x: np.ndarray) -> float:
        """The quadratic objective function."""
        return np.linalg.norm(x - x_star)**2

    x0 = np.zeros(d)
    shamir_iterations = 500
    nelder_mead_maxiter = 500

    # 2. Run experiments
    print("Running experiments...")
    shamir_result = run_shamir(
        f=quadratic,
        x0=x0,
        step_size=0.01,
        delta=0.05,
        iterations=shamir_iterations,
        l2_radius=10,
        random_state=42,
        log_every=1  # Log every iteration for a smooth curve
    )

    nelder_mead_result = run_nelder_mead(
        f=quadratic,
        x0=x0,
        maxiter=nelder_mead_maxiter
    )
    print("Experiments finished.")

    # 3. Calculate metrics
    shamir_dist = np.linalg.norm(shamir_result['final_x'] - x_star)
    nelder_mead_dist = np.linalg.norm(nelder_mead_result['final_x'] - x_star)

    # 4. Create pandas table
    data = [
        {
            'method': 'Shamir',
            'final_f': shamir_result['final_f'],
            'distance_to_xstar': shamir_dist,
            'nfev': shamir_result['nfev']
        },
        {
            'method': 'Nelder-Mead',
            'final_f': nelder_mead_result['final_f'],
            'distance_to_xstar': nelder_mead_dist,
            'nfev': nelder_mead_result['nfev']
        }
    ]
    df = pd.DataFrame(data)
    print("\n--- Comparison ---")
    print(df.to_string())

    # Save the table to a CSV file
    table_filename = "quadratic_experiment_results.csv"
    df.to_csv(table_filename, index=False)
    print(f"\nResults table saved to {table_filename}")

    # 5. Generate plots
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: f(x) vs. iterations (Shamir)
    ax1.plot(shamir_result['f_hist'], color='b')
    ax1.set_title("Shamir: f(x) vs. Iterations", fontsize=14)
    ax1.set_xlabel("Iterations", fontsize=12)
    ax1.set_ylabel("f(x)", fontsize=12)
    ax1.set_yscale('log')

    # Plot 2: f(x) vs. function evaluations
    # Shamir nfev calculation: 2 for gradient + 1 for logging per iteration
    shamir_nfev_hist = [3 * (i + 1) for i in range(len(shamir_result['f_hist']))]
    ax2.plot(shamir_nfev_hist, shamir_result['f_hist'], label='Shamir', color='b')

    # Nelder-Mead plot: a line from start to finish
    f0 = quadratic(x0)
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
    plt.savefig("quadratic_experiment.png")
    print("\nPlots saved to quadratic_experiment.png")
    plt.show()


if __name__ == '__main__':
    main()
