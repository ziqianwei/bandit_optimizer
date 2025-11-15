"""
Experiment on the absolute value function.

This script runs the Shamir and Nelder-Mead optimizers on the function
f(x) = sum(|x_i|), where d=5. This function is convex but not
differentiable at the origin.

It records and prints the final function value and the number of function
evaluations. It also generates two plots:
1. f(x) vs. iterations for the Shamir optimizer.
2. f(x) vs. function evaluations for both optimizers.

Finally, it prints a summary table and highlights any numerical issues
encountered by the Nelder-Mead optimizer.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from experiments import run_shamir, run_nelder_mead

def main():
    """Main function to run the experiment."""
    # 1. Define experiment parameters
    d = 5
    
    def absolute_value(x: np.ndarray) -> float:
        """The absolute value objective function."""
        return np.sum(np.abs(x))

    # x0 is chosen randomly, as starting at the optimum (zeros)
    # would not be an interesting test for the optimizers.
    rng = np.random.default_rng(42)
    x0 = rng.normal(size=d, scale=5)

    shamir_iterations = 500
    nelder_mead_maxiter = 500

    # 2. Run experiments
    print("Running experiments...")
    shamir_result = run_shamir(
        f=absolute_value,
        x0=x0,
        step_size=0.01,
        delta=0.05,
        iterations=shamir_iterations,
        random_state=42,
        log_every=1
    )

    nelder_mead_result = run_nelder_mead(
        f=absolute_value,
        x0=x0,
        maxiter=nelder_mead_maxiter
    )
    print("Experiments finished.")

    # 3. Create and print pandas table
    data = [
        {
            'method': 'Shamir',
            'final_f': shamir_result['final_f'],
            'nfev': shamir_result['nfev']
        },
        {
            'method': 'Nelder-Mead',
            'final_f': nelder_mead_result['final_f'],
            'nfev': nelder_mead_result['nfev']
        }
    ]
    df = pd.DataFrame(data)
    print("\n--- Comparison ---")
    print(df.to_string())

    # 4. Highlight Nelder-Mead issues
    print("\n--- Nelder-Mead Convergence ---")
    print(f"Success: {nelder_mead_result['success']}")
    print(f"Message: {nelder_mead_result['message']}")
    if not nelder_mead_result['success']:
        print("Note: Nelder-Mead failed to converge, which can occur with non-differentiable functions.")

    # 5. Save the table
    table_filename = "absolute_experiment_results.csv"
    df.to_csv(table_filename, index=False)
    print(f"\nResults table saved to {table_filename}")

    # 6. Generate plots
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: f(x) vs iterations (Shamir)
    ax1.plot(shamir_result['f_hist'], color='b')
    ax1.set_title("Shamir: f(x) vs. Iterations", fontsize=14)
    ax1.set_xlabel("Iterations", fontsize=12)
    ax1.set_ylabel("f(x)", fontsize=12)
    ax1.set_yscale('log')

    # Plot 2: f(x) vs function evaluations
    shamir_nfev_hist = [3 * (i + 1) for i in range(len(shamir_result['f_hist']))]
    ax2.plot(shamir_nfev_hist, shamir_result['f_hist'], label='Shamir', color='b')

    f0 = absolute_value(x0)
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
    plt.savefig("absolute_experiment.png")
    print(f"Plots saved to absolute_experiment.png")
    plt.show()


if __name__ == '__main__':
    main()