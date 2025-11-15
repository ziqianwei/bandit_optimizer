# GEMINI.md

project: shamir2p
purpose: >
  Develop and benchmark an open-source implementation of Shamir’s (2017) two-point
  feedback algorithm for zero-order convex optimization, with a GenAI-assisted
  workflow (Gemini CLI + optional Claude Code).

context:
  - Course: BIOSTAT 615 — High-Performance Computing for Biostatistics (Fall 2025)
  - Author: Ziqian Wei (weizq@umich.edu)
  - Outputs: Python implementation, examples, convergence plots, dev_log of AI assists

include:
  - core.py
  - baselines.py
  - utils/*.py
  - examples/*.py
  - notebooks/*.ipynb
  - README.md
  - dev_log.md

guidelines: |
  - Use numpy-only for the core optimizer; vectorize when reasonable.
  - Implement two-point gradient estimator with unit-sphere directions.
  - Support constant or scheduled step_size and delta.
  - Optional L2-ball projection for constrained problems.
  - Ensure reproducibility via np.random.Generator(seed).
  - Compare against SciPy Nelder–Mead; track nfev and convergence.
  - Log every GenAI interaction (prompt + summary) in dev_log.md.

style: |
  - Numpy-style docstrings with parameter/returns sections.
  - Clear names: two_point_optimizer, project_l2_ball, _unit_sphere.
  - Matplotlib plots with titles, axis labels, and grid.

