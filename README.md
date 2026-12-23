# Data-Sufficient Off-Policy Reinforcement Learning for Uniform Feedback Synchronization of Complex Networks Under DoS Attacks

Reproducible Python benchmark suite for the *Science China Information Sciences (SCIS)* Letter manuscript (`SCIS-2026-2037`) by Xianya Wuliu, Taotao Hu, Qiankun Song, and Miaomiao Shi.

## Overview

This repository provides the complete simulation, learning, certification, and figure-generation pipeline for decentralized uniform-gain synchronization of unknown-dynamics complex dynamical networks (CDNs) under denial-of-service (DoS) attacks:

- **Decoupled modal off-policy RL with coupling compensation**: Separates normal communication windows (`sigma = 0`) from DoS outages (`u_i = 0`) and compensates known inter-agent Laplacian coupling inside the integral Bellman equation so all `N` modes share the exact same nominal synthesis target.
- **Non-redundant `svec` regression & PE rank guarding**: Eliminates symmetric duplicate columns via the duplication matrix `D_n` (`vec(P) = D_n svec(P)`), enforces `rank(Theta_M) = d` and dimensionless conditioning `rho_M = sigma_min / sigma_max >= epsilon_r`, and screens strict positive definiteness `lambda_min(P_hat) >= epsilon_I`.
- **Offline switched Lyapunov certification & baselines**: Verifies Theorem 1 exponential synchronization bounds `(alpha, beta, kappa_s, h, eta)` and benchmarks against Mixed all-interval training, Unguarded OLS, Known-`(A, B)` LQR, and Known-`(A, B)` Switched LMI DoS control.

## Repository Structure

| File / Folder | Description | Paper Correspondence |
|---|---|---|
| `make_topology.py` | 12- and 20-agent topologies and 4 switching DoS realizations | Appendix C.2, Fig. 1(a), Fig. G1 |
| `collect_data.py` | 4D double-integrator agent model, DoS scheduler, normal-window isolation | Appendix C.1, Appendix E.1, Appendix G.1 |
| `learn_common_gain.py` | Duplication matrix `D_n`, `svec` Bellman regression, rank guard, SPD screening | Appendix E.2–E.3, Algorithm E1 |
| `run_closed_loop.py` | Decentralized execution, Theorem 1 certificate verification, LQR & Switched LMI baselines | Appendix D, Appendix F, Appendix G.1–G.2 |
| `test_stage0.py` | Unit tests verifying algebraic identities, Riccati residuals, and `N=6` closed-loop convergence | Quick verification |
| `run_all_experiments.py` | Full 20-seed benchmarks (`N=12, 20`), blackout ablation, 240-run duty-cycle sweep, 23-run sensitivity | Appendix G.1–G.3, Tables G1–G2 |
| `generate_figures.py` | Generates 600 dpi vector PDF figures (`fig1.pdf`, `fig_F1.pdf`–`fig_F4.pdf`) | Letter Fig. 1, Supplement Figs. G1–G4 |
| `results/` | Precomputed benchmark outputs (`summary.json`, `plot_data.npz`) | Tables G1–G2 |
| `figures/` | Generated publication vector figures (`fig1.pdf`, `fig_F1.pdf`–`fig_F4.pdf`) | Letter & Supplement |

## Installation

Python 3.10+ is recommended. Install dependencies via:

```bash
pip install -r requirements.txt
```

## Reproducing Results

Run the unit tests, full benchmark suite, and vector figure generation from the repository root:

```bash
python test_stage0.py
python -u run_all_experiments.py
python generate_figures.py
```

## License

Released under the [MIT License](LICENSE).
