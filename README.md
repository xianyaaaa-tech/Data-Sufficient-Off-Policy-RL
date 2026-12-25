# Rank-Guarded Off-Policy Reinforcement Learning for Uniform Feedback Synchronization of Complex Networks Under DoS Attacks

**English** | [中文](#中文版)

Reproducible Python benchmark suite for the *Science China Information Sciences (SCIS)* Letter manuscript (`SCIS-2026-2037`) by Xianya Wuliu, Taotao Hu, Qiankun Song, and Miaomiao Shi.

> **Note on Repository Naming**: This repository retains its original URL slug (`Data-Sufficient-Off-Policy-RL`) for permanent link stability and hosts the official code for the revised manuscript titled *Rank-Guarded Off-Policy Reinforcement Learning for Uniform Feedback Synchronization of Complex Networks Under DoS Attacks*.

## Overview

This repository provides the complete simulation, learning, certification, and figure-generation pipeline for decentralized uniform-gain synchronization of unknown-dynamics complex dynamical networks (CDNs) under denial-of-service (DoS) attacks:

- **Decoupled modal off-policy RL with coupling compensation**: Separates normal communication windows (`sigma = 0`) from DoS outages (`u_i = 0`) and compensates known inter-agent Laplacian coupling inside the integral Bellman equation so all `N` modes share the exact same nominal synthesis target.
- **Non-redundant `svec` regression & PE rank guarding**: Eliminates symmetric duplicate columns via the duplication matrix `D_n` (`vec(P) = D_n svec(P)`), enforces `rank(Theta_M) = d` and dimensionless conditioning `rho_M = sigma_min / sigma_max >= epsilon_r`, and screens strict positive definiteness `lambda_min(P_hat) >= epsilon_I`.
- **Offline switched Lyapunov certification & baselines**: Verifies Theorem 1 exponential synchronization bounds `(alpha, beta, kappa_s, h, eta)` and benchmarks against Mixed all-interval training, Unguarded OLS, Known-`(A, B)` LQR, and Known-`(A, B)` Switched LMI DoS control.

## Repository Structure

| File / Folder | Description | Paper Correspondence |
|---|---|---|
| `make_topology.py` | 12- and 20-agent topologies and 4 switching DoS realizations | Appendix C.2, Figure 1(a), Figure G1 |
| `collect_data.py` | 4D double-integrator agent model, DoS scheduler, normal-window isolation | Appendix C.1, Appendix E.1, Appendix G.1 |
| `learn_common_gain.py` | Duplication matrix `D_n`, `svec` Bellman regression, rank guard, SPD screening | Appendix E.2–E.3, Algorithm E1 |
| `run_closed_loop.py` | Decentralized execution, Theorem 1 certificate verification, LQR & Switched LMI baselines | Appendix D, Appendix F, Appendix G.1–G.2 |
| `test_stage0.py` | Unit tests verifying algebraic identities, Riccati residuals, and `N=6` closed-loop convergence | Quick verification |
| `run_all_experiments.py` | Full 20-seed benchmarks (`N=12, 20`), blackout ablation, 240-run duty-cycle sweep, 23-run sensitivity | Appendix G.1–G.3, Tables G1–G2 |
| `generate_figures.py` | Generates 600 dpi vector PDF figures (`fig1.pdf`, `fig_F1.pdf`–`fig_F4.pdf`) | Letter Figure 1, Supplement Figures G1–G4 |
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

---

## 中文版

**中文** | [English](#rank-guarded-off-policy-reinforcement-learning-for-uniform-feedback-synchronization-of-complex-networks-under-dos-attacks)

面向 *Science China Information Sciences (SCIS)* Letter 论文（编号 `SCIS-2026-2037`，作者：Xianya Wuliu、Taotao Hu、Qiankun Song、Miaomiao Shi）的可复现 Python 基准测试套件。

> **仓库命名说明**：为保持引用链接稳定，本仓库保留最初创建的路径名称 `Data-Sufficient-Off-Policy-RL`，对应修订后论文题目 *Rank-Guarded Off-Policy Reinforcement Learning for Uniform Feedback Synchronization of Complex Networks Under DoS Attacks*。

## 概述

本仓库提供拒绝服务（DoS）攻击下未知动力学复杂动态网络（CDN）分散式统一增益同步的完整仿真、学习、认证与作图流程：

- **解耦模态离策略强化学习 + 耦合补偿**：将正常通信窗口（`sigma = 0`）与 DoS 中断（`u_i = 0`）分离，并在积分 Bellman 方程中对已知的智能体间 Laplacian 耦合进行补偿，使全部 `N` 个模态共享完全相同的标称综合目标。
- **无冗余 `svec` 回归与 PE 秩守护**：利用重复矩阵 `D_n`（`vec(P) = D_n svec(P)`）消除对称重复列，强制 `rank(Theta_M) = d` 与无量纲条件数 `rho_M = sigma_min / sigma_max >= epsilon_r`，并筛选严格正定性 `lambda_min(P_hat) >= epsilon_I`。
- **离线切换 Lyapunov 认证与基线对比**：验证定理 1 的指数同步界 `(alpha, beta, kappa_s, h, eta)`，并与混合全区间训练、无守护 OLS、已知 `(A, B)` 的 LQR 以及已知 `(A, B)` 的切换 LMI DoS 控制进行基准对比。

## 仓库结构

| 文件 / 文件夹 | 说明 | 论文对应位置 |
|---|---|---|
| `make_topology.py` | 12 与 20 智能体拓扑及 4 种切换 DoS 实现 | 附录 C.2，图 1(a)，图 G1 |
| `collect_data.py` | 4 维双积分器智能体模型、DoS 调度器、正常窗口隔离 | 附录 C.1，附录 E.1，附录 G.1 |
| `learn_common_gain.py` | 重复矩阵 `D_n`、`svec` Bellman 回归、秩守护、SPD 筛选 | 附录 E.2–E.3，算法 E1 |
| `run_closed_loop.py` | 分散式执行、定理 1 认证验证、LQR 与切换 LMI 基线 | 附录 D，附录 F，附录 G.1–G.2 |
| `test_stage0.py` | 单元测试：代数恒等式、Riccati 残差及 `N=6` 闭环收敛性 | 快速验证 |
| `run_all_experiments.py` | 完整 20 种子基准（`N=12, 20`）、中断消融、240 次占空比扫描、23 次敏感性分析 | 附录 G.1–G.3，表 G1–G2 |
| `generate_figures.py` | 生成 600 dpi 矢量 PDF 图（`fig1.pdf`、`fig_F1.pdf`–`fig_F4.pdf`） | 正文图 1，补充材料图 G1–G4 |
| `results/` | 预计算的基准输出（`summary.json`、`plot_data.npz`） | 表 G1–G2 |
| `figures/` | 已生成的发表级矢量图（`fig1.pdf`、`fig_F1.pdf`–`fig_F4.pdf`） | 正文与补充材料 |

## 安装

推荐使用 Python 3.10 及以上版本，通过以下命令安装依赖：

```bash
pip install -r requirements.txt
```

## 复现结果

在仓库根目录下依次运行单元测试、完整基准套件和矢量图生成：

```bash
python test_stage0.py
python -u run_all_experiments.py
python generate_figures.py
```

## 许可证

基于 [MIT License](LICENSE) 发布。
