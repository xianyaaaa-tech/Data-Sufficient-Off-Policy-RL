"""SCIS-2026-2037 全量实验主控脚本（对应论文 Fig. 1 与补充材料 Appendix F Figs. F1-F4 / Tables F1-F2）。

包含五大实验模块：
1. Stage 1 & 3 (N=12, 20 seeds): 5 种对比方法基准测试（Proposed / Mixed / Unguarded / Nominal LQR / Du et al. [3]）；
2. Stage 4 (N=20, 20 seeds): 大规模网络计算耗时与学习精度扩展性测试；
3. Stage 2 (run_rank_guard_ablation): 高强度 DoS 下 PE 秩保护冻结 vs 无保护发散消融对比（对应 Letter Fig. 1(c)）；
4. Stage 3b (run_duty_cycle_sweep): 不同 DoS 占空比 tau0 与频率 N0 的 240 组蒙特卡洛鲁棒性扫描（对应 Letter Fig. 1(d)）；
5. Stage 4b (run_sensitivity_study): Q/R、初值 K0 扰动、折扣因子 gamma 与窗口 Delta_t 超参数敏感性（对应 Table F2 & Fig. F4）。
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from collect_data import (
    DoSSchedule,
    build_4d_agent_model,
    collect_exploratory_data,
    generate_dos_schedule,
)
from learn_common_gain import (
    WindowMomentCache,
    build_window_cache,
    run_policy_iteration,
)
from make_topology import build_network_topologies
from run_closed_loop import (
    compute_nominal_lqr_gain,
    compute_switched_lmi_gain,
    simulate_closed_loop,
    verify_theorem1_certificate,
)


RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _stats(arr: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(a)), "std": float(np.std(a, ddof=1) if len(a) > 1 else 0.0)}


def run_benchmark_suite(
    N: int,
    num_seeds: int = 20,
    tau0: float = 0.35,
    N0: float = 1.0,
    varsigma: float = 0.1,
    T_learn: float = 12.0,
    T_sim: float = 20.0,
    dt: float = 0.001,
    delta_t: float = 0.02,
    epsilon_r: float = 1e-6,
    epsilon_I: float = 1e-3,
) -> dict:
    """Run num_seeds Monte Carlo benchmark for Proposed and baselines on N-node 4D network."""
    A, B, Gamma, mu, K0 = build_4d_agent_model()
    n, m = A.shape[0], B.shape[1]
    Q = np.eye(n)
    R = 10.0 * np.eye(m)
    gamma = 0.1

    topos = build_network_topologies(N)
    s_ref = np.zeros(n, dtype=float)
    K_nom, _ = compute_nominal_lqr_gain(A, B, Q, R, gamma)

    methods = ["proposed", "mixed", "unguarded", "nominal_lqr", "switched_lmi"] if N == 12 else ["proposed"]
    records: dict[str, dict[str, list]] = {
        meth: {
            "final_error": [],
            "ise": [],
            "conv_time": [],
            "time_ms": [],
            "total_time_s": [],
            "r_BE": [],
            "r_SPD": [],
            "r_PK": [],
            "min_eig_P": [],
            "rho_M": [],
            "proj_trig": [],
            "accepted_updates": [],
        }
        for meth in methods
    }

    rep_data = {}

    for seed in range(num_seeds):
        rng = np.random.default_rng(1000 + seed)
        e0_learn = rng.normal(0.0, 1.5, size=(N, n))
        e0_eval = rng.normal(0.0, 2.0, size=(N, n))
        sched_learn = generate_dos_schedule(T_learn, tau0, N0, varsigma, rng)
        sched_eval = generate_dos_schedule(T_sim, tau0, N0, varsigma, rng)

        ds = collect_exploratory_data(
            topos, A, B, Gamma, mu, K0, sched_learn, T_learn=T_learn, dt=dt, delta_t=delta_t, rng=rng, e0=e0_learn
        )

        # 基线 1（本文方法 Proposed）：仅用正常窗口 + 耦合补偿 svec 回归 + PE 秩保护 + SPD 投影（未知 A, B）
        cache_prop = build_window_cache(
            ds, gamma=gamma, eigenvalues0=topos[0].eigenvalues, Gamma=Gamma, mu=mu, include_attack_windows=False
        )
        res_prop = run_policy_iteration(
            cache_prop, Q, R, K0, B_verify=B, use_rank_guard=True, use_spd_projection=True,
            epsilon_r=epsilon_r, epsilon_I=epsilon_I,
        )
        cl_prop = simulate_closed_loop(topos, A, B, Gamma, mu, res_prop.K_final, sched_eval, e0_eval, s_ref, T=T_sim, dt=dt)

        records["proposed"]["final_error"].append(cl_prop.final_error)
        records["proposed"]["ise"].append(cl_prop.ise)
        records["proposed"]["conv_time"].append(cl_prop.convergence_time_95pct)
        records["proposed"]["time_ms"].append(res_prop.mean_iter_time_ms)
        records["proposed"]["total_time_s"].append(res_prop.total_learn_time_s)
        records["proposed"]["r_BE"].append(res_prop.bellman_residual)
        records["proposed"]["r_SPD"].append(res_prop.spd_residual)
        records["proposed"]["r_PK"].append(res_prop.P_K_consistency_error)
        records["proposed"]["min_eig_P"].append(float(np.min(np.linalg.eigvalsh(res_prop.P_spd))))
        records["proposed"]["rho_M"].append(res_prop.rank_ratio)
        records["proposed"]["proj_trig"].append(float(res_prop.projection_triggered))
        records["proposed"]["accepted_updates"].append(float(res_prop.accepted_updates))

        if seed == 0:
            cert0 = verify_theorem1_certificate(
                topos, A, B, Gamma, mu, Q, R, gamma, res_prop.P_spd, res_prop.K_final, N0=N0, tau0=tau0
            )
            rep_data["proposed"] = {
                "cl": cl_prop,
                "res": res_prop,
                "cert": cert0,
                "schedule": sched_eval,
                "topos": topos,
                "ds": ds,
            }

        if N == 12:
            # 基线 2（全时段混训 Mixed）：不剔除 DoS 攻击区间 (include_attack_windows=True)，且关闭保护与投影
            # 目的：验证 DoS 零输入攻击数据混入 Bellman 方程会污染回归，导致 P 不定且闭环发散（对应 Letter Fig.1(b) 红线）
            cache_mix = build_window_cache(
                ds, gamma=gamma, eigenvalues0=topos[0].eigenvalues, Gamma=Gamma, mu=mu, include_attack_windows=True
            )
            res_mix = run_policy_iteration(
                cache_mix, Q, R, K0, B_verify=B, use_rank_guard=False, use_spd_projection=False,
                epsilon_r=epsilon_r, epsilon_I=epsilon_I,
            )
            cl_mix = simulate_closed_loop(topos, A, B, Gamma, mu, res_mix.K_final, sched_eval, e0_eval, s_ref, T=T_sim, dt=dt)
            records["mixed"]["final_error"].append(cl_mix.final_error)
            records["mixed"]["ise"].append(cl_mix.ise)
            records["mixed"]["conv_time"].append(cl_mix.convergence_time_95pct)
            records["mixed"]["time_ms"].append(res_mix.mean_iter_time_ms)
            records["mixed"]["total_time_s"].append(res_mix.total_learn_time_s)
            records["mixed"]["r_BE"].append(res_mix.bellman_residual)
            records["mixed"]["r_SPD"].append(res_mix.spd_residual)
            records["mixed"]["r_PK"].append(res_mix.P_K_consistency_error)
            records["mixed"]["min_eig_P"].append(float(np.min(np.linalg.eigvalsh(res_mix.P_spd))))
            records["mixed"]["rho_M"].append(res_mix.rank_ratio)
            records["mixed"]["proj_trig"].append(0.0)
            records["mixed"]["accepted_updates"].append(float(res_mix.accepted_updates))

            # 基线 3（无秩保护普通最小二乘 Unguarded OLS）：虽隔离了攻击窗口，但仅取前 1 窗 (M=12 < d=18 欠秩病态)
            # 且关闭 PE 秩保护与 SPD 投影，用于验证缺失秩保护和正定投影时奇异系统会爆出巨大误差（对应 Letter Fig.1(b) 紫线）
            cache_ung = build_window_cache(
                ds, gamma=gamma, eigenvalues0=topos[0].eigenvalues, Gamma=Gamma, mu=mu,
                include_attack_windows=False, max_windows=1,
            )
            res_ung = run_policy_iteration(
                cache_ung, Q, R, K0, B_verify=B, use_rank_guard=False, use_spd_projection=False,
                epsilon_r=epsilon_r, epsilon_I=epsilon_I, max_iters=6,
            )
            cl_ung = simulate_closed_loop(topos, A, B, Gamma, mu, res_ung.K_final, sched_eval, e0_eval, s_ref, T=T_sim, dt=dt)
            records["unguarded"]["final_error"].append(cl_ung.final_error)
            records["unguarded"]["ise"].append(cl_ung.ise)
            records["unguarded"]["conv_time"].append(cl_ung.convergence_time_95pct)
            records["unguarded"]["time_ms"].append(res_ung.mean_iter_time_ms)
            records["unguarded"]["total_time_s"].append(res_ung.total_learn_time_s)
            records["unguarded"]["r_BE"].append(res_ung.bellman_residual)
            records["unguarded"]["r_SPD"].append(res_ung.spd_residual)
            records["unguarded"]["r_PK"].append(res_ung.P_K_consistency_error)
            records["unguarded"]["min_eig_P"].append(float(np.min(np.linalg.eigvalsh(res_ung.P_spd))))
            records["unguarded"]["rho_M"].append(res_ung.rank_ratio)
            records["unguarded"]["proj_trig"].append(0.0)
            records["unguarded"]["accepted_updates"].append(float(res_ung.accepted_updates))

            # 基线 4（标称最优控制 Nominal LQR，已知 A, B）：作为“理论上限参考标尺 (Oracle)”对比本文无模型学习的精度损失
            t0_nom = time.perf_counter()
            K_n_eval, P_n_eval = compute_nominal_lqr_gain(A, B, Q, R, gamma)
            t_nom_ms = (time.perf_counter() - t0_nom) * 1000.0
            cl_nom = simulate_closed_loop(topos, A, B, Gamma, mu, K_n_eval, sched_eval, e0_eval, s_ref, T=T_sim, dt=dt)
            records["nominal_lqr"]["final_error"].append(cl_nom.final_error)
            records["nominal_lqr"]["ise"].append(cl_nom.ise)
            records["nominal_lqr"]["conv_time"].append(cl_nom.convergence_time_95pct)
            records["nominal_lqr"]["time_ms"].append(t_nom_ms)
            records["nominal_lqr"]["total_time_s"].append(t_nom_ms / 1000.0)
            records["nominal_lqr"]["r_BE"].append(float("nan"))
            records["nominal_lqr"]["r_SPD"].append(float("nan"))
            records["nominal_lqr"]["r_PK"].append(float("nan"))
            records["nominal_lqr"]["min_eig_P"].append(float(np.min(np.linalg.eigvalsh(P_n_eval))))
            records["nominal_lqr"]["rho_M"].append(float("nan"))
            records["nominal_lqr"]["proj_trig"].append(0.0)
            records["nominal_lqr"]["accepted_updates"].append(1.0)

            # 基线 5（传统已知模型 DoS 切换 LMI 抗攻击控制器，已知 A, B, L_sigma, Gamma, mu）：
            # 严格求解共同二次切换 LMI，保障 alpha_LMI=0.65, beta_LMI=0.75，与本文无需 (A, B) 的学习控制器同台对比
            t0_lmi = time.perf_counter()
            K_lmi_eval, P_lmi_eval = compute_switched_lmi_gain(A, B, Gamma, mu, topos, alpha_lmi=0.65, beta_lmi=0.75)
            t_lmi_ms = (time.perf_counter() - t0_lmi) * 1000.0
            cl_lmi = simulate_closed_loop(
                topos, A, B, Gamma, mu, K_lmi_eval, sched_eval, e0_eval, s_ref, T=T_sim, dt=dt,
            )
            records["switched_lmi"]["final_error"].append(cl_lmi.final_error)
            records["switched_lmi"]["ise"].append(cl_lmi.ise)
            records["switched_lmi"]["conv_time"].append(cl_lmi.convergence_time_95pct)
            records["switched_lmi"]["time_ms"].append(t_lmi_ms)
            records["switched_lmi"]["total_time_s"].append(t_lmi_ms / 1000.0)
            records["switched_lmi"]["r_BE"].append(float("nan"))
            records["switched_lmi"]["r_SPD"].append(float("nan"))
            records["switched_lmi"]["r_PK"].append(float("nan"))
            records["switched_lmi"]["min_eig_P"].append(float(np.min(np.linalg.eigvalsh(P_lmi_eval))))
            records["switched_lmi"]["rho_M"].append(float("nan"))
            records["switched_lmi"]["proj_trig"].append(0.0)
            records["switched_lmi"]["accepted_updates"].append(1.0)

            if seed == 0:
                rep_data["mixed"] = cl_mix
                rep_data["unguarded"] = cl_ung
                rep_data["nominal_lqr"] = cl_nom
                rep_data["switched_lmi"] = cl_lmi

    summary = {meth: {k: _stats(v) for k, v in m_rec.items()} for meth, m_rec in records.items()}
    return {"summary": summary, "records": records, "rep": rep_data}


def run_rank_guard_ablation(epsilon_r: float = 1e-6) -> dict:
    """Stage 2: High-intensity DoS rank-guard ablation comparing guarded vs unguarded online updates."""
    A, B, Gamma, mu, K0 = build_4d_agent_model()
    n, m = A.shape[0], B.shape[1]
    Q, R, gamma = np.eye(n), 10.0 * np.eye(m), 0.1
    N = 12
    topos = build_network_topologies(N)
    rng = np.random.default_rng(77)

    # Severe DoS schedule: brief initial normal window [0, 0.03] (1 window -> M=12 < d=18),
    # then heavy DoS blackout [0.03, 5.20], followed by recovery normal interval [5.20, 10.0]
    intervals = np.array([
        [0.03, 2.50],
        [2.51, 5.20],
    ], dtype=float)
    topo_idx = np.array([3, 4], dtype=int)
    sched = DoSSchedule(intervals=intervals, topo_indices=topo_idx, tau0=0.52, N0=0.2, varsigma=0.5)

    T_ep = 10.0
    dt = 0.001
    delta_t = 0.02
    ds = collect_exploratory_data(topos, A, B, Gamma, mu, K0, sched, T_learn=T_ep, dt=dt, delta_t=delta_t, rng=rng)
    cache_full = build_window_cache(
        ds, gamma=gamma, eigenvalues0=topos[0].eigenvalues, Gamma=Gamma, mu=mu, include_attack_windows=False
    )
    normal_starts = ds.window_starts[ds.window_is_normal]
    normal_times = ds.t[normal_starts] + delta_t

    checkpoints = np.arange(0.5, T_ep + 1e-9, 0.5)
    guarded_dK, unguarded_dK = [], []
    guarded_rho, guarded_rank = [], []
    guarded_err, unguarded_err = [], []
    guarded_active = []

    K_g_prev = K0.copy()
    K_u_prev = K0.copy()
    e0_eval = rng.normal(0.0, 2.0, size=(N, n))
    sched_eval = DoSSchedule(np.array([[1.0, 2.0], [5.0, 6.0]]), np.array([2, 3]), 0.2, 0.2, 0.1)

    for tc in checkpoints:
        w_avail = int(np.sum(normal_times <= tc + 1e-9))
        m_avail = max(1, w_avail * N)
        sub_cache = WindowMomentCache(
            cache_full.phi[:m_avail],
            cache_full.int_xi_xi[:m_avail],
            cache_full.int_xi_vb[:m_avail],
            m_avail,
            n,
            m,
        )

        # Guarded update starting from K_g_prev (1-step or converged on available data)
        res_g = run_policy_iteration(
            sub_cache, Q, R, K_g_prev, B_verify=B, use_rank_guard=True, use_spd_projection=True,
            epsilon_r=epsilon_r, max_iters=8,
        )
        dK_g = float(np.linalg.norm(res_g.K_final - K_g_prev, ord="fro"))
        guarded_dK.append(dK_g)
        guarded_rho.append(res_g.rank_ratio)
        guarded_rank.append(res_g.rank)
        guarded_active.append(res_g.rank_guard_triggered_count > 0)
        K_g_prev = res_g.K_final.copy()

        # Unguarded update starting from K_u_prev (clipped only for closed-loop check if divergent)
        res_u = run_policy_iteration(
            sub_cache, Q, R, K_u_prev, B_verify=B, use_rank_guard=False, use_spd_projection=False,
            epsilon_r=epsilon_r, max_iters=1,
        )
        dK_u = float(np.linalg.norm(res_u.K_final - K_u_prev, ord="fro"))
        unguarded_dK.append(dK_u)
        K_u_prev = res_u.K_final.copy()

        # Evaluate closed-loop error at 10s with current gains
        cl_g = simulate_closed_loop(topos, A, B, Gamma, mu, K_g_prev, sched_eval, e0_eval, np.zeros(n), T=10.0, dt=0.002)
        cl_u = simulate_closed_loop(topos, A, B, Gamma, mu, np.clip(K_u_prev, -1e3, 1e3), sched_eval, e0_eval, np.zeros(n), T=10.0, dt=0.002)
        guarded_err.append(cl_g.final_error)
        unguarded_err.append(cl_u.final_error)

    return {
        "checkpoints": checkpoints,
        "guarded_dK": np.asarray(guarded_dK),
        "unguarded_dK": np.asarray(unguarded_dK),
        "guarded_rho": np.asarray(guarded_rho),
        "guarded_rank": np.asarray(guarded_rank),
        "guarded_active": np.asarray(guarded_active),
        "guarded_err": np.asarray(guarded_err),
        "unguarded_err": np.asarray(unguarded_err),
    }


def run_duty_cycle_sweep(num_seeds: int = 20) -> dict:
    """Stage 3b: Monte Carlo sweep over tau0 in {0.2, 0.4, 0.6, 0.7} and N0 in {1, 2, 4}."""
    A, B, Gamma, mu, K0 = build_4d_agent_model()
    n, m = A.shape[0], B.shape[1]
    Q, R, gamma = np.eye(n), 10.0 * np.eye(m), 0.1
    N = 12
    topos = build_network_topologies(N)
    s_ref = np.zeros(n)

    tau_list = [0.2, 0.4, 0.6, 0.7]
    N0_list = [1, 2, 4]
    out: dict[str, dict] = {}

    for tau0 in tau_list:
        for N0 in N0_list:
            key = f"tau{tau0}_N{N0}"
            errs, pass_pe, h_vals, norm_times = [], [], [], []
            for seed in range(num_seeds):
                rng = np.random.default_rng(5000 + int(tau0 * 100) * 100 + N0 * 30 + seed)
                sched_l = generate_dos_schedule(12.0, tau0, float(N0), 0.1, rng)
                sched_e = generate_dos_schedule(20.0, tau0, float(N0), 0.1, rng)
                ds = collect_exploratory_data(topos, A, B, Gamma, mu, K0, sched_l, T_learn=12.0, dt=0.002, delta_t=0.02, rng=rng)
                cache = build_window_cache(
                    ds, gamma=gamma, eigenvalues0=topos[0].eigenvalues, Gamma=Gamma, mu=mu, include_attack_windows=False
                )
                res = run_policy_iteration(cache, Q, R, K0, B_verify=B, use_rank_guard=True, use_spd_projection=True, epsilon_r=1e-6)
                cert = verify_theorem1_certificate(topos, A, B, Gamma, mu, Q, R, gamma, res.P_spd, res.K_final, N0=float(N0), tau0=tau0)
                cl = simulate_closed_loop(topos, A, B, Gamma, mu, res.K_final, sched_e, rng.normal(0, 2.0, (N, n)), s_ref, T=20.0, dt=0.002)

                errs.append(cl.final_error)
                pass_pe.append(float(res.rank == 18 and res.rank_ratio >= 1e-6))
                h_vals.append(cert.h_direct)
                norm_times.append(ds.normal_window_count * 0.02)

            out[key] = {
                "tau0": tau0,
                "N0": N0,
                "final_error": errs,
                "pe_pass_rate": float(np.mean(pass_pe)),
                "h_direct_mean": float(np.mean(h_vals)),
                "normal_time_mean": float(np.mean(norm_times)),
            }
    return out


def run_sensitivity_study() -> dict:
    """Stage 4: Sensitivity to Q, R, element-wise K0 perturbations, gamma, and Delta_t on N=12."""
    A, B, Gamma, mu, K0_base = build_4d_agent_model()
    n, m = A.shape[0], B.shape[1]
    N = 12
    topos = build_network_topologies(N)
    s_ref = np.zeros(n)

    rng = np.random.default_rng(9001)
    sched_l = generate_dos_schedule(12.0, 0.35, 1.0, 0.1, rng)
    sched_e = generate_dos_schedule(20.0, 0.35, 1.0, 0.1, rng)
    e0_learn = rng.normal(0.0, 1.5, size=(N, n))
    e0_eval = rng.normal(0.0, 2.0, size=(N, n))

    # 1. Q x R grid
    qr_grid = []
    ds_base = collect_exploratory_data(topos, A, B, Gamma, mu, K0_base, sched_l, T_learn=12.0, dt=0.001, delta_t=0.02, rng=np.random.default_rng(9002), e0=e0_learn)
    cache_base = build_window_cache(ds_base, gamma=0.1, eigenvalues0=topos[0].eigenvalues, Gamma=Gamma, mu=mu)
    for q_scale in [0.1, 1.0, 10.0]:
        for r_scale in [1.0, 10.0, 100.0]:
            Q_i, R_i = q_scale * np.eye(n), r_scale * np.eye(m)
            res = run_policy_iteration(cache_base, Q_i, R_i, K0_base, B_verify=B, epsilon_r=1e-6)
            cl = simulate_closed_loop(topos, A, B, Gamma, mu, res.K_final, sched_e, e0_eval, s_ref, T=20.0, dt=0.002)
            qr_grid.append({
                "q_scale": q_scale,
                "r_scale": r_scale,
                "iters": res.accepted_updates,
                "r_BE": res.bellman_residual,
                "r_PK": res.P_K_consistency_error,
                "pe_pass": bool(res.rank == 18 and res.rank_ratio >= 1e-6),
                "final_error": cl.final_error,
                "conv_time": cl.convergence_time_95pct,
            })

    # 2. K0 element-wise perturbations (-20%, -10%, 0%, +10%, +20%)
    k0_sens = []
    Q_def, R_def = np.eye(n), 10.0 * np.eye(m)
    for pct in [-0.20, -0.10, 0.0, 0.10, 0.20]:
        # Perturb all nonzero entries (plus slight asymmetric element perturbation)
        rng_p = np.random.default_rng(9100)
        signs = rng_p.choice([-1.0, 1.0], size=K0_base.shape)
        K0_pert = K0_base * (1.0 + pct) + (0.05 * pct * signs if pct != 0 else 0.0)
        ds_p = collect_exploratory_data(topos, A, B, Gamma, mu, K0_pert, sched_l, T_learn=12.0, dt=0.001, delta_t=0.02, rng=np.random.default_rng(9002), e0=e0_learn)
        c_p = build_window_cache(ds_p, gamma=0.1, eigenvalues0=topos[0].eigenvalues, Gamma=Gamma, mu=mu)
        res_p = run_policy_iteration(c_p, Q_def, R_def, K0_pert, B_verify=B, epsilon_r=1e-6)
        cl_p = simulate_closed_loop(topos, A, B, Gamma, mu, res_p.K_final, sched_e, e0_eval, s_ref, T=20.0, dt=0.002)
        k0_sens.append({
            "pct": pct,
            "iters": res_p.accepted_updates,
            "r_BE": res_p.bellman_residual,
            "pe_pass": bool(res_p.rank == 18 and res_p.rank_ratio >= 1e-6),
            "final_error": cl_p.final_error,
        })

    # 3. gamma and Delta_t
    gt_sens = []
    for g_val in [0.05, 0.1, 0.2]:
        for dt_w in [0.01, 0.02, 0.05]:
            ds_gt = collect_exploratory_data(topos, A, B, Gamma, mu, K0_base, sched_l, T_learn=12.0, dt=0.001, delta_t=dt_w, rng=np.random.default_rng(9002), e0=e0_learn)
            c_gt = build_window_cache(ds_gt, gamma=g_val, eigenvalues0=topos[0].eigenvalues, Gamma=Gamma, mu=mu)
            res_gt = run_policy_iteration(c_gt, Q_def, R_def, K0_base, B_verify=B, epsilon_r=1e-6)
            cl_gt = simulate_closed_loop(topos, A, B, Gamma, mu, res_gt.K_final, sched_e, e0_eval, s_ref, T=20.0, dt=0.002)
            gt_sens.append({
                "gamma": g_val,
                "delta_t": dt_w,
                "rho_M": res_gt.rank_ratio,
                "r_BE": res_gt.bellman_residual,
                "pe_pass": bool(res_gt.rank == 18 and res_gt.rank_ratio >= 1e-6),
                "final_error": cl_gt.final_error,
            })

    return {"qr_grid": qr_grid, "k0_sens": k0_sens, "gt_sens": gt_sens}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print("[1/5] Running N=12 benchmark (20 seeds x 5 baselines)...")
    res12 = run_benchmark_suite(N=12, num_seeds=20, tau0=0.35, N0=1.0)

    print("[2/5] Running N=20 scalability benchmark (20 seeds)...")
    res20 = run_benchmark_suite(N=20, num_seeds=20, tau0=0.35, N0=1.0)

    print("[3/5] Running high-intensity DoS PE rank-guard ablation...")
    ablation = run_rank_guard_ablation(epsilon_r=1e-6)

    print("[4/5] Running DoS duty-cycle & frequency Monte Carlo sweep (4 x 3 x 20 = 240 runs)...")
    duty_sweep = run_duty_cycle_sweep(num_seeds=20)

    print("[5/5] Running hyperparameter sensitivity grid (Q, R, K0, gamma, Delta_t)...")
    sensitivity = run_sensitivity_study()

    # Print concise summary for auditing
    print("\n=== N=12 & N=20 Quantitative Summary (20 seeds, mean +/- std) ===")
    for label, sdict in [("N=12", res12["summary"]), ("N=20", res20["summary"])]:
        for meth, stats in sdict.items():
            print(
                f"  {label} | {meth:11s} | time={stats['time_ms']['mean']:.2f}+/-{stats['time_ms']['std']:.2f} ms | "
                f"r_BE={stats['r_BE']['mean']:.2e} | r_PK={stats['r_PK']['mean']:.2e} | "
                f"min_eig={stats['min_eig_P']['mean']:.3f} | final_E={stats['final_error']['mean']:.3e}+/-{stats['final_error']['std']:.3e}"
            )

    cert12 = res12["rep"]["proposed"]["cert"]
    print(
        f"\n=== Seed-0 N=12 Offline Certificate ===\n"
        f"  alpha_dir={cert12.alpha_direct:.3f}, alpha_res={cert12.alpha_res:.3f}, "
        f"beta={cert12.beta:.3f}, kappa_s={cert12.kappa_s:.3f}, "
        f"h_dir={cert12.h_direct:.4f}, delta={cert12.delta_residual:.2e}, feasible={cert12.feasible_direct}"
    )

    # Save JSON summary and NPZ plotting arrays
    summary_json = {
        "n12": res12["summary"],
        "n20": res20["summary"],
        "cert12_seed0": {
            "alpha_direct": cert12.alpha_direct,
            "alpha_res": cert12.alpha_res,
            "beta": cert12.beta,
            "kappa_s": cert12.kappa_s,
            "h_direct": cert12.h_direct,
            "delta": cert12.delta_residual,
            "feasible_direct": cert12.feasible_direct,
        },
        "learned_seed0": {
            "P_spd": res12["rep"]["proposed"]["res"].P_spd.tolist(),
            "K_final": res12["rep"]["proposed"]["res"].K_final.tolist(),
            "r_BE": res12["rep"]["proposed"]["res"].bellman_residual,
            "r_SPD": res12["rep"]["proposed"]["res"].spd_residual,
            "r_PK": res12["rep"]["proposed"]["res"].P_K_consistency_error,
            "rho_M": res12["rep"]["proposed"]["res"].rank_ratio,
        },
        "duty_sweep_summary": {
            k: {
                "tau0": v["tau0"],
                "N0": v["N0"],
                "final_error_mean": _stats(v["final_error"])["mean"],
                "final_error_std": _stats(v["final_error"])["std"],
                "pe_pass_rate": v["pe_pass_rate"],
                "h_direct_mean": v["h_direct_mean"],
            }
            for k, v in duty_sweep.items()
        },
        "sensitivity": sensitivity,
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # Save arrays for figure generation
    rep12 = res12["rep"]["proposed"]
    rep20 = res20["rep"]["proposed"]
    np.savez(
        RESULTS_DIR / "plot_data.npz",
        t12=rep12["cl"].t,
        x12=rep12["cl"].x_traj,
        e12=rep12["cl"].e_traj,
        E12_prop=rep12["cl"].E_norm,
        E12_mix=res12["rep"]["mixed"].E_norm,
        E12_ung=res12["rep"]["unguarded"].E_norm,
        E12_nom=res12["rep"]["nominal_lqr"].E_norm,
        E12_lmi=res12["rep"]["switched_lmi"].E_norm,
        dos12_intervals=rep12["schedule"].intervals,
        dos12_topo=rep12["schedule"].topo_indices,
        adj12_0=rep12["topos"][0].adjacency,
        adj12_3=rep12["topos"][3].adjacency,
        be_hist12=np.asarray(rep12["res"].bellman_history),
        dP_hist12=np.asarray(rep12["res"].delta_P_history),
        ab_checkpoints=ablation["checkpoints"],
        ab_guarded_dK=ablation["guarded_dK"],
        ab_unguarded_dK=ablation["unguarded_dK"],
        ab_guarded_rho=ablation["guarded_rho"],
        ab_guarded_active=ablation["guarded_active"],
        t20=rep20["cl"].t,
        E20_prop=rep20["cl"].E_norm,
        dos20_intervals=rep20["schedule"].intervals,
        adj20_0=rep20["topos"][0].adjacency,
        adj20_1=rep20["topos"][1].adjacency,
        adj20_2=rep20["topos"][2].adjacency,
        adj20_3=rep20["topos"][3].adjacency,
        adj20_4=rep20["topos"][4].adjacency,
        n12_time_ms=np.asarray(res12["records"]["proposed"]["time_ms"]),
        n20_time_ms=np.asarray(res20["records"]["proposed"]["time_ms"]),
        n12_final_err=np.asarray(res12["records"]["proposed"]["final_error"]),
        n20_final_err=np.asarray(res20["records"]["proposed"]["final_error"]),
        tau02_err=np.asarray(duty_sweep["tau0.2_N1"]["final_error"]),
        tau04_err=np.asarray(duty_sweep["tau0.4_N1"]["final_error"]),
        tau06_err=np.asarray(duty_sweep["tau0.6_N1"]["final_error"]),
        tau07_err=np.asarray(duty_sweep["tau0.7_N1"]["final_error"]),
    )
    print(f"\nAll experiments finished in {time.perf_counter() - t_all:.1f}s. Saved to {RESULTS_DIR}.")


if __name__ == "__main__":
    main()
