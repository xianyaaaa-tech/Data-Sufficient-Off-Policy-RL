"""Stage 0 单元测试脚本：在运行大规模实验前，逐项验证所有核心数学恒等式与小规模收敛性。

验证清单：
- Unit 1: 复制矩阵 D_n 与半向量化 svec/inv_svec 精度（Supplement Appendix D.2: vec(P) = D_n svec(P)）
- Unit 2: 控制项 Kronecker 恒等式精度（Supplement Appendix D.2: L^T R K xi = (xi kron R L)^T vec(K)）
- Unit 3: 4D 双积分器 (n=4, m=2, d=18) 多模态耦合补偿积分 Bellman 方程精确性（Letter Eq.(4)-(5), Appendix D.1）
- Unit 4: N=6 无攻击下满秩 (rank=18)、PE 条件数、收敛步数、正定性与三项残差 r_BE, r_SPD, r_PK（Algorithm D1）
- Unit 5: 离线 Theorem 1 稳定性证书可行性 h_dir < 0（Letter Eq.(7)-(9), Theorem 1）
- Unit 6: N=6 闭环零偏置同步 e_i = x_i - s(t) (s(0)=0) 收敛测试
"""

from __future__ import annotations

import numpy as np

from collect_data import (
    DoSSchedule,
    build_4d_agent_model,
    collect_exploratory_data,
)
from learn_common_gain import (
    assemble_regression,
    build_window_cache,
    duplication_matrix,
    inv_svec,
    run_policy_iteration,
    svec,
)
from make_topology import build_network_topologies
from run_closed_loop import (
    compute_nominal_lqr_gain,
    simulate_closed_loop,
    verify_theorem1_certificate,
)


def main() -> None:
    print("=== Stage 0 Unit Tests ===")
    rng = np.random.default_rng(42)

    # 1. Test duplication matrix D_n and svec/inv_svec for n=4
    n, m = 4, 2
    D_n = duplication_matrix(n)
    P_rand = rng.normal(size=(n, n))
    P_sym = 0.5 * (P_rand + P_rand.T)
    vec_err = np.linalg.norm(P_sym.reshape(-1, order="F") - D_n @ svec(P_sym))
    inv_err = np.linalg.norm(P_sym - inv_svec(svec(P_sym), n))
    print(f"[Unit 1] D_n vec_F error = {vec_err:.2e}, inv_svec error = {inv_err:.2e}")
    assert vec_err < 1e-14 and inv_err < 1e-14

    # 2. Test Kronecker identity L^T R K xi == (xi kron (R L))^T vec_F(K)
    xi_test = rng.normal(size=(n,))
    L_test = rng.normal(size=(m,))
    R_test = np.diag([2.0, 10.0])
    K_test = rng.normal(size=(m, n))
    lhs = float(L_test.T @ R_test @ K_test @ xi_test)
    rhs = float(np.kron(xi_test, R_test @ L_test) @ K_test.reshape(-1, order="F"))
    kron_err = abs(lhs - rhs)
    print(f"[Unit 2] Kronecker control identity error = {kron_err:.2e}")
    assert kron_err < 1e-14

    # 3. Single-mode exact Riccati verification on N=6 attack-free 4D system
    A, B, Gamma, mu, K0 = build_4d_agent_model()
    Q = np.eye(n)
    R = 10.0 * np.eye(m)
    gamma = 0.1
    topos6 = build_network_topologies(6)

    # Test single-mode Bellman equation residual using exact LQR solution on mode k=0 (lambda=0)
    K_lqr0, P_lqr0 = compute_nominal_lqr_gain(A, B, Q, R, gamma)
    sched_clean = DoSSchedule(np.zeros((0, 2)), np.zeros((0,), dtype=int), 0.0, 0.0, 0.0)
    ds6 = collect_exploratory_data(topos6, A, B, Gamma, mu, K0, sched_clean, T_learn=8.0, dt=0.001, delta_t=0.02, rng=rng)
    cache6 = build_window_cache(
        ds6,
        gamma=gamma,
        eigenvalues0=topos6[0].eigenvalues,
        Gamma=Gamma,
        mu=mu,
        include_attack_windows=False,
    )

    # Check exactness on all rows with exact LQR solution
    Theta_all, omega_all = assemble_regression(cache6, Q, R, K_lqr0)
    theta_lqr0 = np.concatenate([svec(P_lqr0), K_lqr0.reshape(-1, order="F")])
    bellman_exact_err = np.max(np.abs(Theta_all @ theta_lqr0 - omega_all))
    print(f"[Unit 3] Multi-mode integral Bellman identity residual = {bellman_exact_err:.2e}")
    assert bellman_exact_err < 1e-7

    # 4. Run full multi-mode svec RL on N=6 attack-free network
    res6 = run_policy_iteration(cache6, Q, R, K0, B_verify=B, use_rank_guard=True, use_spd_projection=True)
    d_expected = n * (n + 1) // 2 + m * n
    print(
        f"[Unit 4] N=6 attack-free RL: rank={res6.rank}/{d_expected}, rho_M={res6.rank_ratio:.3e}, "
        f"iters={res6.accepted_updates}, converged={res6.converged}, "
        f"min_eig(P_spd)={np.min(np.linalg.eigvalsh(res6.P_spd)):.4f}, "
        f"r_BE={res6.bellman_residual:.3e}, r_SPD={res6.spd_residual:.2e}, r_PK={res6.P_K_consistency_error:.3e}"
    )
    assert res6.rank == d_expected
    assert np.min(np.linalg.eigvalsh(res6.P_spd)) > 0
    assert res6.converged
    assert res6.P_K_consistency_error < 1e-5

    # 5. Offline Theorem 1 verification on N=6
    cert6 = verify_theorem1_certificate(topos6, A, B, Gamma, mu, Q, R, gamma, res6.P_spd, res6.K_final, N0=1.0, tau0=0.4)
    print(
        f"[Unit 5] N=6 Certificate: delta={cert6.delta_residual:.2e}, alpha_dir={cert6.alpha_direct:.3f}, "
        f"alpha_res={cert6.alpha_res:.3f}, beta={cert6.beta:.3f}, kappa_s={cert6.kappa_s:.3f}, "
        f"h_dir={cert6.h_direct:.3f}, feasible_direct={cert6.feasible_direct}"
    )
    assert cert6.feasible_direct

    # 6. Closed-loop N=6 test (zero-offset synchronization e_i = x_i - s(t), s(0)=0)
    e0_6 = rng.normal(0.0, 2.0, size=(6, n))
    cl6 = simulate_closed_loop(topos6, A, B, Gamma, mu, res6.K_final, sched_clean, e0_6, np.zeros(n), T=20.0)
    print(f"[Unit 6] N=6 Closed-loop final ||E(20s)|| = {cl6.final_error:.3e} (init={cl6.E_norm[0]:.3f})")
    assert cl6.final_error < 1e-2
    print("ALL STAGE 0 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
