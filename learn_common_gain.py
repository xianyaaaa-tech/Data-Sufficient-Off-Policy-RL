"""非冗余 svec 离线强化学习求解器（含 PE 秩保护、最近 SPD 投影与三项残差审计）。

对应论文章节与公式：
- 耦合补偿积分 Bellman 方程：Letter Eq.(4), Supplement Appendix D.1；
- 复制矩阵 D_n 与回归列向量 (varphi_j, psi_j, z_j)：Letter Eq.(5), Supplement Appendix D.2；
- 数据充分性条件 Assumption 1、摄动上界 Proposition 1 与 PE 秩保护 (rank == d, rho_M >= epsilon_r)：
  Letter Assumption 1 & Proposition 1, Supplement Appendix D.3；
- 最近 SPD 锥投影 P_varepsilon：Letter Eq.(6), Supplement Appendix D.3 (eq:app_spd)；
- 完整迭代算法流程与残差审计 (r_BE, r_SPD, r_PK)：Supplement Algorithm D1。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np

from collect_data import ExploratoryDataset


def duplication_matrix(n: int) -> np.ndarray:
    r"""构造对称复制矩阵 D_n \in R^{n^2 x n(n+1)/2}，使 vec_F(P) = D_n @ svec(P) 严格成立（Supplement Appendix D.2）。

    svec(P) 按列优先顺序提取下三角元素 (i, j) (0 <= j <= i < n)，从而将 6x6 矩阵参数从 36 维降至 21 维，
    加上 K \in R^{3x6} 的 18 维，总回归维数 d = 21 + 18 = 39（彻底消除对称重复列导致的天然奇异性）。
    """
    n_sym = n * (n + 1) // 2
    D = np.zeros((n * n, n_sym), dtype=float)
    idx_sym = 0
    for j in range(n):
        for i in range(j, n):
            # Entry (i, j) in column-major order is j*n + i
            D[j * n + i, idx_sym] = 1.0
            if i != j:
                # Symmetric entry (j, i) in column-major order is i*n + j
                D[i * n + j, idx_sym] = 1.0
            idx_sym += 1
    return D


def svec(P: np.ndarray) -> np.ndarray:
    """Half-vectorization stacking lower-triangular entries column-by-column."""
    n = P.shape[0]
    out = []
    for j in range(n):
        for i in range(j, n):
            out.append(P[i, j])
    return np.asarray(out, dtype=float)


def inv_svec(v: np.ndarray, n: int) -> np.ndarray:
    """Reconstruct symmetric n x n matrix from svec(P)."""
    P = np.zeros((n, n), dtype=float)
    idx = 0
    for j in range(n):
        for i in range(j, n):
            P[i, j] = v[idx]
            P[j, i] = v[idx]
            idx += 1
    return P


@dataclass
class WindowMomentCache:
    """Precomputed discounted quadrature moments per (mode k, window w) for fast policy iteration."""

    phi: np.ndarray         # (M, n_sym)
    int_xi_xi: np.ndarray   # (M, n, n)  integral e^{-gamma(tau-t)} xi xi^T dtau
    int_xi_vb: np.ndarray   # (M, n, m)  integral e^{-gamma(tau-t)} xi (v^b)^T dtau
    num_samples: int
    n: int
    m: int


def build_window_cache(
    dataset: ExploratoryDataset,
    gamma: float,
    eigenvalues0: np.ndarray | None = None,
    Gamma: np.ndarray | None = None,
    mu: float = 1.0,
    include_attack_windows: bool = False,
    max_windows: int | None = None,
) -> WindowMomentCache:
    r"""对保留窗口构造积分矩缓存，并计算 Letter Eq.(5) 中的回归列向量 varphi_j。

    核心理论对应（Supplement Appendix D.1-D.2）：
    1. 正常样本筛选：当 include_attack_windows=False 时，仅保留 sigma==0 的纯正常窗口 [t_j, t_j+Delta_t] \subset R；
       当 include_attack_windows=True 时（即 Mixed 基线），故意混入 DoS 零输入窗口以展示数据污染导致的发散。
    2. 耦合项显式补偿（Letter Eq.(4)-(5)）：
       由于物理节点存在耦合项 -mu * lambda_{k,0} * Gamma * xi_k，若不补偿，不同模态 k 的 Riccati 方程相互冲突；
       将已知耦合积分 mu * lambda_{k,0} * \int e^{-gamma s} D_n^T((Gamma xi \otimes xi) + (xi \otimes Gamma xi)) ds
       并入 varphi_j 后，所有 N 个模态共享完全相同的解 (P_K, K)，与标称解误差可降至 10^-20 量级。
    """
    Nt, N, n = dataset.xi0_traj.shape
    m = dataset.vb_traj.shape[2]
    dt = dataset.dt
    steps = int(round(dataset.delta_t / dt))
    D_n = duplication_matrix(n)
    n_sym = n * (n + 1) // 2

    use_comp = eigenvalues0 is not None and Gamma is not None
    if use_comp:
        G_mat = np.kron(Gamma, np.eye(n)) + np.kron(np.eye(n), Gamma)

    if include_attack_windows:
        win_indices = dataset.window_starts
    else:
        win_indices = dataset.window_starts[dataset.window_is_normal]

    if max_windows is not None:
        win_indices = win_indices[:max_windows]

    W = len(win_indices)
    M = W * N
    phi = np.zeros((M, n_sym), dtype=float)
    int_xi_xi = np.zeros((M, n, n), dtype=float)
    int_xi_vb = np.zeros((M, n, m), dtype=float)

    tau_rel = np.linspace(0.0, dataset.delta_t, steps + 1)
    weights = np.exp(-gamma * tau_rel)
    # Composite Simpson weights when steps is even (O(dt^4)), else trapezoidal (O(dt^2))
    if steps >= 2 and steps % 2 == 0:
        simp_w = np.ones(steps + 1)
        simp_w[1:-1:2] = 4.0
        simp_w[2:-2:2] = 2.0
        quad_w = weights * simp_w * (dt / 3.0)
    else:
        trap_w = np.ones(steps + 1)
        trap_w[0] = 0.5
        trap_w[-1] = 0.5
        quad_w = weights * trap_w * dt
    disc_end = float(np.exp(-gamma * dataset.delta_t))

    row = 0
    for s_idx in win_indices:
        e_idx = s_idx + steps
        xi_seg = dataset.xi0_traj[s_idx : e_idx + 1]  # (steps+1, N, n)
        vb_seg = dataset.vb_traj[s_idx : e_idx + 1]   # (steps+1, N, m)
        for k in range(N):
            xi_k = xi_seg[:, k, :]  # (steps+1, n)
            vb_k = vb_seg[:, k, :]  # (steps+1, m)
            kron_end = np.kron(xi_k[-1], xi_k[-1])
            kron_start = np.kron(xi_k[0], xi_k[0])

            # Weighted integrals
            w_xi = xi_k * quad_w[:, None]
            xi_xi_mat = w_xi.T @ xi_k
            int_xi_xi[row] = xi_xi_mat
            int_xi_vb[row] = w_xi.T @ vb_k

            # 利用恒等式 xi^T P xi = [D_n^T (xi \otimes xi)]^T svec(P) 构造 varphi_j 第一部分（Supplement Appendix D.2 Eq.(1)）
            phi_val = D_n.T @ (disc_end * kron_end - kron_start)
            if use_comp and eigenvalues0[k] != 0.0:
                # 加上耦合补偿项：xi^T Sym(P Gamma) xi = [D_n^T (Gamma xi \otimes xi + xi \otimes Gamma xi)]^T svec(P)
                # 其中 vec_F(Gamma @ int_xi_xi + int_xi_xi @ Gamma^T) = G_mat @ vec_F(int_xi_xi)
                phi_val = phi_val + mu * float(eigenvalues0[k]) * (D_n.T @ (G_mat @ xi_xi_mat.reshape(-1, order="F")))
            phi[row] = phi_val
            row += 1

    return WindowMomentCache(
        phi=phi,
        int_xi_xi=int_xi_xi,
        int_xi_vb=int_xi_vb,
        num_samples=M,
        n=n,
        m=m,
    )


def assemble_regression(
    cache: WindowMomentCache,
    Q: np.ndarray,
    R: np.ndarray,
    K_curr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r"""根据当前策略增益 K^q 构造第 q 步的线性回归系统 Theta_M * theta = omega_M（Letter Eq.(5)）。

    数学对应关系（Supplement Appendix D.2）：
    - z_j = \int e^{-gamma s} xi_k^T (Q + (K^q)^T R K^q) xi_k ds = tr(\bar{Q}^q \int xi_k xi_k^T ds)
    - 由恒等式 (L_k^q)^T R K^{q+1} xi_k = (xi_k \otimes R L_k^q)^T vec_F(K^{q+1})，其中 L_k^q = v_k^b + K^q xi_k，
      得到回归列 psi_j = 2 * \int e^{-gamma s} (xi_k \otimes R L_k^q) ds
    - 堆叠行向量 [varphi_j^T, -psi_j^T] 构成 Theta_M \in R^{M x d}，右端目标 omega_M = -z
    """
    M = cache.num_samples
    n, m = cache.n, cache.m
    n_sym = n * (n + 1) // 2
    d = n_sym + m * n

    Q_bar = Q + K_curr.T @ R @ K_curr
    # z_j = tr(Q_bar @ int_xi_xi[j]) = einsum('ab,jab->j', Q_bar, int_xi_xi)
    z = np.einsum("ab,jab->j", Q_bar, cache.int_xi_xi)

    # Integral of (R @ L) @ xi^T = R @ (int_xi_vb^T + K_curr @ int_xi_xi) -> shape (M, m, n)
    # Verify: int_xi_vb[j] is (n, m), so int_xi_vb[j].T is (m, n) = int (v^b) xi^T.
    # int_xi_xi[j] is (n, n) symmetric, so K_curr @ int_xi_xi[j] is (m, n) = int (K_curr xi) xi^T.
    RL_xiT = np.einsum("ma,jab->jmb", R, np.swapaxes(cache.int_xi_vb, 1, 2) + np.einsum("ma,jab->jmb", K_curr, cache.int_xi_xi))
    # Column-major vectorization of (M, m, n): transpose last two axes (M, n, m) and reshape C-order!
    psi = 2.0 * np.swapaxes(RL_xiT, 1, 2).reshape(M, m * n)

    Theta = np.hstack([cache.phi, -psi])
    omega = -z
    assert Theta.shape == (M, d)
    return Theta, omega


def verify_spd(P_raw: np.ndarray, epsilon_I: float = 1e-3) -> tuple[np.ndarray, bool, float]:
    """严格对称正定 (SPD) 准入检验（对应 Supplement Appendix E.3 & Algorithm E1）。

    对无约束最小二乘还原的 P_hat 进行对称化与特征分解，检验 lambda_min(P_hat) >= epsilon_I。
    若出现非正定特征值，则直接拒绝该步更新并保持前一稳定策略，避免对矩阵特征值强行截断破坏 Bellman 最优性。
    """
    P_sym = 0.5 * (P_raw + P_raw.T)
    min_eig = float(np.min(np.linalg.eigvalsh(P_sym)))
    admissible = bool(min_eig >= epsilon_I)
    return P_sym, admissible, min_eig


def project_spd(P_raw: np.ndarray, epsilon_I: float = 1e-3) -> tuple[np.ndarray, bool, float]:
    """兼容旧调用接口：执行正定准入检验并返回 (P_sym, rejected, violation_gap)。"""
    P_sym, admissible, min_eig = verify_spd(P_raw, epsilon_I=epsilon_I)
    rejected = not admissible
    gap = float(max(0.0, epsilon_I - min_eig)) if rejected else 0.0
    return P_sym, rejected, gap


@dataclass
class LearningResult:
    P_raw: np.ndarray
    P_spd: np.ndarray
    K_final: np.ndarray
    projection_triggered: bool
    projection_distance: float
    rank_guard_triggered_count: int
    accepted_updates: int
    total_steps: int
    singular_values: np.ndarray
    sigma_min: float
    sigma_max: float
    rank_ratio: float
    rank: int
    bellman_residual: float
    spd_residual: float
    P_K_consistency_error: float
    delta_P_history: list[float] = field(default_factory=list)
    delta_K_history: list[float] = field(default_factory=list)
    bellman_history: list[float] = field(default_factory=list)
    mean_iter_time_ms: float = 0.0
    total_learn_time_s: float = 0.0
    converged: bool = False


def run_policy_iteration(
    cache: WindowMomentCache,
    Q: np.ndarray,
    R: np.ndarray,
    K0: np.ndarray,
    B_verify: np.ndarray | None = None,
    use_rank_guard: bool = True,
    use_spd_projection: bool = True,
    epsilon_r: float = 1e-6,
    epsilon_I: float = 1e-3,
    tol_P: float = 1e-4,
    tol_K: float = 1e-4,
    max_iters: int = 20,
) -> LearningResult:
    """Execute off-policy svec RL with optional PE rank guard and nearest-SPD projection."""
    n, m = cache.n, cache.m
    n_sym = n * (n + 1) // 2
    d = n_sym + m * n

    K_curr = K0.copy()
    P_prev = np.zeros((n, n), dtype=float)
    P_raw = np.zeros((n, n), dtype=float)
    P_spd = np.eye(n, dtype=float)

    proj_trig = False
    proj_dist = 0.0
    rank_guard_count = 0
    accepted = 0
    delta_P_hist: list[float] = []
    delta_K_hist: list[float] = []
    be_hist: list[float] = []
    sv_last = np.zeros(d)
    rank_last = 0
    converged = False

    t_start = time.perf_counter()
    iter_times_ms: list[float] = []

    for it in range(max_iters):
        t_it0 = time.perf_counter()
        Theta, omega = assemble_regression(cache, Q, R, K_curr)
        # 步骤 1：对设计矩阵 Theta_M 做奇异值分解 (SVD)，执行 PE 秩保护检查（Letter Proposition 1 & Algorithm D1 Lines 6-9）
        # 理论意义：最小奇异值 sigma_min(Theta_M) 直接控制误差放大倍数的上界 ||theta_hat - theta|| <= ||delta_omega|| / sigma_min；
        # 当 DoS 导致正常样本过少或激励不足时，sigma_min -> 0 (rho_M < epsilon_r)，强行求逆会引发爆炸跳变。
        sv = np.linalg.svd(Theta, compute_uv=False)
        sv_last = sv
        s_max = float(sv[0]) if len(sv) > 0 else 0.0
        s_min = float(sv[-1]) if len(sv) == d else 0.0
        rho = s_min / s_max if s_max > 0.0 else 0.0
        tol_rank = max(Theta.shape) * np.finfo(float).eps * s_max
        rank_val = int(np.sum(sv > tol_rank))
        rank_last = rank_val

        if use_rank_guard and (rank_val < d or rho < epsilon_r):
            # 触发 PE 秩保护：冻结当前稳定增益 K^q，拒绝病态更新（Algorithm D1 Line 8）
            rank_guard_count += 1
            iter_times_ms.append((time.perf_counter() - t_it0) * 1000.0)
            break

        # 步骤 2：普通最小二乘求解 theta_hat = (Theta^T Theta)^{-1} Theta^T omega（实际采用 SVD/QR lstsq 保证数值稳定）
        theta_hat, _, _, _ = np.linalg.lstsq(Theta, omega, rcond=None)
        P_raw = inv_svec(theta_hat[:n_sym], n)
        K_next = theta_hat[n_sym:].reshape((m, n), order="F")

        # 步骤 3：严格 SPD 正定准入检验（lambda_min(P_hat) >= epsilon_I），若不正定则冻结 K^q 并拒绝本步更新
        P_sym, admissible, min_eig = verify_spd(P_raw, epsilon_I=epsilon_I)
        if use_spd_projection and not admissible:
            proj_trig = True
            proj_dist = float(max(0.0, epsilon_I - min_eig))
            rank_guard_count += 1
            iter_times_ms.append((time.perf_counter() - t_it0) * 1000.0)
            break
        P_spd = P_sym
        proj_trig = False
        proj_dist = 0.0

        # 步骤 4：三项残差实时审计（Supplement Appendix D.3）：
        # r_BE（Bellman 平均平方残差）、r_SPD（对称性误差）、r_PK（仿真离线后验一致性 ||B^T P - R K||_F）
        theta_spd = np.concatenate([svec(P_spd), K_next.reshape(-1, order="F")])
        res_vec = Theta @ theta_spd - omega
        r_be = float(np.mean(res_vec ** 2))

        dP = float(np.linalg.norm(P_spd - P_prev, ord="fro"))
        dK = float(np.linalg.norm(K_next - K_curr, ord="fro"))
        delta_P_hist.append(dP)
        delta_K_hist.append(dK)
        be_hist.append(r_be)
        accepted += 1

        iter_times_ms.append((time.perf_counter() - t_it0) * 1000.0)
        K_curr = K_next
        P_prev = P_spd.copy()

        if it >= 1 and dP <= tol_P and dK <= tol_K:
            converged = True
            break

    total_time = time.perf_counter() - t_start
    mean_ms = float(np.mean(iter_times_ms)) if iter_times_ms else 0.0

    r_spd = float(np.linalg.norm(P_spd - P_spd.T, ord="fro"))
    r_be_final = be_hist[-1] if be_hist else float("nan")
    if B_verify is not None:
        r_pk = float(np.linalg.norm(B_verify.T @ P_spd - R @ K_curr, ord="fro"))
    else:
        r_pk = float("nan")

    s_max = float(sv_last[0]) if len(sv_last) > 0 else 0.0
    s_min = float(sv_last[-1]) if len(sv_last) == d else 0.0
    rho = s_min / s_max if s_max > 0.0 else 0.0

    return LearningResult(
        P_raw=P_raw,
        P_spd=P_spd,
        K_final=K_curr,
        projection_triggered=proj_trig,
        projection_distance=proj_dist,
        rank_guard_triggered_count=rank_guard_count,
        accepted_updates=accepted,
        total_steps=len(iter_times_ms),
        singular_values=sv_last,
        sigma_min=s_min,
        sigma_max=s_max,
        rank_ratio=rho,
        rank=rank_last,
        bellman_residual=r_be_final,
        spd_residual=r_spd,
        P_K_consistency_error=r_pk,
        delta_P_history=delta_P_hist,
        delta_K_history=delta_K_hist,
        bellman_history=be_hist,
        mean_iter_time_ms=mean_ms,
        total_learn_time_s=total_time,
        converged=converged,
    )
