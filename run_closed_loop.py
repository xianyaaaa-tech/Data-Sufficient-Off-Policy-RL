"""闭环编队仿真、五种基线对比与 Theorem 1 离线稳定性证书核验模块。

对应论文章节与公式：
- 理论最优上限标尺（Nominal LQR, known A, B）：使用已知 (A, B) 求解折扣 ARE，用于检验 RL 学习精度损失；
- Theorem 1 离线稳定性证书验证（verify_theorem1_certificate）：
  Letter Eq.(7)-(9) 与 Theorem 1, Supplement Appendix C.3-C.4 及 Appendix E Steps 1-5；
- 物理闭环仿真（simulate_closed_loop）：
  Letter Eq.(1), (9) 及 Supplement Appendix F.2（含 Du et al. [3] 已知模型 DoS 事件触发对比基线）。
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_continuous_are, solve_continuous_lyapunov
from scipy.optimize import minimize

from collect_data import DoSSchedule, query_dos_mode
from make_topology import TopologyMode


@dataclass
class ClosedLoopResult:
    t: np.ndarray
    e_traj: np.ndarray        # (Nt, N, n)
    x_traj: np.ndarray        # (Nt, N, n)
    E_norm: np.ndarray        # (Nt,)
    sigma_traj: np.ndarray    # (Nt,)
    final_error: float
    ise: float
    convergence_time_95pct: float


@dataclass
class CertificateResult:
    delta_residual: float
    alpha_res: float
    alpha_direct: float
    beta: float
    kappa_s: float
    h_direct: float
    h_res: float
    P_U: np.ndarray
    attack_ineq_max_eig: float
    feasible_direct: bool
    feasible_res: bool


def compute_nominal_lqr_gain(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """[仅作对比基准 / Oracle 标尺] 利用已知 (A, B) 在零特征值模态 (lambda=0) 求解折扣代数 Riccati 方程 (ARE)。

    满足 Sym(P_nom (A - 0.5*gamma*I)) + Q - P_nom B R^{-1} B^T P_nom = 0，K_nom = R^{-1} B^T P_nom。
    注意：该控制器假设 (A, B) 完全已知，在实验中仅作为“理论上界标尺”验证无模型 RL 几乎无精度损失。
    """
    n = A.shape[0]
    A_disc = A - 0.5 * gamma * np.eye(n)
    P_nom = solve_continuous_are(A_disc, B, Q, R)
    P_nom = 0.5 * (P_nom + P_nom.T)
    K_nom = np.linalg.solve(R, B.T @ P_nom)
    return K_nom, P_nom


def compute_switched_lmi_gain(
    A: np.ndarray,
    B: np.ndarray,
    Gamma: np.ndarray,
    mu: float,
    topologies: dict[int, TopologyMode],
    alpha_lmi: float = 0.65,
    beta_lmi: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """[传统已知模型 DoS 切换 LMI 对照基准] 利用完整已知 (A, B, L_sigma, Gamma, mu) 求解共同二次切换 LMI。

    通过变量代换 X = P^{-1} >= I_n, Y = K X 将双线性矩阵不等式化为凸 LMI：
      Sym(A_tilde_{k,0} X - B Y) + alpha_lmi * X <= 0   (正常模态 k=1..N)
      Sym(A_tilde_{k,sigma} X)   - beta_lmi * X  <= 0   (攻击模态 k=1..N, sigma in H)
    最小化 ||Y||_F^2 + 0.05 ||X||_F^2 以获得低增益可行解 K_lmi = Y P_lmi, P_lmi = X^{-1}。
    """
    n, m = A.shape[0], B.shape[1]
    tril_idx = np.tril_indices(n)
    n_sym = len(tril_idx[0])
    A_modes_0 = [A - mu * float(lam) * Gamma for lam in topologies[0].eigenvalues]
    A_modes_att = [
        A - mu * float(lam) * Gamma
        for sig, mode in topologies.items() if sig != 0
        for lam in mode.eigenvalues
    ]

    def unpack(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.zeros((n, n), dtype=float)
        X[tril_idx] = z[:n_sym]
        X = X + X.T - np.diag(np.diag(X))
        Y = z[n_sym:].reshape((m, n))
        return X, Y

    def obj(z: np.ndarray) -> float:
        X, Y = unpack(z)
        return float(np.sum(Y ** 2) + 0.05 * np.sum(X ** 2))

    def cons_fun(z: np.ndarray) -> np.ndarray:
        X, Y = unpack(z)
        c_list = [float(np.min(np.linalg.eigvalsh(X - np.eye(n))))]
        BY = B @ Y
        margin = 1e-4 * np.eye(n)
        min_norm_eig = min(
            float(np.min(np.linalg.eigvalsh(-(Am @ X + X @ Am.T - BY - BY.T + alpha_lmi * X + margin))))
            for Am in A_modes_0
        )
        min_att_eig = min(
            float(np.min(np.linalg.eigvalsh(-(Am @ X + X @ Am.T - beta_lmi * X + margin))))
            for Am in A_modes_att
        )
        c_list.extend([min_norm_eig, min_att_eig])
        return np.asarray(c_list, dtype=float)

    X0 = np.diag([4.0, 1.0] * (n // 2))
    Y0 = np.kron(np.eye(m), np.array([[2.0, 2.0]], dtype=float))
    z0 = np.concatenate([X0[tril_idx], Y0.ravel()])
    res = minimize(obj, z0, method="SLSQP", constraints={"type": "ineq", "fun": cons_fun}, options={"ftol": 1e-8, "maxiter": 500})
    if not res.success or np.min(cons_fun(res.x)) < -1e-6:
        raise RuntimeError(f"Switched LMI solver failed: {res.message}, cons={cons_fun(res.x)}")
    X_sol, Y_sol = unpack(res.x)
    P_lmi = np.linalg.inv(X_sol)
    P_lmi = 0.5 * (P_lmi + P_lmi.T)
    K_lmi = Y_sol @ P_lmi
    return K_lmi, P_lmi


def verify_theorem1_certificate(
    topologies: dict[int, TopologyMode],
    A: np.ndarray,
    B: np.ndarray,
    Gamma: np.ndarray,
    mu: float,
    Q: np.ndarray,
    R: np.ndarray,
    gamma: float,
    P_K: np.ndarray,
    K: np.ndarray,
    N0: float,
    tau0: float,
) -> CertificateResult:
    """[严格离线验证，不参与在线学习或控制] 核验 Theorem 1 指数同步稳定性证书（Letter Eq.(7)-(9), Appendix E）。

    核心逻辑与公式对应：
    1. 计算全正常模态 k=1..N 的对称 Bellman 残差矩阵 R_k = Sym(P_K(A_tilde_{k,0} - B K)) - gamma P_K + Q_bar (Appendix C.3)；
       取单边上界 delta = max_k max(0, lambda_max(R_k))，从而 R_k <= delta I_n（注意：负定余项 -2*mu*lambda_k*P_K
       有益于加速衰减，单边上界不会错误惩罚这种有益耦合项）。
    2. 正常时段衰减率 alpha（Appendix E Step 2）：
       - alpha_res（保守解析下界）：(lambda_min(Q_bar) - delta)/lambda_max(P_K) - gamma (Letter Eq.(8))；
       - alpha_direct（直接特征值紧界）：Sym(P_K A_{cl,k}) <= -alpha * P_K 的精确最大特征值比。
    3. 攻击模态证书 P_U（Letter Eq.(7), Supplement Appendix C.4 Corollary）：
       在 (P_U = P_K, kappa_s = 1) 与 Lyapunov 族 Sym(P_U(A - beta/2 I)) = -Q 中择优选取使净速率 h 最小的 P_U。
    4. 检验全局切换条件 (Letter Theorem 1)：h = 2*N0*ln(kappa_s) - alpha*(1 - tau0) + beta*tau0 < 0 (即 eta > 0)。
    """
    n = A.shape[0]
    lam0 = topologies[0].eigenvalues
    Q_bar = Q + K.T @ R @ K

    # Normal-mode residuals R_k and direct decay alpha_direct
    deltas = []
    alphas_dir = []
    P_K_sym = 0.5 * (P_K + P_K.T)
    eigs_PK, vecs_PK = np.linalg.eigh(P_K_sym)
    PK_inv_sqrt = vecs_PK @ np.diag(1.0 / np.sqrt(eigs_PK)) @ vecs_PK.T

    for lam in lam0:
        A_tilde = A - mu * lam * Gamma
        A_cl = A_tilde - B @ K
        Sym_cl = P_K_sym @ A_cl + A_cl.T @ P_K_sym
        R_k = Sym_cl - gamma * P_K_sym + Q_bar
        R_k = 0.5 * (R_k + R_k.T)
        # One-sided upper eigenvalue bound (R_k <= delta * I_n)
        deltas.append(max(0.0, float(np.max(np.linalg.eigvalsh(R_k)))))

        # Sym_cl <= -alpha * P_K  <=>  PK^{-1/2} Sym_cl PK^{-1/2} <= -alpha * I
        normed = PK_inv_sqrt @ Sym_cl @ PK_inv_sqrt
        normed = 0.5 * (normed + normed.T)
        alphas_dir.append(float(-np.max(np.linalg.eigvalsh(normed))))

    delta = max(deltas)
    alpha_direct = min(alphas_dir)
    lam_min_Qbar = float(np.min(np.linalg.eigvalsh(Q_bar)))
    lam_max_PK = float(np.max(eigs_PK))
    lam_min_PK = float(np.min(eigs_PK))
    alpha_res = (lam_min_Qbar - delta) / lam_max_PK - gamma

    # Offline attack certificate P_U: evaluate P_U = P_K (zero switching jump kappa_s = 1)
    # and compare against Lyapunov family Sym(P_U (A - beta/2 I)) = -Q to minimize h.
    best_h_dir = np.inf
    best_PU = P_K_sym.copy()
    best_beta = 0.0
    best_ks = 1.0
    best_max_att_eig = 0.0

    # Candidate 1: P_U = P_K (kappa_s = 1)
    beta_PK = max(
        float(np.max(np.linalg.eigvalsh(PK_inv_sqrt @ (P_K_sym @ (A - mu * lam * Gamma) + (A - mu * lam * Gamma).T @ P_K_sym) @ PK_inv_sqrt)))
        for sig, mode in topologies.items() if sig != 0
        for lam in mode.eigenvalues
    )
    h_PK = -alpha_direct * (1.0 - tau0) + beta_PK * tau0
    best_h_dir = h_PK
    best_beta = beta_PK
    best_ks = 1.0
    best_max_att_eig = 0.0

    # Candidate 2: Lyapunov family with Q_U = Q
    for beta_cand in np.linspace(max(gamma, 0.2), 2.5, 12):
        H_cand = A - 0.5 * beta_cand * np.eye(n)
        P_U_cand = solve_continuous_lyapunov(H_cand.T, -Q)
        P_U_cand = 0.5 * (P_U_cand + P_U_cand.T)
        eigs_PU = np.linalg.eigvalsh(P_U_cand)
        if np.min(eigs_PU) <= 0:
            continue
        ks_cand = max(float(np.max(eigs_PU)) / lam_min_PK, lam_max_PK / float(np.min(eigs_PU)), 1.0)
        h_cand = 2.0 * N0 * np.log(ks_cand) - alpha_direct * (1.0 - tau0) + beta_cand * tau0
        if h_cand < best_h_dir:
            max_att = max(
                float(np.max(np.linalg.eigvalsh(0.5 * (P_U_cand @ (A - mu * lam * Gamma) + (A - mu * lam * Gamma).T @ P_U_cand + Q - beta_cand * P_U_cand + (P_U_cand @ (A - mu * lam * Gamma) + (A - mu * lam * Gamma).T @ P_U_cand + Q - beta_cand * P_U_cand).T))))
                for sig, mode in topologies.items() if sig != 0
                for lam in mode.eigenvalues
            )
            best_h_dir = h_cand
            best_PU = P_U_cand
            best_beta = float(beta_cand)
            best_ks = ks_cand
            best_max_att_eig = max_att

    h_direct = float(best_h_dir)
    h_res = float(2.0 * N0 * np.log(best_ks) - alpha_res * (1.0 - tau0) + best_beta * tau0)

    return CertificateResult(
        delta_residual=delta,
        alpha_res=alpha_res,
        alpha_direct=alpha_direct,
        beta=best_beta,
        kappa_s=best_ks,
        h_direct=h_direct,
        h_res=h_res,
        P_U=best_PU,
        attack_ineq_max_eig=float(best_max_att_eig),
        feasible_direct=bool(alpha_direct > 0.0 and h_direct < 0.0 and best_max_att_eig <= 1e-9),
        feasible_res=bool(alpha_res > 0.0 and h_res < 0.0 and best_max_att_eig <= 1e-9),
    )


def simulate_closed_loop(
    topologies: dict[int, TopologyMode],
    A: np.ndarray,
    B: np.ndarray,
    Gamma: np.ndarray,
    mu: float,
    K: np.ndarray,
    schedule: DoSSchedule,
    e0: np.ndarray,
    s_ref: np.ndarray,
    T: float = 20.0,
    dt: float = 0.001,
) -> ClosedLoopResult:
    """运行 DoS 切换拓扑下的闭环同步仿真（e_i = x_i - s(t)，对应 Letter Eq.(1),(9)）。"""
    N, n = e0.shape
    Nt = int(round(T / dt)) + 1
    t = np.linspace(0.0, T, Nt)

    e_traj = np.zeros((Nt, N, n), dtype=float)
    E_norm = np.zeros(Nt, dtype=float)

    t_mid = t[:-1] + 0.5 * dt
    sig_grid = np.zeros(Nt, dtype=int)
    sig_mid = np.zeros(Nt - 1, dtype=int)
    for idx_d in range(schedule.intervals.shape[0]):
        a_d, b_d = schedule.intervals[idx_d, 0], schedule.intervals[idx_d, 1]
        m_d = int(schedule.topo_indices[idx_d])
        sig_grid[(t >= a_d) & (t < b_d)] = m_d
        sig_mid[(t_mid >= a_d) & (t_mid < b_d)] = m_d
    sigma_traj = sig_grid.copy()

    e_curr = e0.copy()
    AT = A.T
    GT = Gamma.T
    BT = B.T
    KT = K.T
    laps = {sig: topologies[sig].laplacian for sig in topologies}

    # 连续分布式执行 u_i = -K e_i (正常时 sigma=0) / fail-safe u_i = 0 (DoS 攻击时 sigma != 0)
    # 对应 Supplement Appendix C.2: 因统一增益 K 消去全局特征向量 V_0，物理空间完全去中心化执行。
    AT_cl = AT - KT @ BT
    for it in range(Nt - 1):
        e_traj[it] = e_curr
        E_norm[it] = float(np.linalg.norm(e_curr))
        s0 = int(sig_grid[it])
        sm = int(sig_mid[it])
        s1 = int(sig_grid[it + 1])

        L0 = laps[s0]
        k1 = e_curr @ (AT_cl if s0 == 0 else AT) - mu * (L0 @ e_curr) @ GT

        Lm = laps[sm]
        e2 = e_curr + 0.5 * dt * k1
        k2 = e2 @ (AT_cl if sm == 0 else AT) - mu * (Lm @ e2) @ GT

        e3 = e_curr + 0.5 * dt * k2
        k3 = e3 @ (AT_cl if sm == 0 else AT) - mu * (Lm @ e3) @ GT

        L1 = laps[s1]
        e4 = e_curr + dt * k3
        k4 = e4 @ (AT_cl if s1 == 0 else AT) - mu * (L1 @ e4) @ GT

        e_curr = e_curr + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    e_traj[-1] = e_curr
    E_norm[-1] = float(np.linalg.norm(e_curr))

    x_traj = e_traj + s_ref[None, None, :]
    ise = float(np.trapezoid(E_norm ** 2, t))

    target = 0.05 * E_norm[0]
    above = np.where(E_norm > target)[0]
    if len(above) == 0:
        t_conv = 0.0
    elif above[-1] == Nt - 1:
        t_conv = float(T)
    else:
        t_conv = float(t[above[-1] + 1])

    return ClosedLoopResult(
        t=t,
        e_traj=e_traj,
        x_traj=x_traj,
        E_norm=E_norm,
        sigma_traj=sigma_traj,
        final_error=float(E_norm[-1]),
        ise=ise,
        convergence_time_95pct=t_conv,
    )
