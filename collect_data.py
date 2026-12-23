r"""4D 平面双积分器多智能体模型、DoS 攻击调度与正常/攻击窗口隔离数据采集模块。

对应论文章节与公式：
- 节点动力学与未知 (A, B) 假设（4D 双积分器 n=4, m=2, d=18）：
  Letter Eq.(1), Supplement Appendix F.1（与原稿 4_20.tex Eq.(624)-(654) 及 Du et al. [3] 一致）；
- 有界参考轨迹 s(t) (s(0)=0, \dot{s}=As=0) 与同步误差 e_i = x_i - s(t)：
  Letter Section "Network model..." & Supplement Appendix B.1；
- DoS 攻击频率与占空比约束：Letter Definitions 1-2；
- 探索期行为策略 v_k^b = -K^0 xi_k + eta_k 与正常窗口 [t_j, t_j+Delta_t] \subset R(t_0, T_L) 隔离：
  Letter Eq.(4) & Supplement Appendix D (Algorithm D1 Steps 1-2)。
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from make_topology import TopologyMode


def build_4d_agent_model() -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """构建 4D 平面位置-速度双积分器模型 (n=4, m=2) 及初始镇定策略 K^0（与原稿 4_20.tex 及 Du et al. [3] 一致）。

    状态向量：x_i = [p_{ix}, v_{ix}, p_{iy}, v_{iy}]^T，对应参数维数 d = 4*5/2 + 2*4 = 10 + 8 = 18。
    注意：(A, B) 仅用于底层物理环境仿真与离线验算（r_{PK}、Theorem 1），在线 RL 学习过程完全不使用 (A, B)。
    """
    A_blk = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=float)
    B_blk = np.array([[0.0], [1.0]], dtype=float)
    A = np.kron(np.eye(2), A_blk)   # blockdiag([0 1; 0 0], [0 1; 0 0])
    B = np.kron(np.eye(2), B_blk)   # blockdiag([0; 1], [0; 1])
    Gamma = np.eye(4, dtype=float)  # 内耦合矩阵 Gamma = I_4
    mu = 1.0                        # 耦合强度 mu = 1
    K0 = np.kron(np.eye(2), np.array([[5.0, 5.0]], dtype=float))  # 初始镇定增益 K^0
    return A, B, Gamma, mu, K0


@dataclass
class DoSSchedule:
    intervals: np.ndarray  # shape (K_dos, 2)
    topo_indices: np.ndarray  # shape (K_dos,)
    tau0: float
    N0: float
    varsigma: float


def generate_dos_schedule(
    T: float,
    tau0: float,
    N0: float,
    varsigma: float,
    rng: np.random.Generator,
    allowed_modes: tuple[int, ...] = (1, 2, 3, 4),
    start_after: float = 0.25,
) -> DoSSchedule:
    """生成满足 Letter Definitions 1-2 的随机互不相交 DoS 攻击区间序列。

    - Definition 1（攻击频率界）：N(t_0, t) <= N_0 (t - t_0)
    - Definition 2（攻击时长/占空比界）：T_U(t) <= varsigma + tau_0 (t - t_0)
    每个攻击区间随机对应 Scenario 1..4 之一。
    """
    if tau0 <= 0.0 or N0 <= 0.0:
        return DoSSchedule(np.zeros((0, 2)), np.zeros((0,), dtype=int), tau0, N0, varsigma)

    # Keep total attacks <= floor(N0 * T) and total duration <= tau0 * T + varsigma * 0.5
    max_attacks = max(1, int(np.floor(N0 * T)))
    avail_T = max(0.0, T - start_after - 0.1)
    total_dur = min(tau0 * T, 0.92 * avail_T)
    if total_dur < 0.05 or avail_T < 0.1:
        return DoSSchedule(np.zeros((0, 2)), np.zeros((0,), dtype=int), tau0, N0, varsigma)

    # Ensure gaps allow clean normal windows
    min_dur = 0.05
    min_gap = 0.10
    while max_attacks > 1 and (max_attacks * min_dur > total_dur or max_attacks * min_dur + (max_attacks - 1) * min_gap > avail_T):
        max_attacks -= 1

    w = rng.dirichlet(np.ones(max_attacks))
    durs = min_dur + (total_dur - max_attacks * min_dur) * w

    free_gap = max(0.0, avail_T - np.sum(durs) - (max_attacks - 1) * min_gap)
    gap_splits = rng.dirichlet(np.ones(max_attacks + 1)) * free_gap

    intervals = np.zeros((max_attacks, 2), dtype=float)
    cur = start_after + gap_splits[0]
    for k in range(max_attacks):
        intervals[k, 0] = cur
        intervals[k, 1] = cur + durs[k]
        cur = intervals[k, 1] + min_gap + gap_splits[k + 1]

    topo_indices = rng.choice(allowed_modes, size=max_attacks, replace=True).astype(int)
    return DoSSchedule(intervals=intervals, topo_indices=topo_indices, tau0=tau0, N0=N0, varsigma=varsigma)


def query_dos_mode(t_val: float, schedule: DoSSchedule) -> int:
    """Return active topology index: 0 if normal, 1..4 if inside a DoS interval."""
    for idx in range(schedule.intervals.shape[0]):
        if schedule.intervals[idx, 0] <= t_val < schedule.intervals[idx, 1]:
            return int(schedule.topo_indices[idx])
    return 0


@dataclass
class ExploratoryDataset:
    t: np.ndarray
    dt: float
    delta_t: float
    xi0_traj: np.ndarray  # shape (Nt, N, n) modal coords in normal eigenvector basis V0
    vb_traj: np.ndarray   # shape (Nt, N, m) behavior control in V0 basis
    sigma_traj: np.ndarray  # shape (Nt,) active mode index
    window_starts: np.ndarray  # integer indices into t
    window_is_normal: np.ndarray  # bool array
    normal_window_count: int
    discarded_window_count: int
    schedule: DoSSchedule


def _exploration_noise(t_val: float, N: int, m: int, freq_bank: np.ndarray, phase_bank: np.ndarray) -> np.ndarray:
    """Deterministic multi-frequency sinusoidal excitation in V0 modal space: shape (N, m)."""
    # Sum of rich incommensurate sinusoids across frequencies so every (k, axis) is PE-rich
    # freq_bank shape: (N, m, n_freqs), phase_bank shape: (N, m, n_freqs)
    waves = np.sin(freq_bank * t_val + phase_bank)
    return 1.8 * np.mean(waves, axis=-1)


def collect_exploratory_data(
    topologies: dict[int, TopologyMode],
    A: np.ndarray,
    B: np.ndarray,
    Gamma: np.ndarray,
    mu: float,
    K0: np.ndarray,
    schedule: DoSSchedule,
    T_learn: float = 12.0,
    dt: float = 0.001,
    delta_t: float = 0.02,
    rng: np.random.Generator | None = None,
    e0: np.ndarray | None = None,
) -> ExploratoryDataset:
    """Simulate exploratory behavior policy v^b = -K0 xi + eta and separate normal/attack windows."""
    if rng is None:
        rng = np.random.default_rng(0)

    N = topologies[0].laplacian.shape[0]
    n = A.shape[0]
    m = B.shape[1]
    V0 = topologies[0].eigenvectors

    Nt = int(round(T_learn / dt)) + 1
    t = np.linspace(0.0, T_learn, Nt)

    if e0 is None:
        e_state = rng.normal(0.0, 1.5, size=(N, n))
    else:
        e_state = e0.copy()

    # Build incommensurate frequency bank for PE across all modes and axes
    n_freqs = 8
    base_freqs = np.linspace(1.1, 17.3, n_freqs)
    freq_bank = np.zeros((N, m, n_freqs))
    phase_bank = rng.uniform(0.0, 2.0 * np.pi, size=(N, m, n_freqs))
    for k in range(N):
        for axis in range(m):
            freq_bank[k, axis, :] = base_freqs + 0.37 * k + 0.19 * axis

    # Precompute active mode on midpoint/full grid and vectorized exploration noise
    t_mid = t[:-1] + 0.5 * dt
    sig_grid = np.zeros(Nt, dtype=int)
    sig_mid = np.zeros(Nt - 1, dtype=int)
    for idx_d in range(schedule.intervals.shape[0]):
        a_d, b_d = schedule.intervals[idx_d, 0], schedule.intervals[idx_d, 1]
        m_d = int(schedule.topo_indices[idx_d])
        sig_grid[(t >= a_d) & (t < b_d)] = m_d
        sig_mid[(t_mid >= a_d) & (t_mid < b_d)] = m_d

    # Vectorized multi-frequency sinusoids: shape (Nt, N, m) and (Nt-1, N, m)
    eta_grid = 1.8 * np.mean(np.sin(t[:, None, None, None] * freq_bank[None, :, :, :] + phase_bank[None, :, :, :]), axis=-1)
    eta_mid = 1.8 * np.mean(np.sin(t_mid[:, None, None, None] * freq_bank[None, :, :, :] + phase_bank[None, :, :, :]), axis=-1)

    xi0_traj = np.zeros((Nt, N, n), dtype=float)
    vb_traj = np.zeros((Nt, N, m), dtype=float)
    sigma_traj = sig_grid.copy()

    AT = A.T
    GT = Gamma.T
    BT = B.T
    K0T = K0.T
    laps = {sig: topologies[sig].laplacian for sig in topologies}

    def step_rhs(e_mat: np.ndarray, sig: int, eta_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """计算连续动力学右端项（对应 Letter Eq.(1) 与 Supplement Appendix B.2-B.3）。"""
        L_sig = laps[sig]
        # 投影到正常模态坐标 xi_0 = (V_0^T \otimes I_n) e，矩阵形式等价于 V_0^T @ e_mat
        xi0 = V0.T @ e_mat
        if sig == 0:
            # 正常通信模态 (t in R)：施加行为探索策略 v^b = -K^0 xi_0 + eta（Letter Eq.(4) 上方定义）
            vb = -xi0 @ K0T + eta_mat
            u_phys = V0 @ vb
        else:
            # DoS 攻击模态 (t in U)：无线通信与同步控制通路受阻，执行 fail-safe 零输入 u_i = 0
            vb = np.zeros((N, m), dtype=float)
            u_phys = np.zeros((N, m), dtype=float)
        # 误差微分方程 dot{e} = (I_N \otimes A - mu L_sigma \otimes Gamma) e + (I_N \otimes B) u
        e_dot = e_mat @ AT - mu * (L_sig @ e_mat) @ GT + u_phys @ BT
        return e_dot, xi0, vb

    # 四阶 Runge-Kutta (RK4) 数值积分（步长 dt=0.001s，保证积分精度远高于窗口尺度 Delta_t=0.02s）
    for it in range(Nt - 1):
        s0 = int(sig_grid[it])
        sm = int(sig_mid[it])
        s1 = int(sig_grid[it + 1])
        k1, xi0_cur, vb_cur = step_rhs(e_state, s0, eta_grid[it])
        xi0_traj[it] = xi0_cur
        vb_traj[it] = vb_cur

        k2, _, _ = step_rhs(e_state + 0.5 * dt * k1, sm, eta_mid[it])
        k3, _, _ = step_rhs(e_state + 0.5 * dt * k2, sm, eta_mid[it])
        k4, _, _ = step_rhs(e_state + dt * k3, s1, eta_grid[it + 1])
        e_state = e_state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    _, xi0_end, vb_end = step_rhs(e_state, int(sig_grid[-1]), eta_grid[-1])
    xi0_traj[-1] = xi0_end
    vb_traj[-1] = vb_end

    # 按采样步长 delta_t 切分窗口并严格隔离攻击污染数据（Algorithm D1 Step 2）
    # 只要窗口 [t_j, t_j + delta_t] 内任意时刻发生 DoS (sigma != 0)，整窗完整丢弃，防止零输入数据污染 Bellman 回归
    steps_per_win = int(round(delta_t / dt))
    window_starts = np.arange(0, Nt - steps_per_win, steps_per_win, dtype=int)
    window_is_normal = np.zeros(len(window_starts), dtype=bool)
    for w_idx, s_idx in enumerate(window_starts):
        window_is_normal[w_idx] = bool(np.all(sigma_traj[s_idx : s_idx + steps_per_win + 1] == 0))

    normal_count = int(np.sum(window_is_normal))
    discarded_count = int(len(window_starts) - normal_count)

    return ExploratoryDataset(
        t=t,
        dt=dt,
        delta_t=delta_t,
        xi0_traj=xi0_traj,
        vb_traj=vb_traj,
        sigma_traj=sigma_traj,
        window_starts=window_starts,
        window_is_normal=window_is_normal,
        normal_window_count=normal_count,
        discarded_window_count=discarded_count,
        schedule=schedule,
    )
