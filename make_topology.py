r"""网络拓扑与 4 类 DoS 攻击图生成器（对应正文 Eq.(1)-(3) 与补充材料 Appendix B.2-B.3）。

本模块负责构建：
1. 正常通信模态 (sigma = 0)：无向连通图及其 Laplacian 矩阵 L_0、正交特征分解 L_0 = V_0 Lambda_0 V_0^T；
2. 4 类典型 DoS 攻击模态 (sigma in {1, 2, 3, 4})：权值衰减、连通断边、多分量分裂与全网孤立；
3. 严密校验特征向量正交性 (V^T V = I_N) 与重构精度，为正交切换坐标变换 T_{hg} = V_h^T V_g \otimes I_n (Letter Eq.(3)) 提供基础。
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class TopologyMode:
    """单个通信模态下的图结构与谱分解结果。"""

    name: str
    adjacency: np.ndarray       # 对称邻接矩阵 [a_{ij,sigma}]
    laplacian: np.ndarray       # 图拉普拉斯矩阵 L_sigma = D_sigma - A_sigma (Supplement Appendix B.2)
    eigenvalues: np.ndarray     # 升序特征值 0 = lambda_1 <= lambda_2 <= ... <= lambda_N
    eigenvectors: np.ndarray    # 正交特征向量矩阵 V_sigma (满足 V_sigma^T V_sigma = I_N)
    zero_multiplicity: int      # 零特征值重数（即当前图的连通分量个数 c）


def _laplacian_from_adj(adj: np.ndarray) -> np.ndarray:
    """由无向加权邻接矩阵计算 Laplacian：L_sigma = sum_{e in E} w_{e,sigma} b_e b_e^T (Letter Eq.(1) 附近定义)。"""
    deg = np.diag(np.sum(adj, axis=1))
    return deg - adj


def _build_mode(name: str, adj: np.ndarray) -> TopologyMode:
    """对给定邻接矩阵构建对称 Laplacian 并执行正交谱分解 L_sigma = V_sigma Lambda_sigma V_sigma^T。"""
    adj = 0.5 * (adj + adj.T)
    np.fill_diagonal(adj, 0.0)
    lap = _laplacian_from_adj(adj)
    eigvals, eigvecs = np.linalg.eigh(lap)
    eigvals = np.maximum(eigvals, 0.0)
    # 清除半正定矩阵数值求解产生的极小负/正浮点噪声（把 < 1e-12 归零以准确识别零特征值）
    eigvals[eigvals < 1e-12] = 0.0
    zero_mult = int(np.sum(eigvals < 1e-10))

    # 单元测试：严格校验 V_sigma^T V_sigma = I_N（决定 Letter Eq.(3) 中 T_{hg} 的严格正交性）及分解重构误差
    orth_err = np.linalg.norm(eigvecs.T @ eigvecs - np.eye(adj.shape[0]))
    recon_err = np.linalg.norm(lap - eigvecs @ np.diag(eigvals) @ eigvecs.T)
    if orth_err > 1e-10 or recon_err > 1e-10:
        raise ValueError(f"Eigendecomposition check failed for {name}: orth={orth_err}, recon={recon_err}")

    return TopologyMode(
        name=name,
        adjacency=adj,
        laplacian=lap,
        eigenvalues=eigvals,
        eigenvectors=eigvecs,
        zero_multiplicity=zero_mult,
    )


def build_network_topologies(N: int) -> dict[int, TopologyMode]:
    """为 N 个智能体生成正常模态 (0) 与 4 类 DoS 攻击模态 (1..4)（对应 Supplement Appendix B.2）。"""
    if N < 4:
        raise ValueError("N must be at least 4.")

    # 正常模态 (sigma = 0)：无向环形 + 2-hop 弦边 + 两条跨直径长弦，确保连通且 0 = lambda_{1,0} < lambda_{2,0}
    adj0 = np.zeros((N, N), dtype=float)
    for i in range(N):
        j1 = (i + 1) % N
        j2 = (i + 2) % N
        adj0[i, j1] = adj0[j1, i] = 1.0
        adj0[i, j2] = adj0[j2, i] = 1.0
    adj0[0, N // 2] = adj0[N // 2, 0] = 1.0
    if N >= 8:
        adj0[N // 4, (3 * N) // 4] = adj0[(3 * N) // 4, N // 4] = 1.0

    mode0 = _build_mode("Normal (sigma=0)", adj0)
    if mode0.zero_multiplicity != 1:
        raise RuntimeError(f"Normal graph must be connected, got zero multiplicity {mode0.zero_multiplicity}")

    # 攻击场景 1（权值衰减，Supplement Appendix B.2 Scenario 1）：
    # 部分通信链路发生丢包导致边权降低 (0 < w_{e,1} < w_{e,0})，但图仍保持单一连通分量 (lambda_{2,1} > 0)
    adj1 = adj0.copy()
    for i in range(N):
        j2 = (i + 2) % N
        adj1[i, j2] = adj1[j2, i] = 0.25
        if i % 2 == 0:
            j1 = (i + 1) % N
            adj1[i, j1] = adj1[j1, i] = 0.40
    mode1 = _build_mode("Scenario 1: Weight Degradation", adj1)

    # 攻击场景 2（部分断边但仍连通，Supplement Appendix B.2 Scenario 2）：
    # 删除大部分弦边仅保留主环与两条弦边，代数连通度下降但生成子图依然连通 (zero_mult == 1)
    adj2 = np.zeros((N, N), dtype=float)
    for i in range(N):
        j1 = (i + 1) % N
        adj2[i, j1] = adj2[j1, i] = 1.0
    adj2[0, 2] = adj2[2, 0] = 1.0
    adj2[0, N // 2] = adj2[N // 2, 0] = 1.0
    mode2 = _build_mode("Scenario 2: Edge Deletion (Connected)", adj2)

    # 攻击场景 3（网络分裂，Supplement Appendix B.2 Scenario 3）：
    # 切断割边集使网络分裂为 c >= 2 个连通分量（N>=12 时为 3 个分量），产生 c 个零特征值
    # （注意：对应主文 Fig.1(a) 中展示的红虚线+叉号断边图）
    adj3 = adj0.copy()
    half = N // 2
    for i in range(N):
        for j in range(N):
            if (i < half <= j) or (j < half <= i):
                adj3[i, j] = 0.0
    if N >= 12:
        q3 = half + (N - half) // 2
        for i in range(half, N):
            for j in range(half, N):
                if (i < q3 <= j) or (j < q3 <= i):
                    adj3[i, j] = 0.0
    mode3 = _build_mode("Scenario 3: Network Partition", adj3)

    # 攻击场景 4（全网通信与控制通道瘫痪，Supplement Appendix B.2 Scenario 4）：
    # 所有节点间耦合边完全断开 (L_4 = 0, lambda_{k,4} == 0)，进入全孤立开环演化
    adj4 = np.zeros((N, N), dtype=float)
    mode4 = _build_mode("Scenario 4: Full Isolation", adj4)

    return {0: mode0, 1: mode1, 2: mode2, 3: mode3, 4: mode4}


if __name__ == "__main__":
    for N_test in (6, 12, 20):
        modes = build_network_topologies(N_test)
        print(f"=== N={N_test} ===")
        for k, m in modes.items():
            print(
                f"  Mode {k} ({m.name}): zero_mult={m.zero_multiplicity}, "
                f"lambda_2={m.eigenvalues[1]:.4f}, lambda_max={m.eigenvalues[-1]:.4f}"
            )
