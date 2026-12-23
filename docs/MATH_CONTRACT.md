# L0 数值契约 · CPU / float64

**复验**　在项目根目录安装 `python -m pip install -e ".[test]"` 后运行 `python -B -m pytest -q`。验收统一使用一个 PyTorch 计算线程。全套结果写入 `outputs/l0_verification_report.json` 和 `outputs/l0_convergence.md`。`git.commit` 为运行时的 HEAD，`dirty=true` 表示工作区有变更，请用报告中的 SHA-256 核对实际源码、测试和配置。没有提交时记录 `null`。

## 1　状态、时间与参数化

通用状态和四种估计为 `[B,...]`，样本独立；标量或 `[B]` 时间沿非批次轴广播。GMM 解析场仍限 `[B,D]`。数据端为 0，噪声端为 1。`sampling_grid(N, dtype=state.dtype, device=state.device)` 生成严格递减的 `[N+1]` 网格。求解器传入标量时间，可双向积分，始终使用 $\Delta t=t_{i+1}-t_i$，不取绝对值。

$$z_t=\alpha z_0+\sigma\varepsilon,\quad \varepsilon\sim\mathcal N(0,I)\perp z_0,\qquad (\alpha,\sigma,\dot\alpha,\dot\sigma)=(1-t,t,-1,1).$$

固定 $(z_t,t)$ 后，`z0`、`epsilon`、`velocity` 是后验均值坐标，`score` 是边际对数密度梯度。$W=\alpha\dot\sigma-\dot\alpha\sigma=1$，$\hat v=\dot\alpha\hat z_0+\dot\sigma\hat\varepsilon$，$\hat s=-\hat\varepsilon/\sigma$。

$$\hat z_0=(\dot\sigma z_t-\sigma\hat v)/W,\qquad \hat\varepsilon=(\alpha\hat v-\dot\alpha z_t)/W.$$

`convert` 仅接受 $[10^{-5},1-10^{-5}]$（边界可配置），越界或分母奇异抛 `ValueError`。直接求解析场在两端均合法。GMM 权重 `[K]`、均值 `[K,D]`、对角**方差** `[K,D]` 或正定协方差 `[K,D,D]`。边际为 $(\alpha\mu_k,\alpha^2\Sigma_k+\sigma^2 I)$；Cholesky 求解，log-sum-exp 归一化责任度 `[B,K]`，按责任度加权条件均值求速度。

## 2　诊断、误差与统计

轨迹加速度 $a=\partial_tu+J_z u\,u$ 由方向 $(u,1)$ 的 JVP 求出。几何曲率 $\kappa=\|a-\langle a,\hat u\rangle\hat u\|_2/\|u\|_2^2$，其中 $\hat u=u/\|u\|_2$，内积和范数覆盖每个样本的全部非批次轴；速度不超过 $10^{-12}$ 时返回保护值 0，不代表静止点的几何曲率有定义。

解码器 $D_c(z)=Az+c\|z\|_2^2b$，$A$ 为 `[M,D]`，$b$ 为 `[M]`。以参考终点 $z$ 和数值误差 $e$ 计算 $\Delta D=(A+2cbz^\top)e+c\|e\|_2^2b$。雅可比用谱范数。增益扫描固定同一轨迹，选取线性与非线性误差同向的例子；**不假设任意方向均单调放大**。

`velocity_jacobian` 精确返回 `[B,D,D]`，默认保护上限 `max_dimension=128`。高维可用 `estimate_spectral_norm(context, state, time=t)` 估计固定时刻的速度场雅可比谱范数，`time=None` 则估计解码器。要求映射确定、样本独立；以局部随机向量启动 $J^\top J$ 幂迭代，返回每个样本的 $\|Jq\|_2$，不构造稠密矩阵。有限次结果不是严格上界，也不是 Frobenius 范数。

轻量恢复测试的损失是所有样本、所有坐标平方误差的均值 $\sum_{i,j}e_{ij}^2/(BD)$。收敛试验使用终点二范数，不做损失归约；以四档 $h$ 回归 $\log E$ 对 $\log h$。零分布每次从同一真实样本池无放回抽取两组、组间不重叠，跨次可复用；报告均值向量差的二范数及其经验分位数，不是 FID。

## 3　成本口径

所有求解及诊断通过 `EvaluationContext`。一次物理前向记一次 `model_calls`。无 CFG 时默认记无条件分支；固定标签的单分支场设 `is_conditional=True`，每次只记条件分支 1、等价前向 1。`sample_forward_equivalents` 按每个原始样本经历的分支数计，不乘批量。CFG 下忽略该开关，拆分／拼批分别为 2／1 次前向，均计条件和无条件各 1、等价前向 2。`diagnostic_model_calls` 是总前向的子集；一次运动学诊断含取速度和 JVP 两次场求值。解码与解析雅可比分开记。

`jvp_calls`、`vjp_calls` 独立统计方向导数和转置乘积，不再折算成前向次数。精确速度雅可比复用一次前向，做 $D$ 次 VJP。谱范数估计做 $n$ 次 JVP、$n-1$ 次 VJP；当 $n>1$ 时另有一次构造反向映射的前向。Euler 每步 1 次、Heun 默认 2 次；只有显式允许才能在最终数据端跳过校正，记录开关和次数。接受与拒绝分别计数，拒步不退还前向。

上下文绑定首个输入设备，不跨设备复用。`peak_memory_mb` 是进程驻留内存高水位；`peak_cuda_memory_mb` 是该 CUDA 设备自进程启动或上次外部重置以来的张量分配峰值（均为 MiB，非单次积分增量），CPU 时为 `null`。耗时自构造至快照，不强制同步 GPU。
