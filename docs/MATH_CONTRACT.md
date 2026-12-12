# L0 数值契约 · CPU / float64

**复验**　在项目根目录安装 `python -m pip install -e ".[test]"` 后运行 `python -B -m pytest -q`。全套验收写入 `outputs/l0_verification_report.json` 和 `outputs/l0_convergence.md`。未建立 Git 提交时，提交信息为 `null`，报告另存各源码与测试的 SHA-256。

## 1　状态、时间与参数化

状态及四种估计均为 `[B,D]`，各行独立。解析场接受标量时间或 `[B]`；求解器传入标量，网格 `[N+1]` 与状态同精度。数据端为 0，噪声端为 1，`sampling_grid(N)` 严格递减。通用求解器可按给定单调网格双向积分，始终使用 $\Delta t=t_{i+1}-t_i$，不取绝对值。

$$z_t=\alpha z_0+\sigma\varepsilon,\quad \varepsilon\sim\mathcal N(0,I)\perp z_0,\qquad (\alpha,\sigma,\dot\alpha,\dot\sigma)=(1-t,t,-1,1).$$

固定 $(z_t,t)$ 后，`z0`、`epsilon`、`velocity` 是后验均值坐标，`score` 是边际对数密度梯度。$W=\alpha\dot\sigma-\dot\alpha\sigma=1$，$\hat v=\dot\alpha\hat z_0+\dot\sigma\hat\varepsilon$，$\hat s=-\hat\varepsilon/\sigma$。

$$\hat z_0=(\dot\sigma z_t-\sigma\hat v)/W,\qquad \hat\varepsilon=(\alpha\hat v-\dot\alpha z_t)/W.$$

`convert` 仅接受 $[10^{-5},1-10^{-5}]$（边界可配置），越界或分母奇异抛 `ValueError`。直接求解析场在两端均合法。GMM 权重 `[K]`、均值 `[K,D]`、对角**方差** `[K,D]` 或正定协方差 `[K,D,D]`。边际为 $(\alpha\mu_k,\alpha^2\Sigma_k+\sigma^2 I)$；Cholesky 求解，log-sum-exp 归一化责任度 `[B,K]`，按责任度加权条件均值求速度。

## 2　诊断、误差与统计

轨迹加速度 $a=\partial_tu+J_z u\,u$ 由方向 $(u,1)$ 的 JVP 求出。几何曲率 $\kappa=\|a-\langle a,\hat u\rangle\hat u\|_2/\|u\|_2^2$，其中 $\hat u=u/\|u\|_2$；速度不超过 $10^{-12}$ 时返回保护值 0，不代表静止点的几何曲率有定义。

解码器 $D_c(z)=Az+c\|z\|_2^2b$，$A$ 为 `[M,D]`，$b$ 为 `[M]`。以参考终点 $z$ 和数值误差 $e$ 计算 $\Delta D=(A+2cbz^\top)e+c\|e\|_2^2b$。雅可比用谱范数。增益扫描固定同一轨迹，选取线性与非线性误差同向的例子；**不假设任意方向均单调放大**。

轻量恢复测试的损失是所有样本、所有坐标平方误差的均值 $\sum_{i,j}e_{ij}^2/(BD)$。收敛试验使用终点二范数，不做损失归约；以四档 $h$ 回归 $\log E$ 对 $\log h$。零分布每次从同一真实样本池无放回抽取两组、组间不重叠，跨次可复用；报告均值向量差的二范数及其经验分位数，不是 FID。

## 3　成本口径

所有求解及诊断通过 `EvaluationContext`。一次物理前向记一次 `model_calls`；普通场记无条件分支。`sample_forward_equivalents` 按每个原始样本经历的分支数计，不乘批量。CFG 拆分／拼批分别为 2／1 次前向，均计条件和无条件各 1、等价前向 2。`diagnostic_model_calls` 是总前向的子集；一次运动学诊断含取速度和 JVP 两次场求值。解码与解析雅可比分开记。

Euler 每步 1 次、Heun 默认 2 次；只有显式允许才能在最终数据端跳过校正，记录开关和次数。接受与拒绝分别计数，拒步不退还前向。耗时自上下文构造至读取快照；峰值为进程驻留内存高水位（MiB），非单次积分增量。
