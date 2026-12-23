# L1｜单卡 A100 受控双 AE 实验

实验问题：在相同压缩形状与 FM 预算下，改变 KL 正则强度后，少步采样的退化来自潜变量终点误差，还是来自解码器的局部放大？比较对象是同一模型、同一噪声和标签下的低预算结果与参考端之差，不能仅由 β 的大小推断机制。

## 1. 环境和验收门槛

以下为 Linux Bash 命令，先在**包含 L1 代码的项目根目录**执行。使用一张可见 A100，建议 Python 3.11。已有匹配集群驱动的 PyTorch CUDA 环境可略过创建环境和安装 torch 的步骤。不要把 Windows CPU 虚拟环境复制到 GPU 机器。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "torch==2.10.0" "torchvision==0.25.0"
python -m pip install -e ".[test,l1]"
python -m pip check
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA 不可用，停止正式实验"
assert torch.cuda.device_count() == 1
assert torch.cuda.is_bf16_supported()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PY
python -B -m pytest -q -rs
```

GPU 上 `test_cuda_smoke.py` 必须通过，不能跳过。CPU 上允许仅该项跳过。混合运行 L0/L1 测试不会重写冻结的 L0 报告。需要公开复验时记录 `git rev-parse HEAD`、`git status --short` 及 `python -m pip freeze`。下面各块在同一 shell 依次执行。

### 查看运行进度

已安装项目的环境可用 `python -c "import tqdm"` 检查依赖，缺失时运行 `python -m pip install "tqdm>=4.64"`。
训练进度按步显示，FM 恢复后从已保存步数继续。Loss 为最近一次记录的批次值。
评测先跑 Heun 128 和 256，再做轨迹诊断及其余 11 组采样，最后计算真实数据基线。
每组按批次显示进度，ETA 只估算当前阶段。FID 和 KID 库函数运行期间只显示阶段名称。

进度写入标准错误。使用 `2>&1 | tee logs/eval.log` 时，进度按行记录，长循环约每 5 秒刷新一次，
可在另一终端运行 `tail -f logs/eval.log`。评测报告仍在全部完成后写入。

## 2. 先跑冒烟，不下载图像或 Inception

用全新输出目录。模拟 40/20/20 个训练、验证、测试样本；只训练 VAE 两步、FM 六步，在第三步保存后重启。评测用 16 个同源配对样本。CPU 可改 `device=cpu`；Windows 可直接用项目的 `.venv\Scripts\python.exe` 代替 `python`。

```bash
device=cuda
smoke_cfg=configs/l1_smoke.yaml
smoke=outputs/l1_smoke_$(date +%Y%m%d_%H%M%S)
python scripts/run_l1_train_vae.py --config "$smoke_cfg" --output "$smoke" --device "$device"
python scripts/run_l1_extract_latents.py --ae-dir "$smoke" --device "$device"
python scripts/run_l1_train_fm.py --config "$smoke_cfg" --ae-dir "$smoke" --seed 101 --stop-after 3 --device "$device"
python scripts/run_l1_train_fm.py --config "$smoke_cfg" --ae-dir "$smoke" --seed 101 --resume --device "$device"
python scripts/run_l1_evaluate.py --config "$smoke_cfg" --ae-dir "$smoke" --seed 101 --budget smoke --device "$device"
python - "$smoke/fm_101/eval_smoke_321.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    report = json.load(stream)
assert report["sample_count"] == 16 and len(report["results"]) == 12
assert report["reference"]["steps"] == 128
assert report["reference_convergence"]["latent_ok"]
assert report["reference"]["fid"] is None
assert all(row["cost"]["forward_equivalents_per_sample"] == row["nfe"] for row in report["results"])
print("L1 smoke OK:", report["pair_hash"])
PY
```

合成数据用池化 RGB 走通特征、分层覆盖和零分布接口；rFID、FID、KID、对应增量以及 FID 收敛判据为 `null`。这不是图像质量结果。正式实验不允许缺依赖时降级到代理特征。

## 3. 正式训练：两种 AE × 三个 FM 种子

只有冒烟通过才执行。需要 CIFAR-10 和 clean-fid 官方 Inception 权重，首次可联网下载或提前在计算节点按库要求缓存。建议先核对数据盘和 GPU 配额。两种 AE 固定相同初始化种子、划分、结构、训练步数，只改 β。超参数、步数和参考容差是本仓库的实验预设，不是经测试集优化的结论。

```bash
root=outputs/l1_cifar10
fm=configs/l1_cifar10_fm_base.yaml
for level in low high; do
  ae="$root/ae_${level}_kl"
  python scripts/run_l1_train_vae.py --config "configs/l1_cifar10_ae_${level}_kl.yaml" --output "$ae" --device cuda
  python scripts/run_l1_extract_latents.py --ae-dir "$ae" --device cuda
  for seed in 101 202 303; do
    python scripts/run_l1_train_fm.py --config "$fm" --ae-dir "$ae" --seed "$seed" --device cuda
  done
done
```

- CIFAR-10 原训练池按种子 1729 划为 45,000 train 和 5,000 val；10,000 test 独立。哈希包含数据集名、分区名、种子和索引顺序。训练和尺度拟合只读 train。两种 AE 均固定最终步，不使用验证或测试指标挑选权重。
- VAE 输入 RGB 为 [-1,1]。重建项是所有样本和像素的 L1 均值，KL 是相对标准正态的逐维 KL 均值；总 KL 先按维求和再按样本平均。训练重参数采样，重建统计与缓存取后验均值。`ae_summary.json` 记录每维/总 KL、后验方差、协方差谱、熵有效秩、径向能量和最终权重的 val/test rFID。测试 rFID 仅供最终报告，不能据此改模型。
- `latent_scale` 为训练集所有后验均值元素总体标准差的倒数，不减均值；`use_latent_scale: false` 时固定为 1。`latent_cache.json` 绑定 AE 文件、划分、变换、尺度和 dtype；训练前校验哈希。训练或恢复均使用同一份缓存，不要覆盖原目录。
- FM 使用独立高斯噪声、线性插值、均匀时间、单位权重和元素均方误差；可显式设 `p_t: logit_normal` 采用标准正态的 sigmoid。A100 默认 BF16 训练，FP32 权重与 EMA，评测使用最终 EMA、FP32、无 CFG。`fm_summary.json` 记录训练图像数、参数量、时间、内存和显存。FLOPs 是首步前反向中 PyTorch 支持算子的计数乘步数，不含优化器和全部硬件开销。
- 训练中断后只重启对应组合，例如 `python scripts/run_l1_train_fm.py --config "$fm" --ae-dir "$root/ae_low_kl" --seed 101 --device cuda --resume`。固定训练计划不变，恢复模型、EMA、优化器、调度器、数据排列、游标、全局步数、Python/NumPy/Torch 和设备 RNG。配置不匹配会停止。

## 4. 验证集筛查与测试集确认

先跑 10K。可更换 `--sample-seed` 做配对重复，两个 AE 用相同的种子列表。检查参考端是否收敛，确认协议和所有权重冻结后，才单独执行 50K 确认。不要用 50K 测试结果回选模型、优化器或采样参数。

```bash
evaluate_all() {
  local budget="$1" sample_seed="$2" level seed
  for level in low high; do
    for seed in 101 202 303; do
      python scripts/run_l1_evaluate.py --config "$fm" --ae-dir "$root/ae_${level}_kl" \
        --seed "$seed" --sample-seed "$sample_seed" --budget "$budget" --device cuda
    done
  done
}
evaluate_all screen_10k 321
```

最终确认（手动执行）：

```bash
evaluate_all confirm_50k 321
```

每个 `fm_<seed>/eval_<budget>_<sample_seed>.json` 对应一个固定 EMA。核对 `pair_hash` 与 checkpoint SHA-256 后再汇总：

1. 同一批 z₁ 和循环类别标签先比较 Heun 128/256 NFE（64/128 步）。参考端取 256。默认终点 L2 均值 ≤ 0.05 且 |ΔFID| ≤ 0.1；越界发出警告。若 `reference_convergence.converged` 不为真，增量只用于排查，不能声称参考已收敛。
2. Euler 与 Heun 均跑 4、8、16、32、64、128 NFE，4/8 为主终点。Heun 128 复用第一次结果。`delta_fid`、`delta_kid` 均为本行减去同一组合的 Heun 256。`nfe` 是每个样本的预算，`cost` 中原始账本计数按批求和，另列每样本及全样本等价前向。诊断单独记账。
3. 固定前 256 个配对样本，记录缩放 latent 终点 L2、连续 RGB（[-1,1]，量化前）终点 L2 和二者比值（分母加 1e-12）。解码映射含除以训练尺度。沿参考轨迹记录加速度、曲率、速度场空间雅可比谱范数；终点另记解码器谱范数。谱范数为幂迭代估计，不是严格上界。
4. 正式评测将 RGB 裁剪、舍入至 uint8 [0,255]，固定 `clean-fid==0.1.35` 的 clean 预处理、Inception、FID 和 KID 函数。10K 对比 val、50K 对比 test；记录缓存名、版本、划分哈希。KID 采用 100 个至多 1,000 样本子集，固定种子。每次从真实特征池抽取两个不相交半集，报告 real-vs-real FID/KID 的均值与分位数；由于样本量不同，不直接从主指标中扣除。每类覆盖率为同标签生成特征中至少有一点落在该真实特征的同类最近邻半径内的真实样本比例。
