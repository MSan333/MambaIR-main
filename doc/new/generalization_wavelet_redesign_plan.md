# GFTW-MambaIR 泛化与频率拓扑重构方案

> 状态：方案已确认，代码实现与远端集成测试进行中（2026-11-25）  
> 基线：MambaIRv2-light ×4 经典单图超分辨率  
> 目标分支：`exp/generalization-wavelet-redesign`  
> 数据根目录：`/home/guoshuaile/pyproject/data`  
> 编写日期：2026-11-25

## 1. 研究目标与边界

本方案针对当前 MFAMambaIR 在 Set14 验证指标较好、但在 B100、Urban100 和 Manga109 上泛化不足的问题进行重构。研究目标不是继续堆叠 MFA、TSSM 和 DSTA，而是在可复现的 MambaIRv2-light 基线上形成三个相互独立、能够分别消融、又能最终组合的创新点：

1. 频率风格域随机化，解决单一 DIV2K 内容分布造成的跨数据集泛化不足；
2. 频率—拓扑引导多路扫描，替换会丢失或聚合 token 的 DSTA；
3. 残差保真的线性小波双分支，在不破坏 baseline 主干的前提下显式增强高频恢复。

总体模型暂命名为 **GFTW-MambaIR**，即 Generalization-aware Frequency-Topology Wavelet MambaIR。

本阶段只形成研究与实现方案，不直接修改模型代码，不启动长时间训练。

## 2. 已确认的实验事实

### 2.1 数据集状态

远端已经具备以下数据：

| 用途 | 路径 | 数量 |
|---|---|---:|
| DIV2K 训练 HR | `/home/guoshuaile/pyproject/data/DIV2K/DIV2K_train_HR` | 800 |
| DIV2K 训练 LR ×4 | `/home/guoshuaile/pyproject/data/DIV2K/DIV2K_train_LR_bicubic/X4` | 800 |
| DIV2K 验证 HR | `/home/guoshuaile/pyproject/data/DIV2K/DIV2K_valid_HR` | 100，已确认 |
| DIV2K 验证 LR ×4 | `/home/guoshuaile/pyproject/data/DIV2K/DIV2K_valid_LR_bicubic/X4` | 100，已确认 |
| Set5 | `/home/guoshuaile/pyproject/data/SR/Set5` | 5 |
| Set14 | `/home/guoshuaile/pyproject/data/SR/Set14` | 14 |
| B100 | `/home/guoshuaile/pyproject/data/SR/B100` | 100 |
| Urban100 | `/home/guoshuaile/pyproject/data/SR/Urban100` | 100 |
| Manga109 | `/home/guoshuaile/pyproject/data/SR/Manga109` | 109 |

DIV2K validation 将作为开发阶段唯一的 checkpoint 选择集。Set5、Set14、B100、Urban100、Manga109 不再参与模型选择，只用于最终冻结模型后的测试。

### 2.2 现有结果的正确计算

| 模型 | Set5 | Set14 | B100 | Urban100 | Manga109 | 等权均值 |
|---|---:|---:|---:|---:|---:|---:|
| MambaIRv2-light 官方结果 | 32.5100 | 28.8400 | 27.7500 | 26.8200 | 31.2400 | 29.4320 |
| MFA-only | 32.5055 | 28.8633 | 27.7149 | 26.7057 | 31.1006 | 29.3780 |
| MFA+DSTA | 32.4607 | 28.8746 | 27.7248 | 26.6709 | 31.1750 | 29.3812 |

必须纠正旧报告中的两处计算错误：

- MFA-only 的五数据集均值是 29.3780，不是 29.298；相对官方基线下降 0.0540 dB，不是 0.134 dB。
- MFA+DSTA 相对 MFA-only 的等权均值只增加 0.0032 dB，不是 0.083 dB。

当前结果只能说明 Set14 上存在正增益、复杂纹理数据集上存在负迁移，不能证明 DSTA 有稳定贡献。

### 2.3 当前问题不是典型的后期训练过拟合

- MFA+DSTA 在 Set14 上最佳 28.8758 dB，出现在 470k；最终约 28.8670 dB，下降 0.0088 dB。
- MFA resume2 最佳与最终差约 0.0036 dB。

验证曲线没有出现严重的后期崩塌。更准确的问题是：

1. checkpoint 长期由 Set14 选择，导致验证域偏置；
2. MFA 对 Urban100、Manga109 的高频结构产生负迁移；
3. 当前实验没有在相同代码、数据和推理协议下复现 baseline；
4. MFA-only 的多阶段训练重置了 Adam 状态和迭代计数，不是连续 500k；
5. v3 使用 batch 16，而官方配置的有效 batch 为 32，相同 iteration 下见到的训练 crop 数量不同。

## 3. 现有模块处置决定

### 3.1 MFA

MFA 暂停作为最终创新点，保留代码供消融对照。主要原因：

- 参数量从 789,680 增加到 1,077,251，增加约 36.4%；
- 固定 Haar 子带经过卷积、双线性上采样和大核门控后重新混合，没有重建约束；
- 三级大核 CFSG 不能保证学习到频率增强而非普通空间卷积；
- 在 Urban100 和 Manga109 上分别下降约 0.1143 和 0.1394 dB。

### 3.2 DSTA

DSTA 不再作为主创新点，保留为负结果和消融对照。当前窗口包含 256 token，`keep_ratio=0.75`、`group_size=4` 时：

```text
Top-K 保留：192
剩余 token：64
聚合 token：64 / 4 = 16
最终 KV：192 + 16 = 208
KV 缩减比例：18.75%
```

其理论问题包括：

- Top-K 选择不可导；
- weighted mean 只能为被聚合 token 提供弱梯度，无法可靠学习选择边界；
- 展平排序后四个一组不保证二维邻近；
- 聚合 token 只使用组内第一个位置作为相对位置；
- 动态 topk、argsort、gather 和 mask 重构抵消了注意力缩减收益。

### 3.3 当前 WaveMamba

当前 WaveMamba 只作为原型，不直接开始完整训练。需要修复：

- `3C -> C -> 3C` 高频投影不是无损变换；
- 跨频带模块采用全局 `L×L` 注意力，破坏线性复杂度；
- `num_heads` 没有实际用于多头划分；
- 频率扫描使用 LL 特征梯度，没有直接利用 LH、HL、HH；
- 缺少原始 HF 恒等旁路；
- 缺少逐模块消融和独立 baseline 对照。

## 4. 总体研究假设

### H1 泛化假设

DIV2K 的纹理与内容分布不足以覆盖 Urban100 和 Manga109。训练期在保证 LR-HR 配对一致的条件下随机化高频统计，可以降低模型对 DIV2K 特有纹理分布的依赖，并以零推理开销提高跨数据集泛化。

### H2 扫描假设

高频结构的方向连续性比 token 是否属于 Top-K 更重要。根据边缘方向和局部拓扑选择预定义连续扫描路径，可以比 token 聚合更好地保持建筑线条、漫画笔画与周期纹理，同时保留全部 token。

### H3 小波残差假设

高频增强应作为受控、可回退的残差分支，而不是替换大部分主干。使用带恒等子带旁路、零初始化残差门和线性交互的小波分支，可以在控制参数和延迟的前提下改善高频恢复。

## 5. 创新点一：频率风格域随机化

英文名称：Frequency-Domain Style Randomization，简称 **FDSR**。

### 5.1 目标

通过训练期频率统计增强扩大内容域覆盖，重点改善 Urban100 和 Manga109，不增加推理参数或延迟。

### 5.2 基本算法

对一个 HR crop `Y_i` 和随机 donor crop `Y_j` 执行一层 Haar DWT：

```text
DWT(Y_i) = {LL_i, LH_i, HL_i, HH_i}
DWT(Y_j) = {LL_j, LH_j, HL_j, HH_j}
```

对每个高频子带 `b` 计算通道统计量 `μ_i^b, σ_i^b, μ_j^b, σ_j^b`。采样：

```text
λ ~ Beta(α, α)
μ_mix = (1-λ) μ_i + λ μ_j
σ_mix = (1-λ) σ_i + λ σ_j
H_i_norm = (H_i - μ_i) / (σ_i + ε)
H_i_aug = clamp_energy(σ_mix * H_i_norm + μ_mix)
```

保持 `LL_i` 不变，通过 IWT 得到增强 HR：

```text
Y_i_aug = IWT(LL_i, LH_i_aug, HL_i_aug, HH_i_aug)
```

随后必须从 `Y_i_aug` 重新生成对应的 bicubic LR，不能直接复用原 LR。优先复用项目已有 MATLAB 风格 resize 实现，保证与测试退化协议一致。

### 5.3 稳定性约束

- 高频能量倍率初始限制在 `[0.85, 1.15]`，稳定后再测试 `[0.75, 1.33]`；
- 增强概率从 0 线性升到 0.25，最多测试到 0.5；
- 保留原始样本与增强样本混合训练；
- 不改变 LL，避免颜色和全局亮度出现明显偏移；
- IWT 后裁剪到合法范围，并检查饱和像素比例；
- 对图像边界使用与原训练一致的反射处理。

### 5.4 可选辅助损失

```text
L_total = L_pixel + λ_wave L_wave
L_wave = Σ_b w_b ||DWT(SR)_b - DWT(HR)_b||_1
```

建议从 `λ_wave=0.02` 开始，候选为 `{0, 0.01, 0.02, 0.05}`。不允许一开始使用较大的频域损失，以免换取锐化但损害 PSNR。

### 5.5 代码落点

计划新增：

```text
basicsr/data/frequency_style_randomization.py
```

计划修改：

```text
basicsr/data/paired_image_dataset.py
basicsr/losses/losses.py
basicsr/losses/__init__.py
```

配置项：

```yaml
frequency_style_aug:
  enabled: true
  probability: 0.25
  beta_alpha: 0.5
  energy_min: 0.85
  energy_max: 1.15
  warmup_iter: 50000
```

### 5.6 消融实验

| 编号 | LL | HF 统计混合 | 重新生成 LR | 频域损失 | 目的 |
|---|---:|---:|---:|---:|---|
| F0 | — | — | — | — | baseline |
| F1 | 固定 | 是 | 是 | 否 | 验证纯增强 |
| F2 | 固定 | 随机增益 | 是 | 否 | 排除 donor 影响 |
| F3 | 固定 | 是 | 是 | 是 | 验证增强与监督协同 |
| F4 | 混合 | 是 | 是 | 是 | 检查 LL 混合是否有害 |

## 6. 创新点二：频率—拓扑引导多路扫描 ASSM

英文名称：Frequency-Topology Guided Multi-Route ASSM，简称 **FTG-ASSM**。

### 6.1 目标

替换 DSTA 和现有单标量频率路由，在不删除 token 的情况下改善二维结构在一维 SSM 序列中的连续性。

### 6.2 方向与拓扑描述子

从浅层特征或小波高频图构造局部梯度：

```text
g_x = Sobel_x(F)
g_y = Sobel_y(F)
J_xx = Pool(g_x²)
J_yy = Pool(g_y²)
J_xy = Pool(g_x g_y)
θ = 0.5 atan2(2J_xy, J_xx - J_yy)
c = sqrt((J_xx-J_yy)² + 4J_xy²) / (J_xx + J_yy + ε)
```

其中 `θ` 表示主方向，`c` 表示方向一致性。

### 6.3 预定义扫描路径

以 16×16 window 为基本单元预计算可逆 permutation：

1. 水平蛇形扫描；
2. 垂直蛇形扫描；
3. 主对角连续扫描；
4. 副对角连续扫描；
5. Hilbert 或 Z-order 局部连续扫描；
6. MambaIRv2 原语义排序作为保底路径。

禁止在每次 forward 中求解 TSP。所有基础 permutation 预计算为 buffer，路由器只选择路径或组合路径。

### 6.4 路由方式

窗口级路由器输入：

```text
[mean(|LH|), mean(|HL|), mean(|HH|), orientation_histogram, coherence, pooled_semantic]
```

输出每条路径的 logits。训练时使用 Gumbel-Softmax straight-through，推理时采用 argmax 硬路由。路径选择只改变顺序，不改变 token 数量。

为降低抖动与开销：

- 同一 stage 共享一次路径选择；
- 相邻 block 交替使用正向和逆向路径；
- 路由残差门零初始化；
- 初期固定为 baseline 语义排序，经过 warmup 后逐步开放拓扑路由。

### 6.5 平移等变性检查

动态路径可能破坏平移等变性，必须增加单元测试：

```text
E_shift = ||T(Model(x)) - Model(T(x))||_1
```

分别测试 1、2、4、8 像素平移、水平翻转、垂直翻转和 90° 旋转。路径方向必须随几何变换同步映射，不允许固定方向标签造成系统性偏差。

### 6.6 代码落点

计划新增：

```text
basicsr/archs/modules/frequency_topology_scan.py
```

计划修改或新增：

```text
basicsr/archs/gftw_mambair_arch.py
basicsr/archs/modules/__init__.py
```

核心接口：

```python
class FrequencyTopologyRouter(nn.Module):
    def forward(self, x, x_size, hf_descriptor):
        # return route_logits, hard_route_id
        ...

class FTG_ASSM(ASSM):
    def forward(self, x, x_size, token, hf_descriptor=None):
        ...
```

### 6.7 消融实验

| 编号 | 语义路由 | 方向描述子 | 多路路径 | 是否保留全部 token |
|---|---:|---:|---:|---:|
| S0 | 是 | 否 | 否 | 是 |
| S1 | 否 | 是 | 是 | 是 |
| S2 | 是 | 是 | 是 | 是 |
| S3 | 是 | 是 | 水平/垂直两路 | 是 |
| S4 | 是 | 是 | 六路 | 是 |
| S5 | — | — | DSTA 对照 | 否或聚合 |

除 PSNR 外必须记录路由分布，避免所有窗口塌缩到同一路径。

## 7. 创新点三：残差保真的线性小波双分支

英文名称：Loss-Preserving Residual Wavelet Branch，简称 **LRWB**。

### 7.1 设计原则

1. baseline 主干保留；
2. 小波模块只预测残差；
3. LL、LH、HL、HH 均有恒等旁路；
4. 不使用全局 `L×L` 空间注意力；
5. 分支输出用零初始化门加入主干；
6. 参数增加目标不超过 10%，延迟增加目标不超过 15%。

### 7.2 推荐结构

```text
F_in ───────────────→ MambaIRv2 主干 ──────────────→ F_main
  │
  └→ DWT → LL ─→ 轻量 LL block ───────────────┐
          ├→ LH ┐                              │
          ├→ HL ├→ HF depthwise block ────────┤
          └→ HH ┘                              │
                    线性跨频带调制              │
                    LL/HF 恒等残差               │
                              IWT → W_res ───────┘

F_out = F_main + γ · W_res,  γ 初始化为 0
```

### 7.3 高频保真

不再使用不可逆的直接压缩：

```text
HF_cat = concat(LH, HL, HH)
HF_out = HF_cat + γ_hf · HFBlock(HF_cat, condition_from_LL)
LL_out = LL + γ_ll · LLBlock(LL, condition_from_HF)
```

`γ_hf`、`γ_ll` 初始为 0。这样训练初期 IWT 能恢复原始浅层特征的小波表示，学习模块只逐步添加残差。

### 7.4 线性跨频带调制

禁止全局 token-to-token cross-attention。推荐使用通道调制：

```text
s_ll = GAP(LL)
s_hf = concat(GAP(|LH|), GAP(|HL|), GAP(|HH|))

[scale_hf, bias_hf] = MLP_ll(s_ll)
gate_ll = sigmoid(MLP_hf(s_hf))

HF_mod = HF × (1 + scale_hf) + bias_hf
LL_mod = LL × gate_ll
```

复杂度约为 `O(HWC + C²)`，不会产生 `L²` 注意力矩阵。

### 7.5 部署位置

第一版只部署一个 LRWB，候选位置：

1. `conv_first` 后、第一 stage 前；
2. 第二 stage 后；
3. body 输出、`conv_after_body` 前。

优先测试 body 中后段单点部署，不在 75% stage 中重复插入。只有单点模块证明有效后才测试共享权重的双点部署。

### 7.6 消融实验

| 编号 | 原始 HF 旁路 | 交互形式 | 部署数 | 高频损失 |
|---|---:|---|---:|---:|
| W0 | — | — | 0 | 否 |
| W1 | 是 | 无 | 1 | 否 |
| W2 | 是 | 通道调制 | 1 | 否 |
| W3 | 是 | 通道调制 | 1 | 是 |
| W4 | 是 | 通道调制、共享权重 | 2 | 是 |
| W5 | 否 | 当前 `3C→C→3C` | 多个 | 否 |

## 8. 新架构与配置文件规划

计划新增：

```text
basicsr/archs/gftw_mambair_arch.py
basicsr/archs/modules/frequency_style_randomization.py
basicsr/archs/modules/frequency_topology_scan.py
basicsr/archs/modules/residual_wavelet_branch.py
options/train/gftw_mambair/train_GFTWMambaIR_lightSR_x4.yml
options/test/gftw_mambair/test_GFTWMambaIR_lightSR_x4.yml
```

若 FDSR 完全位于数据管线，则实际文件应放在 `basicsr/data/`，避免把训练增强耦合到网络结构。

建议配置开关：

```yaml
network_g:
  type: GFTWMambaIR
  use_ftg_assm: false
  use_lrwb: false
  route_types: [horizontal, vertical, diag_main, diag_anti, hilbert, semantic]
  wavelet_residual_init: 0.0

datasets:
  train:
    use_frequency_style_aug: false

train:
  wavelet_loss_weight: 0.0
```

所有创新点必须能独立关闭，使 `use_ftg_assm=false`、`use_lrwb=false`、`use_frequency_style_aug=false` 时严格退化为 baseline。

## 9. 实验协议重建

### 9.1 本地基线

在实现任何创新前必须完成两个基线：

1. 官方 checkpoint 在当前数据和当前推理脚本下的五数据集复测；
2. 当前代码环境中从头训练的 MambaIRv2-light ×4。

基线配置：

```text
训练集：DIV2K train 800
验证集：DIV2K valid 100
放大倍数：×4
GT crop：192
LR crop：48
有效 batch：32
优化器：Adam, betas=(0.9,0.99)
初始学习率：2e-4
总 iteration：500k
milestones：[250k, 400k, 450k, 475k]
损失：L1
seed：10；最终候选再使用另外两个固定 seed
```

不允许用 Set14 选择 best checkpoint。

### 9.2 两阶段训练预算

为避免每个想法直接消耗 500k：

#### 快速筛选

```text
100k 或 150k iteration
相同 batch 和数据协议
只看 DIV2K-valid 整体与纹理分层指标
```

若候选模块同时满足以下情况则停止：

- DIV2K-valid 不优于同预算 baseline；
- 高频区域误差没有改善；
- 参数或延迟明显超预算；
- 路由塌缩或梯度不稳定。

#### 完整训练

只有通过筛选的单模块方案才训练 500k。完整训练先使用 seed 10，再对最终候选补足三个 seed。

### 9.3 checkpoint 选择

候选 checkpoint 只由 DIV2K-valid 确定。建议使用：

```text
score = PSNR_Y + 0.1 × normalized_texture_PSNR
```

如果组合指标会引入争议，则主实验只使用 DIV2K-valid PSNR_Y，纹理指标仅作诊断。

Set5、Set14、B100、Urban100、Manga109 在模型和超参数冻结后统一测试。

## 10. 评价指标

### 10.1 主指标

- PSNR，Y 通道，crop border=4；
- SSIM，Y 通道，crop border=4；
- 每个数据集独立报告，不用单一平均值替代；
- 五数据集等权均值只作为汇总，不作为标准榜单指标。

### 10.2 泛化诊断

- DIV2K-valid 与五测试集之间的 PSNR gap；
- 按 HR Sobel/小波能量将图像或 patch 分为低、中、高纹理三组；
- 高频子带 L1 误差；
- 边缘区域 PSNR；
- 平移、翻转、旋转一致性误差；
- 每图配对 PSNR 差值分布。

### 10.3 效率指标

- 参数量；
- MACs/FLOPs，明确输入 LR 尺寸；
- RTX 4090 单卡 batch=1 延迟：预热 20 次，测量 100 次，报告中位数与 P90；
- 峰值显存；
- 128×128 和接近实际切块尺寸的 LR 输入分别测试；
- 记录是否触发 chop inference。

### 10.4 统计可靠性

- 最终候选至少三个 seed；
- 报告均值和标准差；
- 对 baseline 与候选做每图 paired bootstrap；
- 0.01–0.02 dB 的单次差异不直接宣称有效。

## 11. 完整消融矩阵

| 实验 | FDSR | FTG-ASSM | LRWB | 目的 |
|---|---:|---:|---:|---|
| B0 | 否 | 否 | 否 | 严格 baseline |
| A1 | 是 | 否 | 否 | 创新点一独立贡献 |
| A2 | 否 | 是 | 否 | 创新点二独立贡献 |
| A3 | 否 | 否 | 是 | 创新点三独立贡献 |
| C1 | 是 | 是 | 否 | 泛化与扫描协同 |
| C2 | 是 | 否 | 是 | 泛化与小波协同 |
| C3 | 否 | 是 | 是 | 扫描与小波协同 |
| Full | 是 | 是 | 是 | 完整模型 |
| N1 | 否 | 否 | MFA | 与旧创新对照 |
| N2 | 否 | DSTA | MFA | 与当前 v3 对照 |

不要求所有组合都完成三个 seed。先用单 seed 筛选，只有最终 Full 和最强单模块方案补足统计实验。

## 12. 成功标准与停止条件

### 12.1 单创新点成功标准

满足大部分条件才保留：

- 三 seed 五数据集等权平均提升至少 0.04–0.05 dB；
- 不出现任一主要数据集稳定下降超过 0.03 dB；
- Urban100 或 Manga109 至少一个稳定提升 0.05 dB 以上；
- 参数增加不超过 10%；
- 推理中位延迟增加不超过 15%；
- paired bootstrap 支持提升不是由少量图像偶然造成。

### 12.2 停止条件

- 只提升 Set14，其他数据集普遍下降；
- 依赖测试集反复调参后才能获得增益；
- 模块名称强调频率，但高频误差没有改善；
- 参数增加超过 20% 且增益不足 0.05 dB；
- 动态路由长期塌缩为单一路径；
- 需要不可复现的多次手工续训才能达到最好结果。

## 13. 实施顺序

### 阶段 0：安全与可复现性

1. 移除代码和文档中的硬编码实验平台密钥，并撤销已暴露密钥；
2. 固定依赖版本、CUDA、PyTorch 和 selective scan 扩展版本；
3. 增加数据配对检查、随机种子记录和配置快照；
4. 保存 best、latest 与完整 optimizer/scheduler state；
5. 区分真正 resume 与只加载预训练权重的 fine-tune。

### 阶段 1：基线复现

1. 官方 checkpoint 本地复测；
2. 从头训练 baseline；
3. 建立 DIV2K-valid checkpoint 选择；
4. 生成固定格式实验报告。

### 阶段 2：FDSR

1. 实现并做像素范围、频谱能量、LR-HR 配对测试；
2. 100k 筛选；
3. 确认无推理开销；
4. 通过后完成 500k。

### 阶段 3：FTG-ASSM

1. 预计算路径和逆路径；
2. 实现路由与梯度测试；
3. 做等变性测试和路由分布可视化；
4. 100k 筛选，随后完整训练。

### 阶段 4：LRWB

1. 实现 DWT/IWT 精确重建测试；
2. 保证零门时输出与 baseline 一致；
3. 实现线性跨频带调制；
4. 单点部署筛选，再决定是否双点共享。

### 阶段 5：组合与论文材料

1. 只组合已经独立有效的模块；
2. 完成三 seed；
3. 完成效率、纹理分层和统计分析；
4. 输出定量表、可视化、失败案例和消融结论。

## 14. 2025–2026 CCF-A 主要依据

1. MambaIRv2: Attentive State Space Restoration，CVPR 2025  
   https://openaccess.thecvf.com/content/CVPR2025/html/Guo_MambaIRv2_Attentive_State_Space_Restoration_CVPR_2025_paper.html

2. Adaptive Dropout: Unleashing Dropout across Layers for Generalizable Image Super-Resolution，CVPR 2025  
   https://openaccess.thecvf.com/content/CVPR2025/html/Xu_Adaptive_Dropout_Unleashing_Dropout_across_Layers_for_Generalizable_Image_Super-Resolution_CVPR_2025_paper.html

3. TSP-Mamba: The Travelling Salesman Problem Meets Mamba for Image Super-resolution and Beyond，CVPR 2025  
   https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_TSP-Mamba_The_Travelling_Salesman_Problem_Meets_Mamba_for_Image_Super-resolution_CVPR_2025_paper.html

4. CATANet: Efficient Content-Aware Token Aggregation for Lightweight Image Super-Resolution，CVPR 2025  
   https://openaccess.thecvf.com/content/CVPR2025/html/Liu_CATANet_Efficient_Content-Aware_Token_Aggregation_for_Lightweight_Image_Super-Resolution_CVPR_2025_paper.html

5. Enhancing Image Restoration Transformer via Adaptive Translation Equivariance，ICCV 2025  
   https://openaccess.thecvf.com/content/ICCV2025/html/Hu_Enhancing_Image_Restoration_Transformer_via_Adaptive_Translation_Equivariance_ICCV_2025_paper.html

6. Emulating Self-attention with Convolution for Efficient Image Super-Resolution，ICCV 2025  
   https://openaccess.thecvf.com/content/ICCV2025/html/Lee_Emulating_Self-attention_with_Convolution_for_Efficient_Image_Super-Resolution_ICCV_2025_paper.html

7. Not All Degradations Are Equal: A Targeted Feature Denoising Framework for Generalizable Image Super-Resolution，ICCV 2025  
   https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Not_All_Degradations_Are_Equal_A_Targeted_Feature_Denoising_Framework_ICCV_2025_paper.html

8. IAFMNet: Information-Aware Feature Modulation for Efficient Super-Resolution，CVPR 2026  
   https://openaccess.thecvf.com/content/CVPR2026/html/Xu_IAFMNet_Information-Aware_Feature_Modulation_for_Efficient_Super-Resolution_CVPR_2026_paper.html

9. UCAN: Unified Convolutional Attention Network for Expansive Receptive Fields in Lightweight Super-Resolution，CVPR 2026  
   https://openaccess.thecvf.com/content/CVPR2026/html/Tan_UCAN_Unified_Convolutional_Attention_Network_for_Expansive_Receptive_Fields_in_CVPR_2026_paper.html

10. HDW-SR: High-Frequency Guided Diffusion Model based on Wavelet Decomposition for Image Super-Resolution，CVPR 2026  
    https://openaccess.thecvf.com/content/CVPR2026/html/Yang_HDW-SR_High-Frequency_Guided_Diffusion_Model_based_on_Wavelet_Decomposition_for_CVPR_2026_paper.html

11. Beyond the Ground Truth: Enhanced Supervision for Image Restoration，CVPR 2026  
    https://openaccess.thecvf.com/content/CVPR2026/html/Ryou_Beyond_the_Ground_Truth_Enhanced_Supervision_for_Image_Restoration_CVPR_2026_paper.html

## 15. 最终建议

实际实施仍按阶段 0 和阶段 1 的门槛执行。没有可复现 baseline，就不能把组合模型的单次结果直接解释为三个创新均有效。三个创新点的独立验证优先级为：

```text
FDSR > LRWB > FTG-ASSM
```

原因是 FDSR 实施成本最低、无推理开销，最直接针对泛化；LRWB 已有原型但需要结构性修复；FTG-ASSM 的潜在创新性最高，但动态路径的工程和稳定性风险也最高。

现有 MFA、DSTA 与当前 WaveMamba 应作为历史对照保留，不应删除，以便论文中完整呈现负结果、设计迭代和消融证据。

## 16. 2026-11-25 最新实现落地

当前分支：`exp/generalization-wavelet-redesign`。

### 16.1 创新点一 FDSR

实现文件：`basicsr/data/frequency_paired_image_dataset.py`。

- 仅训练阶段执行，验证和测试完全使用原始 `PairedImageDataset`；
- 对 HR patch 做一级 Haar 分解，严格保留 LL；
- 分别对 LH、HL、HH 的逐通道均值和标准差与随机 donor 做 Beta 插值；
- 高频标准差比限制在 `[0.67, 1.5]`，避免早期方案出现不受控频谱漂移；
- 从增强后的 HR 用 MATLAB-compatible bicubic 重新生成 LR，消除 LR/HR 标签错配；
- 正式配置概率为 0.25，无推理参数和推理耗时。

### 16.2 创新点二 FTG-ASSM

实现文件：`basicsr/archs/modules/frequency_topology_scan.py`。

- 保留 MambaIRv2 的语义字典与所有 token，不再采用 DSTA 式 token 丢弃/聚合；
- 每个 16×16 block 计算水平、垂直、两种对角频率能量和方向相干性；
- 在水平蛇形、垂直蛇形、主对角 zigzag、反对角 zigzag、Morton 五条路径中动态选择；
- 排序键为“语义类别优先、拓扑位置次优先”，因而同时保留原 ASSM 语义邻域和二维连续性；
- 离散路径用于实际排序，soft route embedding 注入 selective-scan prompt，使路由器可从重建损失获得梯度；
- 无 token 剪枝，避免旧 DSTA 方案在纹理密集测试集上的不可逆信息损失。

### 16.3 创新点三 LRWB

实现文件：`basicsr/archs/modules/residual_wavelet_branch.py`。

- 直接使用真实 Haar LL/LH/HL/HH 子带，不再用 `3C→C→3C` 压缩替代可逆分解；
- LL 与三组 HF 都有显式 identity bypass，学习模块只预测残差；
- 跨频交互改为全局池化后的通道仿射调制，避免旧方案的全局 `L×L` 注意力；
- 所有残差头和调制输出层零初始化，初始时模块应逐值退化为 identity；
- 只在主干深层特征出口部署一次，以限制参数、显存和过拟合风险。

### 16.4 总模型、配置与判定边界

- 总模型：`basicsr/archs/gftw_mambair_arch.py`，注册名 `GFTWMambaIR`；
- 正式训练：`options/train/gftw_mambair/train_GFTWMambaIR_lightSR_x4.yml`；
- 冒烟训练：`options/train/gftw_mambair/train_GFTWMambaIR_lightSR_x4_smoke.yml`；
- 五测试集评估：`options/test/gftw_mambair/test_GFTWMambaIR_lightSR_x4.yml`。

“代码已经实现”只表示模块、开关、配置和测试链路具备；它不等价于“创新已被实验验证”。正式结论必须等待 baseline、A1/A2/A3 独立消融、组合实验和至少三 seed 统计。组合训练只用于先验证工程链路，不能替代消融。
