# TextureGeneralizationMambaIR v3：连续路由、扩展感受野与纹理自相似监督

> 分支：`exp/texture-generalization-v3-continuity-erf-selfsim`  
> 基线提交：`fb7068a`（v2.1-CCFA）  
> 形成日期：2026-12-04

## 1. 结论先行

v2.1 是明确正向但尚未完成目标的结果。340k EMA best 的五集均值为
`29.4242 / 0.8305`，相对上一版 GFTW 的 `29.3915 / 0.8297` 提升
`+0.0327 dB / +0.0008`，但仍低于官方 MambaIRv2-light 基线
`29.4320 / 0.8311`，差距仅 `0.0078 dB / 0.0006`。

这组结果已经足以支撑硕士论文中的一个研究方向和核心实验章节，但还不能作为
“全面超过 baseline”的最终结论。更关键的是，真实 checkpoint 诊断发现 TC-LSS
拓扑路由落入均匀平凡解，因此当前增益不能完整归因于三个创新点。v3 的目标不是
推倒重训，而是在保留 v2.1 已有增益的前提下修复路由，并用低风险、零初始化或
仅训练期机制补齐剩余差距。

## 2. v2.1 340k 五集实测

评测权重：`net_g_best_340000.pth` 的 `params_ema`；Y 通道；crop border 4；
Set5、Set14、B100、Urban100、Manga109 等权平均。

| 数据集 | 官方 baseline | GFTW v1 | v2.1 340k | 相对 baseline | 相对 GFTW |
|---|---:|---:|---:|---:|---:|
| Set5 | 32.5100 / .8992 | 32.5158 / .8988 | **32.5306 / .8993** | +.0206 / +.0001 | +.0148 / +.0005 |
| Set14 | 28.8400 / .7878 | 28.8580 / .7873 | **28.8685 / .7880** | +.0285 / +.0002 | +.0105 / +.0007 |
| B100 | 27.7500 / .7426 | 27.7313 / .7416 | **27.7365 / .7420** | -.0135 / -.0006 | +.0052 / +.0004 |
| Urban100 | 26.8200 / .8079 | 26.7153 / .8047 | **26.7622 / .8058** | -.0578 / -.0021 | +.0469 / +.0011 |
| Manga109 | 31.2400 / .9182 | 31.1370 / .9159 | **31.2233 / .9174** | -.0167 / -.0008 | +.0863 / +.0015 |
| 等权均值 | **29.4320 / .8311** | 29.3915 / .8297 | **29.4242 / .8305** | -.0078 / -.0006 | +.0327 / +.0008 |

结果表明 v2.1 已显著修复 Urban100 和 Manga109 的历史负迁移，其中 Manga109
补回约 84%，Urban100 补回约 45%。剩余问题集中在 B100、Urban100 和五集 SSIM，
而不是 Set5/Set14 的常规重建能力。

## 3. 代码审计：为什么必须有 v3

### 3.1 TC-LSS 路由平凡坍缩

对当前 EMA checkpoint 和真实 DIV2K 图像前向后，10 个 TC-LSS 层出现一致现象：

- 五路 softmax 最大概率仅 `0.200019～0.200043`，随机均匀值为 `0.2`；
- 条件熵为 `1.6094378 ≈ ln(5)`；
- batch marginal 几乎严格为 `[.2,.2,.2,.2,.2]`；
- soft shifted JS 很小，但平移前后硬路由一致率只有 `44.6%～64.4%`；
- 日志中的 `l_scan_consistency≈1e-11` 是均匀平凡解，不是路由已经学好。

原因是现有目标只有 shifted JS 和边缘分布均衡。令每个块都输出均匀分布可以同时
把两个目标降至接近零。训练时 Gumbel hard route 因而近似随机，推理时 argmax 又由
极小数值差决定，形成 train/eval 错配。此外，直接平均 `rank_0` 和 `rank_1` 后排序
不保证所得序列是任一合法局部扫描排列。

### 3.2 其余模块状态

- 独立正反向 Selective Scan 已学习，融合权重并非恒定；
- EC-HFRC 实际生效：stage 2/4 gate、校正权重和 residual scale 均已离开初始化；
- LL 保持恒等、方向核和双阶段部署正确；
- TPFR 调度和频带增益扰动实际生效；
- EMA、PSNR/SSIM 独立选模、auto-resume、辅助损失退火均正确。

因此 v2.1 指标提升是真实的，但更可能由双向扫描、EC-HFRC、TPFR和随机路由正则
共同产生，不能把 TC-LSS 的“结构自适应路由”作为已验证创新。

## 4. 2025–2026 CCF-A 依据与取舍

### 4.1 直接采用的思想

1. [MaIR, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Li_MaIR_A_Locality-_and_Continuity-Preserving_Mamba_for_Image_Restoration_CVPR_2025_paper.html)
   证明局部性、扫描连续性和逐通道序列融合对图像复原有效。v3 借鉴其“合法连续
   扫描”原则，不再混合两个 rank 数值。
2. [ESC, ICCV 2025 Highlight](https://www.openaccess.thecvf.com/content/ICCV2025/papers/Lee_Emulating_Self-attention_with_Convolution_for_Efficient_Image_Super-Resolution_ICCV_2025_paper.pdf)
   使用共享 `13×13` 大核和输入相关动态小核，仅处理部分通道；Urban100 ×4 有明确
   增益。v3 借鉴部分通道、共享大核和动态门控，而非扩大全部通道卷积。
3. [UCAN, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Tan_UCAN_Unified_Convolutional_Attention_Network_for_Expansive_Receptive_Fields_in_CVPR_2026_paper.html)
   以部分通道 Large-Kernel Distillation 扩大有效感受野，在 Manga109 ×4 和 B100
   上表现突出。v3 用低秩/深度可分大核增强 HF 分支。
4. [CASR, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Guo_CASR_A_Robust_Cyclic_Framework_for_Arbitrary_Large-Scale_Super-Resolution_with_CVPR_2026_paper.html)
   用 patch correlation 对齐维护重复结构自相似。v3 只移植轻量、训练期相关矩阵
   约束，不引入扩散模型和超像素依赖。
5. [FRAMER, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Choi_FRAMER_Frequency-Aligned_Self-Distillation_with_Adaptive_Modulation_Leveraging_Diffusion_Priors_for_CVPR_2026_paper.html)
   说明频率分解和自适应门控可避免对所有区域施加同强度监督。v3 用梯度/小波能量
   只在纹理区域加强自相似损失。

### 4.2 明确不进入主分支的方案

- 不引入扩散或感知损失：当前目标是确定性 bicubic PSNR/SSIM，会改变优化目标；
- 不引入完整 TSP 动态排序：实现和速度风险过高，不符合一次低风险微调；
- 不引入 blind-SR Adaptive Dropout：其证据对应未知退化，可能降低干净 bicubic 上限；
- 不继续叠加全通道固定方向卷积：v2.1 已经覆盖，边际收益和创新性有限。

## 5. v3 三个创新点

### 5.1 CBR-TC-LSS：置信、均衡且平移一致的合法连续扫描

目标是修复 v2.1 的数学平凡解，同时尽量复用已经学习的双向扫描参数。

- 保留 soft shifted JS，约束平移前后概率一致；
- 新增条件熵 `E[H(p(route|block))]` 最小化，使单块路由具有置信度；
- 保留 `KL(mean(p)||Uniform)`，防止所有块塌到同一路；
- 二者组合等价于最大化块与路由之间的互信息；
- topology temperature 从 `1.0` 退火到 `0.3`；
- 只生成一个合法 rank；shift 视图用于一致性，不再平均两个 rank 数值；
- 记录 pmax、条件熵、路由直方图、硬平移一致率和 descriptor energy。

验收：训练后平均 pmax `>0.55`，硬平移一致率 `>0.80`，五条路均有样本，最大单路
占比 `<0.80`，同时 DIV2K-valid 不低于载入权重。

### 5.2 PC-DLK-HFRC：部分通道动态大核跨频带高频校正

目标是补 Urban100 长线条、Manga109 笔画和 B100 自然纹理，又不破坏 v2.1 输出。

- LL 继续严格恒等；
- 只对约 `C/4`（至少 12/16）个纹理通道应用大有效感受野深度卷积；
- 使用可分或扩张大核，避免完整 `13×13×C×C` 开销；
- 增加轻量跨 HF 频带交互，解决 v2.1 `groups=3` 只能带内混合的问题；
- 新增投影零初始化，通过残差门插入，载入 v2.1 时初始行为接近原模型；
- stage 2/4 共享可共享的核或保持总参数增量受控。

验收：LL 数值误差 `<1e-7`；新增分支初始 delta 为零；总参数相对官方 baseline
增量不超过 10%；Urban/Manga 至少一个获得 `≥0.03 dB` 增益。

### 5.3 TG-SCA：纹理门控自相似相关对齐

这是纯训练期损失，不增加推理参数和时延。

- 对 SR/HR 的低维亮度、梯度或 HF 描述做 patch tokenization；
- L2 归一化后计算局部或降采样相关矩阵；
- 对齐 `Corr(SR)` 和 `Corr(HR)`；
- 用 HR 梯度/小波 HF 能量生成 detached texture gate；
- 平坦区权重接近零，重复窗格和漫画线条区域权重更高；
- 控制 token 数和邻域大小，保证 192 crop、global batch 32 可训练；
- 训练后段余弦退火到零，最终由干净 L1 锁定 PSNR。

验收：相同输入损失近零；破坏重复纹理后损失显著增大；平坦区损失显著低于纹理区；
反向梯度有限且无 NaN；推理图完全不含此模块。

## 6. 一次微调成功的风险控制

没有任何研究方案能数学保证一次训练就是最优。这里的“一次成功”定义为把失败概率
降到最低，而不是承诺结果。采用以下约束：

1. v2.1 继续训练到 500k，不中断；
2. v3 从 v2.1 最终 EMA best 加载，不从随机初始化训练；
3. 新增推理分支零初始化；路由修复不新增必须加载的参数；
4. 先跑 forward parity、梯度、参数量、显存和 1k smoke；
5. 低学习率微调 `50k～80k`，而不是重新跑 500k；
6. TPFR 在 v3 微调中关闭或保持极低概率，直接贴合干净 bicubic 测试分布；
7. 自相似、HF、gradient loss 在后半程退火到零或极低权重；
8. 每 5k 验证 DIV2K-valid；在 20k/50k/最终进行五集冻结测试；
9. 保留 PSNR-best、SSIM-best 和 latest 三类 checkpoint，不用单一指标覆盖。

推荐初始协议：Adam，LR `5e-5`，global batch 32，EMA `0.999`，总计 80k；
40k/60k/70k 降学习率；纹理相关损失 0～50k 逐步衰减，最后 20k 以 L1 为主。
具体权重必须用 smoke 中的实际损失量级校准，不能直接照搬其他模型的绝对权重。
首次 smoke 显示自相似项在 `loss_weight=0.01` 时过强，因此正式配置降为
`0.001`，目标是使其在常规 batch 上约占像素损失 1%～5%，并在后半程归零。

## 7. 最终实验矩阵与论文判定

最低实验矩阵：

- A0：同代码 MambaIRv2-light baseline；
- A1：v2.1 full；
- A2：A1 + CBR-TC-LSS；
- A3：A2 + PC-DLK-HFRC；
- A4：A3 + TG-SCA（v3 full）；
- 路由统计、HF/LL 误差、参数/FLOPs/延迟、纹理/平坦区域分组结果；
- 至少对 baseline 和 full 做 3 seeds，报告 mean±std。

最终 GO 标准：

- 五集 PSNR 均值至少 `>29.4320`，论文主张目标建议 `≥29.4620`；
- SSIM 至少 `≥0.8311`，建议 `≥0.8314`；
- Urban100 与 Manga109 不再同时低于 baseline，任一退化不超过 `0.02 dB`；
- 参数增量 `≤10%`，推理延迟增量建议 `≤15%`；
- 三个创新点均有独立机制证据，而不是只报告 full 组合指标。

如果 v2.1 最终 500k 已经跨过数值 baseline，v3 仍有意义：它负责修复 TC-LSS
的可解释性和训练/推理一致性，并争取把微小领先提升到能够抵抗随机种子波动的
`+0.03 dB` 以上。
