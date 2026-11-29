# GFTW-MambaIR 是否足以构成硕士论文方向：结果判定与下一轮优化路线

> 项目：MambaIRv2-light ×4 单图像超分辨率
> 适用场景：西安交通大学硕士学位论文中的一个研究方向/核心章节
> 日期：2026-11-29
> 当前分支：`exp/generalization-wavelet-redesign`
> 当前最佳模型：`experiments/GFTWMambaIR_lightSR_x4/models/net_g_best.pth`（480k）

---

## 1. 结论先行

### 1.1 能不能作为硕士论文的一个方向

**可以作为一个研究方向继续做，也可以作为论文中的完整研究章节；但以当前结果，不能直接作为“已经成功的最终创新方法”。**

更准确的定位是：

1. 当前工作已经完成了问题定义、代码实现、500k 训练、标准测试和失败定位；
2. 当前组合模型比历史 MFA、MFA+DSTA 有恢复，证明重新设计不是完全无效；
3. 但它仍低于 MambaIRv2-light 官方五测试集平均值，且 Urban100、Manga109 仍下降约 0.10 dB；
4. 因此，现阶段最有价值的学术结论不是“模型优于基线”，而是“轻量 Mamba 超分辨率在纹理密集域存在结构泛化缺陷，简单频率随机化与硬拓扑路由不能解决该问题”；
5. 后续必须通过同代码基线、单模块消融和针对纹理域的第二版方法，得到至少一个稳定的正贡献，才能成为答辩时有说服力的核心创新。

学校和学院对学位论文、成果形式的正式要求应以导师与培养方案为准。本文只判断当前工作的技术完整性与论文论证强度，不替代学校的行政认定。

### 1.2 当前结果能宣称什么

可以宣称：

- 提出了面向轻量 MambaIR 的训练频率正则、拓扑扫描和残差小波支路；
- 参数只从 789,680 增加到约 824,777，增幅约 4.44%；
- DIV2K-valid 训练稳定，最佳 PSNR 为 30.7402 dB；
- 相比旧 MFA-only，五测试集平均 PSNR 提高 0.0135 dB；
- 相比旧 MFA+DSTA，五测试集平均 PSNR 提高 0.0103 dB；
- Set5、Set14 分别超过论文基线 0.0058、0.0180 dB；
- 通过失败分析发现，最终瓶颈集中在建筑重复纹理与漫画线条域。

目前不能宣称：

- 整体超过 MambaIRv2-light；
- 三个创新点都有效；
- 已解决跨数据集泛化问题；
- 已达到 SOTA；
- DIV2K-valid 的 30.7402 dB 可以与论文 Set14 的 28.84 dB 直接比较。

---

## 2. 当前实验事实

### 2.1 正式五测试集结果

评测协议：×4、Y 通道、`crop_border=4`，使用 480k 的 `net_g_best.pth`。

| 测试集 | MambaIRv2-light 官方 PSNR/SSIM | 当前 GFTW PSNR/SSIM | PSNR 差值 | SSIM 差值 |
|---|---:|---:|---:|---:|
| Set5 | 32.5100 / 0.8992 | 32.5158 / 0.8988 | +0.0058 | -0.0004 |
| Set14 | 28.8400 / 0.7878 | 28.8580 / 0.7873 | +0.0180 | -0.0005 |
| B100 | 27.7500 / 0.7426 | 27.7313 / 0.7416 | -0.0187 | -0.0010 |
| Urban100 | 26.8200 / 0.8079 | 26.7153 / 0.8047 | -0.1047 | -0.0032 |
| Manga109 | 31.2400 / 0.9182 | 31.1370 / 0.9159 | -0.1030 | -0.0023 |
| **等权平均** | **29.4320 / 0.83114** | **29.3915 / 0.82966** | **-0.0405** | **-0.00148** |

### 2.2 与历史方案比较

| 模型 | Set5 | Set14 | B100 | Urban100 | Manga109 | 平均 PSNR |
|---|---:|---:|---:|---:|---:|---:|
| MambaIRv2-light 官方 | 32.5100 | 28.8400 | 27.7500 | 26.8200 | 31.2400 | **29.4320** |
| MFA-only | 32.5055 | 28.8633 | 27.7149 | 26.7057 | 31.1006 | 29.3780 |
| MFA+DSTA v3 | 32.4607 | 28.8746 | 27.7248 | 26.6709 | 31.1750 | 29.3812 |
| 当前 GFTW | 32.5158 | 28.8580 | 27.7313 | 26.7153 | 31.1370 | **29.3915** |

当前 GFTW 相比旧方案的意义：

- 相对 MFA-only：平均 +0.0135 dB；
- 相对 MFA+DSTA：平均 +0.0103 dB；
- Urban100 相对 v3：+0.0444 dB；
- 但相对官方基线仍为 -0.0405 dB。

这说明新设计修复了部分旧模块造成的信息损失，但尚未修复最重要的纹理域泛化缺陷。

### 2.3 不是典型后期过拟合

- DIV2K-valid 最佳：30.7402 dB @ 480k；
- 最终 500k：30.7352 dB；
- 差值只有 0.0050 dB；
- 400k–500k 处于稳定平台，而不是验证性能持续崩塌；
- 正式测试下降主要出现在 Urban100、Manga109，而不是所有数据集共同下降。

因此，核心问题是**纹理域与结构域的跨数据集迁移不足**，而不是简单的“训练轮数太多”。继续训练相同模型通常不会解决该问题。

---

## 3. 当前工作为什么还不足以作为最终核心创新

### 3.1 缺少同代码、同训练预算的内部基线

当前主要对比来自论文官方数值。官方配置与当前实验可能存在以下差异：

- 有效 batch size；
- GPU 数量；
- 数据加载随机序列；
- PyTorch/CUDA/selective scan 版本；
- checkpoint 选择集；
- 推理过程中的随机路由实现。

必须使用当前仓库、当前数据和当前环境训练 `A0 baseline`。否则，无法判断 -0.0405 dB 是模块负贡献，还是训练设置差异。

### 3.2 三个创新点同时启用，无法归因

当前实验只能回答：

> FDSR + FTG-ASSM + LRWB 的组合结果为 29.3915 dB。

它不能回答：

- FDSR 单独是正贡献还是负贡献；
- FTG-ASSM 是否真正改善扫描；
- LRWB 是否被零初始化后长期保持近零；
- 某两个模块是否相互冲突；
- Urban100/Manga109 的下降来自哪个模块。

没有 A1/A2/A3 单模块实验，三个创新点无法写成可信的消融结论。

### 3.3 所有测试集 SSIM 均下降

虽然 Set5、Set14 的 PSNR 略高，但五个数据集 SSIM 全部低于官方基线。这通常意味着：

- 模型在平均像素误差上略有改善；
- 但边缘连续性、线条结构或纹理排列没有同步改善；
- 对 Urban100 与 Manga109 的下降与这一现象一致。

如果论文题目强调“纹理恢复”或“结构保持”，必须补充结构指标和可视化，而不能只报告少量 PSNR 增益。

### 3.4 只有一个随机种子

0.01–0.03 dB 的差异可能处于训练随机波动范围。最终候选至少需要三 seed：

```text
seed = 10, 20, 30
```

报告 `mean ± std`，并使用相同的 checkpoint 选择规则。

---

## 4. 建议重新定义论文方向

### 4.1 推荐方向名称

首选：

> **面向纹理泛化的轻量状态空间图像超分辨率方法研究**

备选：

> **基于频率结构正则与一致性扫描的轻量 Mamba 超分辨率研究**

不建议继续使用过于宽泛的表述：

> 基于频域增强的超分辨率方法

因为当前问题并不是“是否使用频率”，而是“如何在不破坏相位、方向与重复结构的前提下利用频率信息”。

### 4.2 核心科学问题

建议把论文组织成四个研究问题：

1. **RQ1：** 为什么轻量 MambaIR 在自然图像上正常，但在建筑重复纹理和漫画线条上下降？
2. **RQ2：** 训练时的频率扰动如何保持相位、方向和边缘拓扑，避免把纹理增强变成纹理破坏？
3. **RQ3：** 如何设计对平移和翻转稳定的内容自适应扫描，避免硬分块路由引入位置偏置？
4. **RQ4：** 如何只校正难恢复的高频误差，同时保留基线的低频结构和 identity path？

### 4.3 论文叙事建议

```text
现象发现
  ↓
高频能量与结构域分层诊断
  ↓
相位保持的频率正则
  ↓
平移一致的局部结构扫描
  ↓
误差条件化的高频残差校正
  ↓
同代码基线、消融、三 seed 与效率分析
```

这样三个创新点属于同一条“纹理泛化”主线，而不是三个松散模块的堆叠。

---

## 5. 下一版三个创新点

## 5.1 创新点一：相位保持的纹理自适应频率正则

建议名称：**Texture-Preserving Frequency Regularization，TPFR**。

### 当前 FDSR 的潜在问题

当前 FDSR 对随机 donor 的 LH/HL/HH 均值和标准差做混合。它保留 LL，但仍可能破坏：

- 高频相位；
- 水平、垂直、对角子带之间的相关性；
- 建筑周期纹理的重复间距；
- 漫画线条的方向连续性；
- 目标图像与 donor 之间的内容一致性。

这与 Urban100、Manga109 同时下降的现象吻合。

### 第二版设计

1. 不再直接重写全部高频统计；
2. 从 HR 梯度、局部熵和小波能量构造纹理置信图 `M`；
3. 只在非关键结构区域进行弱频率扰动；
4. 边缘骨架区域保持原始相位与方向；
5. donor 从内容相似的训练 patch 中选择，而不是完全随机；
6. 使用课程式概率：前期 0，逐步升到 0.1–0.2，后期再衰减；
7. 增强前后限制每个子带的能量比和梯度方向变化。

一个可实现的形式：

```text
H'_b = H_b + α(t) · M_b · (S_b(H_donor) - H_b)
```

其中：

- `b ∈ {LH, HL, HH}`；
- `M_b` 是结构保护掩码；
- `S_b` 只变换幅值统计，不改变目标相位；
- `α(t)` 是随训练迭代变化的强度。

### 建议损失

```text
L = L1
  + 0.02 · L_gradient
  + 0.01 · L_wavelet_high
  + 0.005 · L_orientation
```

系数必须小，避免为了高频指标牺牲整体 PSNR。

### 论文依据

- CVPR 2026 Beyond the Ground Truth 使用自适应频率掩码选择性融合频率，而不是对所有频率统一处理；
- CVPR 2026 IAFMNet 强调纹理与边缘信息密度不均匀，应按信息量分配调制；
- CVPR 2025 Adaptive Dropout 说明中间特征正则必须处理训练—测试不一致，并采用逐层/逐阶段自适应策略。

### 成功判据

- 不增加推理参数；
- A1 相比内部 baseline 的五集平均 PSNR 至少 +0.02 dB；
- Urban100、Manga109 不允许同时下降；
- 增强前后边缘方向一致性下降不超过预设阈值。

---

## 5.2 创新点二：平移一致的局部结构扫描

建议名称：**Translation-Consistent Local Structure Scan，TC-LSS**。

### 当前 FTG-ASSM 的潜在问题

1. 使用固定 16×16 非重叠块，块起点随图像坐标固定；
2. 图像平移几个像素后，token 可能进入另一个 block，路由突然变化；
3. 离散 `argmax` 路径只通过 soft prompt 间接训练，梯度较弱；
4. 语义类别与拓扑 rank 的硬排序可能产生不连续跳变；
5. 所有 ASSM 层都替换为动态路由，错误可能被重复放大；
6. eval 需要显式确定性，不能依赖随机 Gumbel 噪声。

ICCV 2025 TEAFormer 指出，破坏平移等变性会影响恢复模型的收敛和泛化。当前硬分块拓扑路由正好存在这一风险。

### 第二版设计

1. 使用重叠局部窗口或 cyclic shift block，减弱块边界；
2. 使用局部相邻特征距离构造路径代价，而不是只用五维方向能量；
3. 路径同时进行正向和反向传播；
4. 训练时使用 soft route，测试时确定性选择；
5. 对输入平移、翻转前后的路由施加一致性约束；
6. 只在 25%–50% 的中后层部署，不替换全部 ASSM；
7. 增加路由熵和负载均衡监控，防止所有 block 塌缩到同一路径。

建议一致性损失：

```text
L_route_cons = KL(P(T(x)), T(P(x)))
L_feat_cons  = ||F(T(x)) - T(F(x))||_1
```

其中 `T` 为整数像素平移、水平翻转或 90° 旋转。

### 与最新工作的关系

- CVPR 2025 TSP-Mamba 通过局部最短路径实现 patch-adaptive propagation；
- CVPR 2025 CATANet 聚合长距离内容相似 token，但共享中心只在训练阶段更新；
- ICCV 2025 TEAFormer 强调平移等变性对恢复泛化的重要性；
- ICCV 2025 ESC 表明动态卷积和大感受野可在不使用复杂全局注意力的情况下改善 Urban100；
- CVPR 2026 UCAN 通过局部纹理与长距离依赖协同，提高 Manga109 等纹理集表现。

### 成功判据

- 路由重复推理完全确定；
- 平移等变误差低于当前 FTG 至少 30%；
- 路由没有单路径占比超过 80%；
- 相比内部 baseline，Urban100 或 Manga109 至少一个提升 ≥0.03 dB；
- 推理延迟增加不超过 10%–15%。

---

## 5.3 创新点三：误差条件化的高频残差校正

建议名称：**Error-Conditioned High-Frequency Residual Correction，EC-HFRC**。

### 当前 LRWB 的潜在问题

当前 LRWB 已经修复了旧版 `3C→C→3C` 有损瓶颈，但仍存在：

- 只在深层出口部署一次；
- 使用全局池化调制，空间位置区分不足；
- LL 与 HF 同时学习残差，可能扰动本来正确的低频结构；
- 零初始化虽然安全，但可能导致支路长期接近零；
- 没有直接监督高频残差是否被修复。

### 第二版设计

1. LL 完全 identity，不学习 LL 残差；
2. 只预测 LH/HL/HH 三个子带的误差；
3. 从 bicubic 预上采样、主干输出和 HR 目标构造训练期高频误差监督；
4. 使用空间信息密度图控制高频校正强度；
5. 每个子带使用独立方向卷积和独立 gate；
6. gate 初始为 0，保持初始 identity；
7. 推理期不需要 HR，只使用主干特征估计误差置信度。

建议形式：

```text
ΔH_b = G_b(F, E) · R_b(F)
H'_b = H_b + ΔH_b
```

其中 `G_b` 是信息密度与误差置信 gate，`R_b` 是方向相关的高频残差预测。

### 训练监控

每 5k iter 记录：

- `||ΔLH|| / ||LH||`；
- `||ΔHL|| / ||HL||`；
- `||ΔHH|| / ||HH||`；
- gate 均值、方差和稀疏率；
- 高频区域 PSNR；
- 低频重建误差。

### 论文依据

- CVPR 2026 HDW-SR 将扩散过程集中在残差图，并通过可逆小波与高频选择处理细节；
- CVPR 2026 IAFMNet 根据区域信息密度动态分配计算与调制；
- CVPR 2026 Beyond the Ground Truth 使用可学习频率掩码避免无选择的频率增强。

### 成功判据

- LL 误差不得高于 baseline；
- 高频区域 PSNR 明显提升；
- Urban100/Manga109 不再同时下降；
- 参数增量保持在 baseline 的 10% 以内。

---

## 6. 立即执行的诊断实验

在重新训练之前，先利用现有 checkpoint 做低成本诊断。

### 6.1 每图像差值与纹理能量相关性

需要官方 MambaIRv2-light checkpoint，在完全相同 evaluator 上输出每张图的 PSNR。

对每张图计算：

- Sobel 梯度能量；
- Laplacian 方差；
- Haar LH/HL/HH 能量；
- 边缘像素比例；
- 当前模型相对 baseline 的 PSNR 差值。

绘制：

```text
高频能量 vs ΔPSNR
边缘比例 vs ΔPSNR
重复纹理强度 vs ΔPSNR
```

如果高频能量越高，ΔPSNR 越负，就能为“纹理泛化缺陷”提供直接统计证据。

### 6.2 FTG 路由诊断

记录：

- 五条路径的选择比例；
- 不同层、不同数据集的路由熵；
- 同一图像平移 1/2/4/8 像素后的路由变化率；
- 同一输入重复推理的输出差异；
- block 边界两侧特征不连续度。

### 6.3 LRWB 有效性诊断

记录主干输出 `F` 和支路残差 `R`：

```text
residual_ratio = ||R||_2 / ||F||_2
```

判断：

- `< 1e-4`：支路几乎没有学习；
- `1e-3 ~ 5e-2`：通常是合理的轻量残差；
- `> 0.1`：可能过度修改基线特征。

### 6.4 FDSR 数据诊断

保存增强前后 patch，比较：

- 高频能量比；
- 梯度方向直方图；
- SSIM；
- 边缘连通性；
- LR 重新生成后的频谱差异。

---

## 7. 必须完成的消融矩阵

| 编号 | FDSR/TPFR | FTG/TC-LSS | LRWB/EC-HFRC | 目的 | 状态 |
|---|---:|---:|---:|---|---|
| A0 | 否 | 否 | 否 | 当前环境内部 baseline | 必做 |
| A1 | 是 | 否 | 否 | 训练频率正则单独贡献 | 必做 |
| A2 | 否 | 是 | 否 | 动态扫描单独贡献 | 必做 |
| A3 | 否 | 否 | 是 | 小波残差单独贡献 | 必做 |
| A4 | 是 | 是 | 是 | 当前组合 | 已完成 |
| B1 | TPFR-v2 | 否 | 否 | 相位保持增强 | 下一轮 |
| B2 | 否 | TC-LSS-v2 | 否 | 平移一致扫描 | 下一轮 |
| B3 | 否 | 否 | EC-HFRC-v2 | 高频误差校正 | 下一轮 |
| C1 | 最佳 | 最佳 | 否 | 两模块组合 | 候选 |
| C2 | 最佳 | 否 | 最佳 | 两模块组合 | 候选 |
| C3 | 否 | 最佳 | 最佳 | 两模块组合 | 候选 |
| C4 | 最佳 | 最佳 | 最佳 | 最终模型 | 最后执行 |

### 筛选策略

为避免每个失败方案都跑 500k：

1. 先跑 100k；
2. 只看 DIV2K-valid 和其内部纹理分层，不看正式测试集；
3. 100k 明显落后内部 baseline 的方案停止；
4. 有潜力的方案跑到 250k；
5. 只有通过 250k 门槛的方案完成 500k；
6. 方法冻结后，最后一次运行五正式测试集。

正式测试集不能反复用于模块选择，否则会再次造成测试集过拟合。

---

## 8. 数据、指标与统计规范

### 8.1 数据划分

- 训练：DIV2K train 800；
- 开发选择：DIV2K valid 100；
- 在 DIV2K-valid 内按高频能量分成低/中/高纹理三组；
- 最终测试：Set5、Set14、B100、Urban100、Manga109；
- Flickr2K 可作为额外数据实验，但必须与纯 DIV2K 结果分开报告，不能把数据增益冒充结构增益。

### 8.2 核心指标

必须报告：

- PSNR-Y；
- SSIM-Y；
- 参数量；
- MACs/FLOPs；
- 48×48 LR patch 延迟；
- 720p 输入峰值显存；
- 三 seed `mean ± std`。

建议增加：

- 高频区域 PSNR；
- 梯度误差；
- LPIPS（作为感知辅助指标，不替代 PSNR）；
- 平移等变误差；
- 路由熵与负载分布；
- 小波残差范数。

### 8.3 公平性

所有模型必须统一：

- 数据；
- crop size；
- batch size 或有效 batch；
- iteration/见过的 crop 数量；
- optimizer 和 scheduler；
- checkpoint 选择集；
- 测试脚本；
- 随机种子；
- PyTorch/CUDA/selective scan 环境。

---

## 9. 成功标准与停止条件

### 9.1 最低可接受标准

相对同代码 A0 baseline：

- 五集平均 PSNR 为正增益；
- Urban100、Manga109 不允许同时负增益；
- 任一数据集下降不超过 0.02 dB；
- 参数增幅不超过 10%；
- 推理延迟增幅不超过 15%。

### 9.2 具有较强论文说服力的标准

- 五集平均 PSNR +0.03～0.05 dB；
- Urban100 或 Manga109 至少 +0.05 dB；
- 三 seed 均为正增益；
- SSIM 平均不下降；
- 有明确的频率/路由/误差可视化解释；
- 有失败案例和适用边界。

### 9.3 停止条件

- 100k 时纹理分层验证显著低于 A0；
- 路由长期塌缩为单一路径；
- 同一输入重复推理结果不稳定；
- 小波支路长期近零，或残差比例过大；
- 只提升 Set14，Urban100/Manga109 持续下降；
- 参数或延迟成本明显超过收益；
- 需要反复查看正式测试集才能决定超参数。

---

## 10. 推荐实施顺序

### 阶段 1：建立可信基线（最高优先级）

1. 用当前代码和配置训练 A0；
2. 用官方 checkpoint 在当前 evaluator 复测；
3. 对齐 batch、crop、scheduler；
4. 输出每图像 PSNR；
5. 建立纹理能量分层报告。

没有 A0，就不应继续大规模组合实验。

### 阶段 2：现有模块单独消融

建议优先级：

```text
A1 FDSR-only → A3 LRWB-only → A2 FTG-only
```

原因：

- FDSR 无推理成本，最容易验证；
- LRWB identity 清晰，风险可控；
- FTG 的离散路由、平移一致性与训练稳定性风险最高。

### 阶段 3：只改造成因明确的模块

- 如果 FDSR 伤害纹理：实现 TPFR；
- 如果 FTG 路由不稳定：实现 TC-LSS；
- 如果 LRWB 无效：实现 EC-HFRC；
- 如果某模块本身无正贡献，允许删除，不要为了“三个创新点”强行保留。

### 阶段 4：最终组合与三 seed

只组合独立消融已经证明有效的模块。组合后重新验证是否存在相互抵消。

---

## 11. 建议的代码分支与文件

建议新建：

```text
exp/texture-generalization-v2
```

建议文件：

```text
basicsr/data/texture_preserving_frequency_dataset.py
basicsr/archs/modules/translation_consistent_scan.py
basicsr/archs/modules/error_conditioned_wavelet.py
basicsr/archs/texture_generalization_mambair_arch.py
basicsr/metrics/texture_metrics.py
tools/analyze_texture_generalization.py
tools/analyze_route_consistency.py
options/train/texture_generalization/
options/test/texture_generalization/
```

当前 `scripts/gftw_mambair/08_start_ablation_screen.sh` 已能启动 baseline、FDSR、FTG、LRWB 和 full 消融，可直接作为第一轮工具。

---

## 12. 预计时间与 GPU 预算

按当前完整训练约 1.7 GPU-day 估算：

| 周期 | 工作 | GPU 预算 |
|---|---|---:|
| 第1周 | A0、官方 checkpoint 复测、诊断工具 | 约2 GPU-day |
| 第2周 | A1/A2/A3 的 100k 筛选 | 约1–2 GPU-day |
| 第3周 | 最佳旧模块跑到250k，完成诊断 | 约1–2 GPU-day |
| 第4周 | TPFR-v2 | 约2 GPU-day |
| 第5周 | TC-LSS-v2 或 EC-HFRC-v2 | 约2–3 GPU-day |
| 第6周 | 最佳组合500k | 约2 GPU-day |
| 第7周 | 三 seed 与五集测试 | 约5 GPU-day，可并行 |
| 第8周 | 图表、可视化、论文撰写 | 少量推理 |

如果时间有限，优先保证：

```text
A0 + 单模块消融 + 一个明确有效的第二版创新 + 三 seed
```

这比三个未经验证的模块堆叠更适合硕士论文答辩。

---

## 13. 推荐论文结构

### 第1章 绪论

- 轻量超分辨率；
- 状态空间模型；
- 跨内容域泛化问题；
- 研究意义与贡献。

### 第2章 相关工作

- CNN/Transformer/Mamba SR；
- 自适应扫描与 token 聚合；
- 频率域与小波 SR；
- 泛化正则与平移等变性。

### 第3章 轻量 Mamba 超分辨率的纹理泛化诊断

- 官方基线复测；
- MFA/DSTA/GFTW 的失败结果；
- 高频能量—性能相关性；
- 路由和小波残差分析。

### 第4章 面向纹理泛化的改进方法

- TPFR；
- TC-LSS；
- EC-HFRC；
- 复杂度分析。

### 第5章 实验与分析

- 同代码 baseline；
- 单模块消融；
- 组合消融；
- 三 seed；
- 五标准测试集；
- 效率与可视化；
- 失败案例。

### 第6章 总结与展望

- 已解决问题；
- 未解决边界；
- 对真实退化和更大数据的扩展。

---

## 14. 与2025–2026 CCF-A工作的关系

以下论文应作为设计依据，而不是简单堆入 related work：

1. **MambaIRv2: Attentive State Space Restoration，CVPR 2025**
   基线与 attentive state-space 主干。
   https://openaccess.thecvf.com/content/CVPR2025/html/Guo_MambaIRv2_Attentive_State_Space_Restoration_CVPR_2025_paper.html

2. **TSP-Mamba: The Travelling Salesman Problem Meets Mamba for Image Super-resolution and Beyond，CVPR 2025**
   局部结构自适应最短传播路径，为第二版扫描提供直接依据。
   https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_TSP-Mamba_The_Travelling_Salesman_Problem_Meets_Mamba_for_Image_Super-resolution_CVPR_2025_paper.html

3. **CATANet: Efficient Content-Aware Token Aggregation for Lightweight Image Super-Resolution，CVPR 2025**
   长距离内容相似 token 聚合与训练期中心更新。
   https://openaccess.thecvf.com/content/CVPR2025/html/Liu_CATANet_Efficient_Content-Aware_Token_Aggregation_for_Lightweight_Image_Super-Resolution_CVPR_2025_paper.html

4. **Adaptive Dropout: Unleashing Dropout across Layers for Generalizable Image Super-Resolution，CVPR 2025**
   强调中间层正则、训练测试一致性与逐层自适应。
   https://openaccess.thecvf.com/content/CVPR2025/html/Xu_Adaptive_Dropout_Unleashing_Dropout_across_Layers_for_Generalizable_Image_Super-Resolution_CVPR_2025_paper.html

5. **Enhancing Image Restoration Transformer via Adaptive Translation Equivariance，ICCV 2025**
   说明平移等变性对恢复收敛与泛化的重要性。
   https://openaccess.thecvf.com/content/ICCV2025/html/Hu_Enhancing_Image_Restoration_Transformer_via_Adaptive_Translation_Equivariance_ICCV_2025_paper.html

6. **Emulating Self-attention with Convolution for Efficient Image Super-Resolution，ICCV 2025**
   动态卷积与大感受野在 Urban100 上的效率和纹理优势。
   https://openaccess.thecvf.com/content/ICCV2025/html/Lee_Emulating_Self-attention_with_Convolution_for_Efficient_Image_Super-Resolution_ICCV_2025_paper.html

7. **Not All Degradations Are Equal: A Targeted Feature Denoising Framework for Generalizable Image Super-Resolution，ICCV 2025**
   提醒泛化正则应针对真正过拟合的成因，而不是对所有特征统一处理。
   https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Not_All_Degradations_Are_Equal_A_Targeted_Feature_Denoising_Framework_ICCV_2025_paper.html

8. **IAFMNet: Information-Aware Feature Modulation for Efficient Super-Resolution，CVPR 2026**
   根据信息密度向纹理和边缘区域分配计算与调制。
   https://openaccess.thecvf.com/content/CVPR2026/html/Xu_IAFMNet_Information-Aware_Feature_Modulation_for_Efficient_Super-Resolution_CVPR_2026_paper.html

9. **UCAN: Unified Convolutional Attention Network for Expansive Receptive Fields in Lightweight Super-Resolution，CVPR 2026**
   协同局部纹理与长距离依赖，尤其关注 Manga109 等纹理集。
   https://openaccess.thecvf.com/content/CVPR2026/html/Tan_UCAN_Unified_Convolutional_Attention_Network_for_Expansive_Receptive_Fields_in_CVPR_2026_paper.html

10. **HDW-SR: High-Frequency Guided Diffusion Model based on Wavelet Decomposition for Image Super-Resolution，CVPR 2026**
    残差域扩散、可逆小波与动态高频选择。其扩散框架不能直接搬到轻量 Mamba，但高频误差建模思路可借鉴。
    https://openaccess.thecvf.com/content/CVPR2026/html/Yang_HDW-SR_High-Frequency_Guided_Diffusion_Model_based_on_Wavelet_Decomposition_for_CVPR_2026_paper.html

11. **Beyond the Ground Truth: Enhanced Supervision for Image Restoration，CVPR 2026**
    使用自适应频率 mask 做选择性频率融合，支持从盲目频率随机化转向结构保护的可学习调制。
    https://openaccess.thecvf.com/content/CVPR2026/html/Ryou_Beyond_the_Ground_Truth_Enhanced_Supervision_for_Image_Restoration_CVPR_2026_paper.html

注意：Adaptive Dropout、Targeted Feature Denoising、Beyond the Ground Truth 中部分实验面向 blind/real-world restoration。它们可以支持设计动机，但不能把其指标直接与当前 bicubic classical SR 比较。

---

## 15. 最终建议

### 如果目标是顺利完成硕士论文

不要再直接训练当前三个模块的同一组合，也不要立即扩展更多模块。建议：

1. 先完成同代码 A0 baseline；
2. 运行 A1/A2/A3，找出唯一真正有效的模块；
3. 用每图像纹理分析确定 Urban100/Manga109 下降原因；
4. 优先实现 TPFR-v2；
5. 第二优先实现 TC-LSS-v2；
6. LRWB 是否保留由 A3 和残差范数决定；
7. 最终只组合已证实有效的模块；
8. 完成三 seed、效率、可视化和失败案例。

### 对当前工作的最终定位

```text
当前 GFTW 不是最终成功模型，
但已经是一个有完整实验闭环的第一版研究原型。
```

只要下一轮能得到至少一个稳定正贡献，并用消融证明原因，这个方向完全可以发展成硕士论文中的重要研究方向。若下一轮仍无法超过内部 baseline，则应把重点转为“纹理泛化诊断 + 平移一致扫描”而不是继续增加频率模块。
