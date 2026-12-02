# TextureGeneralization-MambaIR v2.1-CCFA 实施说明

日期：2026-12-02
分支：`exp/texture-generalization-v2_1-ccfa`

## 1. 目标

v2.1 针对 v2 训练中已经观察到的两个确定问题进行修复：

1. TC-LSS 在 LayerNorm 后直接对通道求均值，方向描述子接近零，且训练日志中的扫描一致性损失长期为零；
2. PSNR 与 SSIM 共用 `net_g_best.pth`，SSIM 改善可能覆盖更高 PSNR 权重。

同时引入双阶段高频校正、训练末期干净分布微调、EMA 和官方 global batch 32 配置。

## 2. 三个创新模块

### 2.1 TPFR

- 保留 Haar LL 与高频系数符号；
- 通过边缘保护掩码仅进行保守幅值扰动；
- 0--20k 逐步增强，20k--430k 保持；
- 430k--500k 将扰动概率和强度余弦退火至 0；
- 所有样本始终返回 `tpfr_strength`，避免 DataLoader 混合批次键缺失。

### 2.2 TC-LSS

- 在通道聚合前计算水平、垂直和对角差分绝对能量；
- 使用水平/垂直和双对角有符号各向异性描述子；
- 硬 Gumbel 路由负责实际扫描顺序，软概率负责 JS 平移一致性；
- 通过 batch marginal 到均匀分布的 KL 约束防止单路径坍缩；
- 正向与反向使用独立 Selective Scan 状态核；
- 使用通道自适应门融合两个方向，初始化为 0.5/0.5；
- eval 使用确定性 argmax 路由。

### 2.3 双阶段 EC-HFRC

- Stage 2 中层和 Stage 4 深层出口各部署一个独立模块；
- LH 使用 `1x7 + 3x3`，HL 使用 `7x1 + 3x3`，HH 使用 `5x5 + 3x3`；
- LL 始终原样进入 IWT，仅以无参数高通边缘图条件化高频门控；
- 最终校正卷积零初始化，加入网络时严格保持恒等；
- Stage 2 token/feature 转换不重复执行 LayerNorm。

## 3. 训练策略

- 两卡 DDP：每卡 batch 16，global batch 32；
- HR crop 192，对应 LR crop 48；`img_size: 64` 仅与官方构造配置对齐；
- Adam，初始学习率 `2e-4`，500k iterations；
- EMA decay：`0.999`；
- HF、梯度、JS 与路由均衡辅助项在 350k--450k 余弦衰减到 0.1 倍；
- 每 5k 保存覆盖式 latest，并在 DIV2K-valid 上验证；
- `net_g_best.pth` 仅由 PSNR 更新；SSIM 保存为 `net_g_best_ssim.pth`；
- 最佳指标历史同时持久化，续训不会丢失全局最优记录；
- 五数据集测试显式加载 `params_ema`。

## 4. 验证结果

组件测试结果：

- Haar 逆变换最大误差：`1.788e-7`；
- LayerNorm 后直接通道均值：`5.464e-8`，新方向描述子保持激活；
- JS、一致性、均衡、正反向状态核和两个 HFRC 均获得非零梯度；
- eval 两次前向最大差：`0`；
- 关闭所有创新后与原基线最大差：`0`；
- 参数：847,622，相对 789,680 基线增加 `7.34%`；
- PSNR/SSIM 分离保存、最佳历史和 latest 自动续训测试通过；
- 2-GPU DDP 20-iteration smoke 完成；
- 正式深度、HR 192、每卡 batch 16 的双卡前向/反向与保存测试完成，无 OOM。

## 5. 运行入口

服务器 worktree：

```text
/home/guoshuaile/pyproject/MambaIR-main-v2_1-ccfa
```

正式训练：

```bash
cd /home/guoshuaile/pyproject/MambaIR-main-v2_1-ccfa
bash scripts/texture_generalization/03_start_full_screen.sh 1,3
```

状态、停止、续训与测试：

```bash
bash scripts/texture_generalization/05_status.sh
bash scripts/texture_generalization/06_stop.sh
bash scripts/texture_generalization/04_resume_full_screen.sh 1,3
bash scripts/texture_generalization/07_test_all_screen.sh 1
```

## 6. 评测口径

最终结论必须使用同一个 EMA PSNR 最优权重分别评测 Set5、Set14、B100、Urban100 和 Manga109。五数据集 PSNR 算术平均超过 `29.4320 dB` 才判定达到目标；DIV2K-valid 指标不能替代该结论。
