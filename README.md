# RGAFNet: 基于可靠性门控与对齐感知的 RGB-T 多传感器全天候道路语义分割

> **上海大学 未来技术学院｜人工智能专硕《多传感器智能信息融合》期末大作业**  
> **成员**：宋煌頔（26725483）、汪家乐（26725481）、田付财（26725482）、方成城（26725484）

本项目面向**全天候车载道路场景语义分割**任务，融合 **可见光相机（RGB, 380–780 nm）** 与 **长波热红外相机（LWIR Thermal, 8–14 μm）** 两类物理异构传感器。项目完整涵盖：单传感器基线、数据层/决策层简单融合、经典公开论文基线复现（**MFNet**, **RTFNet**）、核心改进方法 **RGAFNet**、核心组件消融、**4 大类 16 档量化鲁棒性压力测试**、RTX 3090 效率分析与精选昼夜小样本 Demo。

![RGAFNet Architecture](assets/fig0_architecture.png)

---

## 1. 核心亮点与实测成绩（MSRS RGB-T 数据集，480×640）

所有实验在 **MSRS**（InfRec R500 双传感器采集系统，1,444 对 640×480 对齐 RGB-T 图像，9 类道路标签，`train=866 / val=217 / test=361`，其中昼间 179、夜间 182）上公平完成，效率在单张 **NVIDIA RTX 3090 (AMP)** 实测：

| 方法 | 融合层次 | Clean mIoU | Day mIoU | Night mIoU | 模态缺失 Avg | 噪声 Avg | 不同步 Avg | 遮挡 Avg | **4 类鲁棒均值** | Params / FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RGB-Only` | 单传感器 | 67.63 | 71.17 | 63.93 | 38.95 | 38.78 | 67.63 | 51.72 | 49.27 | 22.6M / 163.4 |
| `Thermal-Only` | 单传感器 | 66.58 | 65.96 | 65.18 | 38.42 | 44.14 | 56.98 | 59.71 | 49.81 | 22.6M / 160.1 |
| `Early-Fusion` | 数据层 (4ch) | 71.50 | 74.44 | 68.49 | 39.62 | 36.47 | 69.05 | 58.86 | 51.00 | 22.6M / 160.7 |
| `Late-Fusion` | 决策层 (Avg) | 58.50 | 60.04 | 55.75 | 32.37 | 35.09 | 55.49 | 48.12 | 42.77 | 45.2M / 80.7 |
| `MFNet` *(IROS'17)* | 公开基线(轻量) | 62.54 | 64.18 | 59.93 | 24.44 | 18.40 | 58.70 | 45.27 | 36.70 | **0.53M / 219.1** |
| `RTFNet` *(RA-L'19)* | 公开基线(特征加) | 72.21 | 73.95 | 69.36 | 33.69 | 32.01 | 65.89 | 61.81 | 48.35 | 43.9M / 81.3 |
| **`RGAFNet (Full)`** | **特征层(RGM+AAM)** | **73.72** | **76.00** | **70.75** | **66.85** | **68.82** | **69.92** | **70.08** | **68.92** | 53.6M / 40.5 |
| **`RGAFNet w/o AAM`** *(消融精简最优)* | **特征层(RGM)** | **75.86** | **77.57** | **73.97** | **69.09** | **71.33** | **72.19** | **72.32** | **71.23** | **49.5M / 51.3** |

### 可解释门控权重热力图 & 4 大类鲁棒性压力曲线

<p align="center">
  <img src="assets/fig2_rgafnet_gate_heatmaps.png" width="95%" alt="RGAFNet Reliability Gate Heatmaps"/>
</p>

<p align="center">
  <img src="assets/fig3_robustness_curves.png" width="95%" alt="Multi-Sensor Robustness Curves"/>
</p>

> - **门控自适应接管**：白天主导依赖 RGB（$W_{\text{rgb}}=0.63$），夜间自动抬升 Thermal（$W_{\text{th}}=0.47$）；RGB 中央遭遇 25% 矩形遮挡时，$W_{\text{th}}$ 在精准对应矩形区域高亮接管，实现近乎无损恢复。
> - **鲁棒性跃升**：相比公开基线 `RTFNet`，`RGAFNet` 4 类退化均值提升 **+20.57%**（精简变体 `w/o AAM` 达 **71.23%**，实时速度 **51.3 FPS**）。

---

## 2. 环境安装

推荐 Python 3.9–3.11 + PyTorch 2.0+（CUDA 11.8/12.1；亦兼容 CPU / Apple MPS 推理）：

```bash
git clone https://github.com/Bolierx/RGAFNet-RGBT-Fusion.git
cd RGAFNet-RGBT-Fusion
pip install -r requirements.txt
```

---

## 3. 小样本 Demo 一键运行（内置真实昼夜样本）

仓库 `demo_data/` 已内置 **8 张精选真实 MSRS 昼夜 RGB-T 样本与真值标签**（4 张昼间 + 4 张夜间）。

### 3.1 使用已训练最佳权重运行真实推理与门控可视化
从本仓库 [GitHub Releases (`v1.0`)](https://github.com/Bolierx/RGAFNet-RGBT-Fusion/releases/tag/v1.0) 下载纯推理权重 `rgafnet_msrs_best_infer.pth` 放入 `checkpoints/rgafnet/`：

```bash
mkdir -p checkpoints/rgafnet
curl -L https://github.com/Bolierx/RGAFNet-RGBT-Fusion/releases/download/v1.0/rgafnet_msrs_best_infer.pth \
  -o checkpoints/rgafnet/best.pth

# 干净场景推理 + RGM 门控热力图可视化
python demo.py --demo-dir demo_data --checkpoint checkpoints/rgafnet/best.pth --model rgafnet --degradation clean --output-dir demo_outputs

# 模拟 RGB 25% 局部遮挡场景，观察热红外门控自动接管
python demo.py --demo-dir demo_data --checkpoint checkpoints/rgafnet/best.pth --model rgafnet --degradation rgb_occ_25 --output-dir demo_outputs
```

### 3.2 免权重管线快速自检（无 GPU 也可直接跑）
```bash
python demo.py --demo-dir demo_data --model rgafnet --dummy-weights --output-dir demo_outputs
```

Demo 输出示例（含 RGB 25% 遮挡下的门控权重与预测结果）：

![Demo Output](assets/00162D_rgb_occ_25.png)

---

## 4. 数据集准备与完整实验复现命令

### 4.1 准备数据集（自动兼容 MSRS 与 MFNet 目录结构）
下载 **MSRS**（`Visible/`、`Infrared/`、`Label/`，或软链为 `rgb/`、`thermal/`、`labels/`）或官方 **MFNet**（4 通道 RGBA `images/` + `labels/`）至 `data/mfnet/`，运行校验：

```bash
python scripts/download_mfnet.py --data-dir data/mfnet --verify --export-demo
```

### 4.2 端到端 1 分钟冒烟测试（自动生成临时合成数据校验全链路）
```bash
bash scripts/run_smoke_test.sh
```

### 4.3 复现全部 10 组实验 + 全量退化评测 + 效率分析 + 论文出图
```bash
# 多卡均衡并发全自动流水线（默认使用 GPU 1, 2, 3，可通过 GPU_A/GPU_B/GPU_C 自定义）
bash scripts/run_all_4gpu.sh
```

或按需分步运行单模型训练、评测与绘图：
```bash
# 1. 训练单个模型（可选: rgb_only, thermal_only, early_fusion, late_fusion, mfnet, rtfnet, rgafnet, rgafnet_no_rgm, rgafnet_no_aam, rgafnet_no_moddrop）
CUDA_VISIBLE_DEVICES=1 python train.py --model rgafnet --data-dir data/mfnet --epochs 80 --batch-size 12 --amp

# 2. 全量评测（Clean Overall/Day/Night + 4 大类 16 档退化 + RTX 3090 效率分析）
CUDA_VISIBLE_DEVICES=1 python evaluate.py --data-dir data/mfnet --checkpoint-root checkpoints --output-dir results

# 3. 一键生成全部高清图表（PNG + PDF）与 LaTeX 表格
CUDA_VISIBLE_DEVICES=1 python plot_results.py --results-dir results --log-dir logs --data-dir data/mfnet --checkpoint-root checkpoints
```

---

## 5. 仓库目录结构

```text
RGAFNet-RGBT-Fusion/
├── README.md                      # 项目说明、实测总表、Demo 与复现命令
├── requirements.txt               # 轻量无编译依赖清单
├── configs/experiments.yaml       # 10 组实验统一超参与退化配置
├── src/
│   ├── datasets/
│   │   ├── mfnet_dataset.py       # 兼容 MSRS(split_dirs) & MFNet(4ch RGBA) 数据加载器
│   │   └── degradations.py        # 4 大类 16 档确定性多传感器退化仿真引擎
│   ├── models/
│   │   ├── common.py              # ResNet-34 编码器适配、FPN 解码器、CE+Dice+Aux 损失
│   │   ├── baselines.py           # RGB/Thermal-Only, Early/Late, MFNet, RTFNet
│   │   └── rgafnet.py             # 核心方法 RGAFNet (AAM + RGM + Modality Dropout)
│   └── utils/
│       ├── metrics.py             # 全局累积混淆矩阵 mIoU / mAcc / Per-class IoU
│       ├── efficiency.py          # 零依赖 Params / GFLOPs / Latency / FPS / VRAM 分析
│       └── visualization.py       # 论文级昼夜对比、门控热力图、退化曲线、效率图
├── train.py                       # 统一训练脚本
├── evaluate.py                    # 全量鲁棒性与效率评测脚本
├── plot_results.py                # 论文图表与 LaTeX 表格导出脚本
├── demo.py                        # 小样本推理与门控可视化演示脚本
├── demo_data/                     # 内置 8 张真实 MSRS 昼夜小样本及标签
├── results/                       # 完整实测 CSV/JSON 结果汇总与 LaTeX 表格
├── assets/                        # README 展示高清图与 Demo 输出示例
└── scripts/                       # 数据校验、冒烟测试、多卡并发与结果打包脚本
```
