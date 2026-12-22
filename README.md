# SARB-GMM：基于高斯混合原型与部分监督对比学习的部分标签多标签图像识别

《人工智能》课程论文配套代码与演示系统。

- 学生：邹炜泉（202425220730，软件工程）
- 指导教师：王美华 副教授
- 数据集：PASCAL VOC 2007（20 类，trainval 5011 / test 4952）

## 方法简介

在简化版 SARB（Semantic-Aware Representation Blending）框架上：

1. **ResNet-50 骨干**（冻结 conv1~layer2，微调 layer3~layer4）提取图像特征；
2. **语义解耦**：`s_c = h ⊙ e_c`，共享分类器输出 20 类 logits；
3. **Partial BCE**：仅在已知标签位置计算二元交叉熵；
4. **ILRB**：批次内按标签相容性混合语义表示（可学习系数 α）；
5. **PLRB + 自适应 GMM**：在每个类别的已知正样本语义表示上拟合高斯混合模型，以各分量均值作为多原型；针对高维少样本协方差奇异问题，采用“分量降级 → 自适应正则 → 失败重试 → 均值回退”的自适应拟合策略；
6. **Partial SupCon**：在投影归一化的类别语义上施加部分标签监督对比损失（本实验中该分支未带来增益，详见论文第 4.3、5.1 节）。

## 目录结构

```
SARB-GMM-MLR/
├── app/                        # Flask 演示系统（后端 + 原生前端）
│   ├── app.py                  # 接口：/api/predict /api/prototypes /api/results /api/status
│   ├── inference.py            # 模型加载与推理
│   ├── templates/index.html    # 单页前端
│   └── static/                 # CSS / JS / 可视化数据 / 示例图
├── src/                        # 算法核心
│   ├── dataset.py              # VOC2007 多标签数据与部分标签掩码
│   ├── models.py               # SARBModel：骨干 + 语义解耦 + 分类头 + 投影头
│   ├── prototypes.py           # PrototypeBank：KMeans / 自适应 GMM
│   ├── losses.py               # Partial BCE / ILRB / PLRB / Partial SupCon
│   ├── metrics.py              # mAP / OF1 / CF1 等指标
│   └── utils.py
├── train.py                    # 训练与评估入口
├── evaluate.py                 # 单独评估 checkpoint
├── scripts/
│   ├── run_experiments.py      # 13 组主实验一键调度
│   ├── export_results.py       # 汇总实验结果 -> results.json / table.md
│   ├── analyze_gmm.py          # 自适应 GMM 拟合统计
│   ├── export_visuals.py       # 原型 PCA 可视化数据 + 示例图导出
│   ├── make_figures.py         # 论文图表绘制
│   ├── build_paper.py          # 按模版生成课程论文 docx
│   └── record_demo.py          # 自动演示 + 录屏（Playwright）
├── results/                    # 汇总结果、各次运行的 summary/history
├── paper/figures/              # 论文插图
├── checkpoints/                # 演示用模型权重（best.pth / best_bank.npz）
├── run_demo.bat                # Windows 一键启动演示系统
└── requirements.txt
```

## 快速开始

```bash
# 1) 安装依赖（Python 3.10+，建议 CUDA GPU）
pip install -r requirements.txt

# 2) 准备 VOC2007（放到任意目录，例如 ~/ai_homework/data/VOCdevkit/VOC2007）
#    需要包含 JPEGImages/、Annotations/、ImageSets/Main/*.txt

# 3) 训练单个配置（示例：50% 已知标签 + 自适应 GMM 原型，本文方法）
python train.py --data-root /path/to/VOC2007 --out-dir outputs/gmm_p50 \
    --prob 0.5 --proto-method gmm --epochs 20 --batch-size 64 --seed 42

# 4) 复现全部 13 组主实验（4 方法 × 3 比例 + 全监督参考）
python scripts/run_experiments.py --out-root outputs --gpu 0 --workers 1

# 5) 导出汇总结果 / 原型可视化 / 论文图表
python scripts/export_results.py --out-root outputs
python scripts/analyze_gmm.py --banks outputs/gmm_p10/best_bank.npz outputs/gmm_p50/best_bank.npz --names p10 p50
python scripts/export_visuals.py --ckpt outputs/gmm_p50/best.pth --bank outputs/gmm_p50/best_bank.npz \
    --gmm-details outputs/gmm_p50/best_gmm_details.npz
python scripts/make_figures.py

# 6) 启动演示系统（模型默认读取 checkpoints/best.pth）
python app/app.py            # 浏览器打开 http://127.0.0.1:5000
```

## 实验结果（PASCAL VOC 2007 test，mAP %）

所有方法统一代码、统一数据划分、统一随机种子 seed=42、训练 20 epochs、batch size 64。

| 方法 | 10% mAP | 30% mAP | 50% mAP | OF1@50% | CF1@50% |
|---|---|---|---|---|---|
| SARB-lite（KMeans 原型） | 76.2 | 85.0 | 86.7 | 79.4 | 77.2 |
| SARB-lite + 自适应 GMM（本文） | **77.1** | 85.0 | 86.6 | 79.2 | 77.0 |
| SARB-lite + Partial SupCon | 72.3 | 84.3 | 85.2 | 78.9 | 76.3 |
| SARB-lite + GMM + SupCon | 72.1 | 84.7 | 85.5 | 78.9 | 76.3 |

补充：同配置全监督参考（100% 标签、普通 BCE）mAP 为 **85.8%**（最佳轮次第 11 轮）；SupCon 权重 λ₃=0.03 的敏感性试验（10%：75.6；50%：86.2）见论文第 4.3 节。完整指标（OP/OR/OF1/CP/CR/CF1 与各类别 AP）见 `results/all_results.json` 与 `results/summaries/`。

结论概要：

- 低标签比例（10%）下，自适应 GMM 原型较 KMeans 提升 **+1.0 mAP**；标签充足时二者基本持平；
- 自适应拟合策略在 10% 时对 n_c < 512 的类别（协方差奇异风险）全部稳定完成拟合；
- Partial SupCon 在小规模 VOC 设定下未带来增益（λ₃=0.1 下降 0.3~4.0 点；λ₃=0.03 可明显缓解但仍未超越基线），论文中给出了成因分析与改进方向。

## 课程提交物

- 课程论文：`../202425220730_邹炜泉_基于高斯混合原型与监督对比学习的部分标签多标签图像识别.docx / .doc / .pdf`（同时备份于 `paper/`）
- 演示视频（约 29 秒）：`../DEMO_202425220730_邹炜泉.mp4`
- 演示模型权重：`checkpoints/best.pth`（50% 标签比例 GMM 原型模型，94.6 MB；因文件较大未纳入 git，随提交文件夹一并提交，可按上文命令重新训练得到）
- 代码仓库：https://github.com/pluto336/SARB-GMM-MLR （本地 Git 仓库 `SARB-GMM-MLR` 已推送至该 GitHub 公开仓库）

## 演示系统功能

- **图像识别**：上传/拖拽/选择示例图，实时输出 20 类概率、检出标签、阈值调节与推理耗时；
- **原型可视化**：按类别展示语义特征 PCA 二维投影、GMM 分量协方差椭圆与均值、KMeans 质心对比，以及样本数、有效分量数、自适应正则 ε；
- **实验结果**：方法 × 标签比例结果表、mAP 对比柱状图、训练收敛曲线；
- **方法架构**：算法流程图与自适应高斯拟合策略说明。

## 复现性说明

- 每个 epoch 的已知标签掩码由 `sample_partial_mask(seed, epoch)` 固定预生成；
- 所有对比方法共享同一数据增强、优化设置、训练轮数与评估脚本；
- 指标（mAP / OP / OR / OF1 / CP / CR / CF1）在 `src/metrics.py` 中统一实现；
- 实验汇总见 `results/`，各次运行日志与逐轮历史见 `results/histories/` 与 `results/summaries/`。
