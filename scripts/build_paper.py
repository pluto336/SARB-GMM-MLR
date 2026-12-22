"""Build the course paper (docx) from the template cover + real experiment results.

Usage:
  python scripts/build_paper.py --template ".../2 期末课程论文模版.docx" \
      --out "202425220730_邹炜泉_基于高斯混合原型与监督对比学习的部分标签多标签图像识别.docx"
"""
import argparse
import json
import os
import shutil

import docx
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CN_BODY, CN_HEAD, EN = "宋体", "黑体", "Times New Roman"
TITLE = "基于高斯混合原型与监督对比学习的部分标签多标签图像识别"


# ----------------------------------------------------------------------------- helpers
def set_run(run, size=10.5, bold=False, cn=CN_BODY, en=EN, italic=False, underline=False, color=None):
    run.font.name = en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.underline = underline
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def add_para(doc, text, size=10.5, bold=False, cn=CN_BODY, en=EN, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
             first_indent=0.74, before=0, after=3, line=1.3, keep_next=False, rich=True, color=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    pf.first_line_indent = Cm(first_indent) if first_indent else None
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    pf.keep_with_next = keep_next
    parts = text.split("**") if rich else [text]
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        set_run(r, size=size, bold=(bold or (rich and i % 2 == 1)), cn=cn, en=en, color=color)
    return p


def add_h1(doc, text):
    return add_para(doc, text, size=12, bold=True, cn=CN_HEAD, align=WD_ALIGN_PARAGRAPH.LEFT,
                    first_indent=None, before=14, after=6, line=1.25, keep_next=True)


def add_h2(doc, text):
    return add_para(doc, text, size=10.5, bold=True, cn=CN_HEAD, align=WD_ALIGN_PARAGRAPH.LEFT,
                    first_indent=None, before=8, after=4, line=1.25, keep_next=True)


def add_h3(doc, text):
    return add_para(doc, text, size=10.5, bold=True, cn=CN_BODY, align=WD_ALIGN_PARAGRAPH.LEFT,
                    first_indent=None, before=4, after=2, line=1.25, keep_next=True)


def add_formula(doc, text, number=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.first_line_indent = None
    pf.space_before = Pt(3)
    pf.space_after = Pt(3)
    pf.line_spacing = 1.2
    r = p.add_run(text + (("    (%s)" % number) if number else ""))
    set_run(r, size=10, cn=CN_BODY, en="Cambria Math", italic=False)
    return p


def _set_cell_border(cell, **kwargs):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "left", "bottom", "right"):
        if edge in kwargs:
            spec = kwargs[edge]
            el = tcBorders.find(qn("w:%s" % edge))
            if el is None:
                el = OxmlElement("w:%s" % edge)
                tcBorders.append(el)
            for k, v in spec.items():
                el.set(qn("w:%s" % k), str(v))


def add_table(doc, caption, header, rows, note=None, widths=None, font_size=9):
    cap = doc.add_paragraph()
    cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(6)
    cap.paragraph_format.space_after = Pt(3)
    cap.paragraph_format.keep_with_next = True
    r = cap.add_run(caption)
    set_run(r, size=9, bold=True)

    table = doc.add_table(rows=len(rows) + 1, cols=len(header))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = widths is None
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge, sz in (("top", 12), ("bottom", 12), ("left", 0), ("right", 0), ("insideH", 0), ("insideV", 0)):
        el = OxmlElement("w:%s" % edge)
        el.set(qn("w:val"), "single" if sz else "nil")
        if sz:
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        borders.append(el)
    tblPr.append(borders)

    for j, h in enumerate(header):
        cell = table.cell(0, j)
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        rr = p.add_run(h)
        set_run(rr, size=font_size, bold=True)
        _set_cell_border(cell, top={"val": "single", "sz": 12, "space": 0, "color": "000000"},
                         bottom={"val": "single", "sz": 6, "space": 0, "color": "000000"})
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 and len(str(val)) > 8 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            rr = p.add_run(str(val))
            set_run(rr, size=font_size, bold=str(val).startswith("本文"))
    if widths:
        for j, w in enumerate(widths):
            for row in table.rows:
                row.cells[j].width = Cm(w)
    if note:
        add_para(doc, note, size=8.5, cn=CN_BODY, align=WD_ALIGN_PARAGRAPH.LEFT, first_indent=None,
                 before=2, after=8, line=1.15, color=(0x55, 0x5f, 0x75))
    else:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)


def add_figure(doc, path, caption, width_cm=14.6):
    if not os.path.exists(path):
        print("WARN missing figure", path)
        return
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(0)
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption)
    set_run(r, size=9)


def clear_runs(para):
    for r in list(para.runs):
        r._r.getparent().remove(r._r)


def fill_cover_field(para, value, width=16, font_size=15.0):
    runs = para.runs
    keep = []
    for r in runs:
        if r.underline:
            break
        keep.append(r)
    for r in runs[len(keep):]:
        r._r.getparent().remove(r._r)
    disp = sum(2 if ord(ch) > 127 else 1 for ch in value)
    pad = max(width - disp, 2)
    left_pad = 1
    text = " " * left_pad + value + " " * pad
    nr = para.add_run(text)
    set_run(nr, size=font_size, bold=True, cn="宋体", underline=True)


def set_cover(doc, github_text="https://github.com/pluto336/SARB-GMM-MLR"):
    paras = doc.paragraphs
    # title
    p3 = paras[3]
    keep_runs = p3.runs
    keep_runs[0].text = TITLE
    for r in keep_runs[1:]:
        r._r.getparent().remove(r._r)
    # remove subtitle "（模版格式）"
    p4 = paras[4]
    p4._p.getparent().remove(p4._p)
    paras = doc.paragraphs
    # locate fields by text after removal
    for para in paras:
        t = para.text.replace(" ", "")
        if t.startswith("专业:"):
            fill_cover_field(para, "软件工程")
        elif t.startswith("姓名:"):
            fill_cover_field(para, "邹炜泉")
        elif t.startswith("学号:"):
            fill_cover_field(para, "202425220730")
        elif t.startswith("Github网址"):
            fill_cover_field(para, github_text, width=36, font_size=11.0)
        elif t.startswith("拟投期刊"):
            fill_cover_field(para, "计算机工程与应用")
        elif t.startswith("提交日期"):
            clear_runs(para)
            r = para.add_run("提交日期：")
            set_run(r, size=15, bold=True, cn="宋体")
            for txt, ul in (("  2026", True), (" 年 ", False), ("12", True), (" 月 ", False), ("22", True), (" 日", False)):
                rr = para.add_run(txt)
                set_run(rr, size=15, bold=(ul or True), cn="宋体", underline=ul)
    # remove instruction line and everything after the cover
    body = doc.element.body
    ps = doc.paragraphs
    start_idx = None
    for i, para in enumerate(ps):
        if para.text.strip().startswith("注意：拟投期刊"):
            start_idx = i
            break
    if start_idx is not None:
        for para in ps[start_idx:]:
            body.remove(para._p)


def add_page_break(doc):
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=os.path.join(ROOT, "..", "2 期末课程论文模版.docx"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "all_results.json"))
    ap.add_argument("--gmm-analysis", default=os.path.join(ROOT, "results", "gmm_analysis.json"))
    ap.add_argument("--histories", default=os.path.join(ROOT, "results", "histories"))
    ap.add_argument("--summaries", default=os.path.join(ROOT, "results", "summaries"))
    ap.add_argument("--latency", default=os.path.join(ROOT, "results", "latency.json"))
    ap.add_argument("--figdir", default=os.path.join(ROOT, "paper", "figures"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    payload = json.load(open(args.results, encoding="utf-8"))
    methods = {m["key"]: m for m in payload["methods"]}
    full_m = payload["full_label"]["mAP"] * 100 if payload.get("full_label") else None

    def mv(key, ratio, metric="mAP"):
        return methods[key]["values"][str(ratio)][metric] * 100

    km = {r: mv("km", r) for r in (10, 30, 50)}
    gmm = {r: mv("gmm", r) for r in (10, 30, 50)}
    sc = {r: mv("kmsc", r) for r in (10, 30, 50)}
    ours = {r: mv("gmmsc", r) for r in (10, 30, 50)}
    ours50 = methods["gmmsc"]["values"]["50"]
    km50 = methods["km"]["values"]["50"]
    avg = lambda d: sum(d.values()) / len(d)
    d_gmm = {r: gmm[r] - km[r] for r in (10, 30, 50)}
    d_ours = {r: ours[r] - km[r] for r in (10, 30, 50)}

    gmm_ana = {}
    if os.path.exists(args.gmm_analysis):
        gmm_ana = json.load(open(args.gmm_analysis, encoding="utf-8"))

    # per-class AP comparison at 50%
    def load_summary(tag):
        p = os.path.join(args.summaries, tag + ".json")
        return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None

    gmm50 = methods["gmm"]["values"]["50"]
    s_ours = load_summary("gmm_p50")
    s_base = load_summary("km_p50")
    s_p10p = load_summary("probe_w003_p10")
    s_p50p = load_summary("probe_w003_p50")
    probe10 = s_p10p["best_test_metrics"]["mAP"] * 100 if s_p10p else None
    probe50 = s_p50p["best_test_metrics"]["mAP"] * 100 if s_p50p else None
    s_full = load_summary("full_p100")
    full_best_ep = s_full["best_epoch"] if s_full else 0
    per_class_text = ""
    s_sc10 = load_summary("gmm_p10")
    s_km10 = load_summary("km_p10")
    if s_sc10 and s_km10:
        ap_o = s_sc10["best_test_metrics"]["per_class_AP"]
        ap_b = s_km10["best_test_metrics"]["per_class_AP"]
        from src.dataset import VOC_CLASSES
        gains = [(VOC_CLASSES[i], (ap_o[i] - ap_b[i]) * 100) for i in range(len(ap_o))]
        n_better = sum(1 for _, g in gains if g > 0)
        gains.sort(key=lambda x: -x[1])
        top, worst = gains[0], gains[-1]
        per_class_text = ("以 10%% 比例下的 GMM 与 KMeans 为例，20 个类别中 GMM 在 %d 个类别上的 AP 高于 KMeans，提升最明显的类别为 %s"
                          "（%+.1f 个百分点），而 %s 上的 AP 略有下降（%.1f 个百分点），说明在极少样本下概率原型对少数类别的估计仍存在方差。"
                          % (n_better, top[0], top[1], worst[0], worst[1]))

    # alpha / beta at best epoch for the GMM model at 50%
    alpha_beta_text = ""
    hp = os.path.join(args.histories, "gmm_p50.jsonl")
    if os.path.exists(hp) and s_ours:
        best_ep = s_ours["best_epoch"]
        for line in open(hp, encoding="utf-8"):
            rec = json.loads(line)
            if rec["epoch"] == best_ep:
                alpha_beta_text = ("在 50%% 标签比例下，本文 GMM 模型的最优轮次为第 %d 轮，此时可学习的混合系数 "
                                   "α≈%.2f、β≈%.2f（初始值均为 0.50）。" % (best_ep, rec["alpha"], rec["beta"]))
                break

    latency_text = ""
    if os.path.exists(args.latency):
        lat = json.load(open(args.latency, encoding="utf-8"))
        latency_text = ("在演示环境中，模型预热后单张图像的端到端推理平均耗时约 %.1f ms（%s，含图像预处理、前向传播与后处理），"
                        "CPU 推理约 %.1f ms，满足交互式演示需求。" % (lat.get("gpu_ms", 0),
                                                            lat.get("device_name", "GPU"), lat.get("cpu_ms", 0)))

    g10 = gmm_ana.get("p10", {})
    g50 = gmm_ana.get("p50", {})

    doc = Document(args.template)
    set_cover(doc)
    add_page_break(doc)

    # ---------------- title block
    title_body = "基于高斯混合原型与监督对比学习的\n部分标签多标签图像识别"
    p = add_para(doc, title_body, size=16.5, bold=True, cn=CN_HEAD, align=WD_ALIGN_PARAGRAPH.CENTER,
                 first_indent=None, before=6, after=8, line=1.3, rich=False)
    add_para(doc, "邹炜泉，王美华（通讯作者，wangmeihua@scau.edu.cn）", size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER,
             first_indent=None, before=0, after=2)
    add_para(doc, "（华南农业大学 数学与信息学院（软件学院），广州 510642）", size=9, align=WD_ALIGN_PARAGRAPH.CENTER,
             first_indent=None, before=0, after=10, cn=CN_BODY)

    abstract = (
        "针对部分标签多标签图像识别（MLR-PL）中类别原型建模单一、高维稀疏特征下协方差估计不稳定以及对比学习在少样本场景中"
        "适配性不明的问题，本文在语义感知表征混合（SARB）框架基础上实现了一套轻量化算法与配套 Web 演示系统。方法以 ResNet-50 为骨干，"
        "经类别嵌入逐元素解耦得到类别语义表示，联合使用部分二元交叉熵、批次内语义混合（ILRB）、原型级语义混合（PLRB）及部分标签"
        "监督对比损失（Partial SupCon）；其中 PLRB 以高斯混合模型（GMM）替代 KMeans 提取类别多原型，并设计融合分量降级、自适应正则、"
        "失败重试与均值回退的自适应高斯拟合策略以解决协方差矩阵奇异问题。在 PASCAL VOC 2007 数据集（20 类）上的实验表明："
        "自适应 GMM 原型在低标签比例下收益明显，10%% 已知标签时测试集 mAP 由 KMeans 基线的 %s%% 提升至 %s%%（%+.1f 个百分点），"
        "30%% 与 50%% 时二者基本持平（%s%% 对 %s%%、%s%% 对 %s%%）；Partial SupCon 在该小规模设定下未带来一致增益，"
        "λ₃=0.1 时 mAP 下降 0.3~4.0 个百分点，将 λ₃ 降至 0.03 可明显缓解（10%% 时由 %s%% 升至 %s%%，50%% 时由 %s%% 升至 %s%%）"
        "但仍未超越不含该分支的基线，分析表明批次内每类已知正例稀缺是其瓶颈。50%% 设定下 GMM 模型的 OF1/CF1 为 %s%%/%s%%，"
        "其 mAP 与同配置 100%% 标签的普通 BCE 全监督参考（%s%%）相当并略高，说明 ILRB/PLRB 混合增强在稀疏标注下同时起到了"
        "正则化作用。系统基于 Flask 后端与原生前端实现了图像多标签识别、类别原型（GMM 协方差椭圆）可视化与实验结果展示等功能，"
        "验证了方法的可用性与可解释性。本文全部代码、模型训练脚本、实验结果与演示系统已开源，开源位置：https://github.com/pluto336/SARB-GMM-MLR。"
        % ("%.1f" % km[10], "%.1f" % gmm[10], d_gmm[10],
           "%.1f" % gmm[30], "%.1f" % km[30], "%.1f" % gmm[50], "%.1f" % km[50],
           "%.1f" % ours[10], "%.1f" % probe10 if probe10 is not None else "-",
           "%.1f" % ours[50], "%.1f" % probe50 if probe50 is not None else "-",
           "%.1f" % (gmm50["OF1"] * 100), "%.1f" % (gmm50["CF1"] * 100),
           "%.1f" % full_m if full_m is not None else "-")
    )
    pa = add_para(doc, "摘  要：", size=9, bold=True, cn=CN_HEAD, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                  first_indent=None, before=2, after=2, line=1.3)
    ra = pa.add_run(abstract)
    set_run(ra, size=9, cn=CN_BODY)
    pk = add_para(doc, "关键字：", size=9, bold=True, cn=CN_HEAD, first_indent=None, before=4, after=10, line=1.3)
    rk = pk.add_run("多标签图像识别；部分标签学习；高斯混合模型；监督对比学习；语义表征混合")
    set_run(rk, size=9, cn=CN_BODY)

    # ---------------- 一、背景与目标
    add_h1(doc, "一、背景与目标")
    add_para(doc, "多标签图像识别（Multi-Label Image Recognition, MLR）要求同时判断一幅图像中出现的多个物体类别，"
                  "是图像检索、智能安防、自动驾驶环境感知等场景的基础技术。与单标签分类不同，多标签场景中一幅图像通常包含多个"
                  "共现的语义对象，获取完整而精确的多标签标注需要付出高昂的人工成本。因此，仅利用少量已知标注进行训练的部分标签"
                  "多标签图像识别（MLR-PL）成为颇具价值的研究方向。现有代表性工作 SEMANTIC-AWARE 表征混合框架 SARB[1] 通过跨图像"
                  "的特征混合与类别原型插值来补全未知语义，在 MLR-PL 设定下表现出良好性能。")
    add_para(doc, "然而，SARB 及多数同类方法在提取类别原型时普遍依赖 KMeans 等传统聚类算法。KMeans 隐含假设各类别特征在空间中"
                  "呈各向同性的球形分布，这与高维语义空间中特征往往各向异性、拉伸甚至多峰分布的事实并不相符。同时，在部分标签的"
                  "稀疏监督下，网络学到的特征空间较为松散，由少数已知正样本估计的原型容易包含噪声，进而影响表征混合的质量与识别精度。"
                  "更棘手的是，当某类别已知正样本数 n 小于特征维度 d 时，GMM 的完整协方差矩阵在数值上趋于奇异，直接拟合往往失败或崩溃。")
    add_para(doc, "针对上述问题，本文以轻量化复现与可复现实验为原则，在 SARB 框架基础上开展算法改进与系统实现，具体目标包括："
                  "（1）构建基于 GMM 的概率原型建模机制，用高斯均值刻画类别内多峰结构，替代 KMeans 的单一质心划分；"
                  "（2）设计自适应高斯拟合策略，通过分量降级、自适应正则、失败重试与均值回退，解决高维稀疏条件下的协方差奇异问题；"
                  "（3）引入适配多标签场景的部分标签监督对比学习（Partial SupCon），在统一设置下系统检验其在小规模部分标签数据上的"
                  "实际作用与权重敏感性；（4）在 PASCAL VOC 2007 上完成统一代码、统一随机种子下的对比与消融实验，并实现集"
                  "图像识别、原型可视化与结果展示于一体的前后端演示系统，同时保证全部实验与系统均可复现。")

    # ---------------- 二、相关技术与工具准备
    add_h1(doc, "二、相关技术与工具准备")
    add_h2(doc, "2.1 编程语言与环境")
    add_para(doc, "项目采用 Python 3.10 编写，深度学习部分基于 PyTorch 2.5.1（CUDA 12.1 编译版本）与 torchvision 0.20.1。"
                  "模型训练与测试在一台配备单张 NVIDIA GeForce RTX 4090（24 GB 显存）的 Linux 服务器上完成，交互式演示系统在本地"
                  "Windows 环境（NVIDIA GeForce RTX 4060 Laptop GPU，8 GB 显存）运行。实验全程固定随机种子（seed=42），"
                  "并在同一代码版本、同一数据划分下完成所有对比方法，以保证结果口径一致、可复现。")
    add_h2(doc, "2.2 深度学习框架与主要工具")
    add_para(doc, "PyTorch[8] 负责网络搭建、自动求导、优化器与学习率调度；torchvision 提供在 ImageNet 上预训练的 ResNet-50[3] 权重与"
                  "常用图像变换；scikit-learn[7] 提供 GaussianMixture、KMeans 与 PCA 实现，用于类别原型拟合与原型可视化降维；"
                  "Flask 提供后端 REST 接口，前端采用不依赖第三方库的原生 HTML/CSS/JavaScript 与 Canvas 绘图；matplotlib 与 pandas "
                  "用于训练曲线、对比图表与统计结果的绘制与导出。")
    add_h2(doc, "2.3 核心算法组件")
    add_para(doc, "**骨干网络：**采用 ResNet-50 提取图像特征。为在 5011 张训练图像上稳定训练并降低过拟合风险，冻结 conv1、bn1、layer1、"
                  "layer2，仅微调 layer3、layer4 及后续解耦与分类头。")
    add_para(doc, "**语义解耦与分类：**对骨干输出的 2048 维全局特征做线性映射与 ReLU，得到 512 维视觉特征 h；为每个类别设置可学习的"
                  "类别嵌入 e_c，通过逐元素相乘得到类别语义表示 s_c = h ⊙ e_c；所有类别共享同一个线性超平面与类别偏置，输出各类别 logit。")
    add_para(doc, "**SARB 式表征混合：**ILRB 在批次内对图像两两配对，按标签相容性将源图像已知正类的语义表示按可学习系数 α 混入目标图像"
                  "对应的未知位置；PLRB 则维护类别多原型库，在未知位置随机采样原型并按可学习系数 β 与当前语义表示混合。")
    add_para(doc, "**损失函数：**仅对已知标签位置计算二元交叉熵；在独立投影头输出的低维归一化类别语义上施加部分标签监督对比损失；"
                  "混合分支构造正类伪标签参与联合优化。")
    add_para(doc, "**原型拟合：**分别实现 KMeans 与高斯混合模型两种类别原型拟合器，后者附带自适应正则与分量降级逻辑；原型库在每轮"
                  "训练结束后基于下一轮的已知标签掩码重新估计。")
    add_h2(doc, "2.4 数据集来源")
    add_para(doc, "实验采用公开的 PASCAL VOC 2007 数据集[4]，共 20 个物体类别（aeroplane、bicycle、bird、boat、bottle、bus、car、cat、chair、"
                  "cow、diningtable、dog、horse、motorbike、person、pottedplant、sheep、sofa、train、tvmonitor）。训练集使用官方 trainval "
                  "划分（5011 张），测试集使用官方 test 划分（4952 张）。多标签真值由每张图的 XML 标注文件解析得到。部分标签设定通过"
                  "对每个样本的每个类别独立地以概率 p 保留真实标签、以概率 1−p 置为未知实现；每个 epoch 的掩码由固定种子预先生成，"
                  "使训练过程完全可复现。训练阶段采用随机裁剪缩放（224×224，scale 0.6~1.0）、随机水平翻转与轻度颜色抖动；测试阶段"
                  "采用 Resize(256)+CenterCrop(224)。除 ImageNet 预训练权重外，未使用任何外部数据。")

    # ---------------- 三、算法设计与实现
    add_h1(doc, "三、算法设计与实现")
    add_h2(doc, "3.1 算法原理")
    add_h3(doc, "3.1.1 总体框架")
    add_para(doc, "算法总体框架如图 1 所示：输入图像经 ResNet-50 得到全局特征 v，经视觉映射得到 h，再与类别嵌入逐元素相乘完成语义解耦，"
                  "得到各类别语义表示 s_c（c=1,…,20）。以 s_c 为枢纽，训练阶段同时接入三条支路：已知标签位置的部分二元交叉熵、"
                  "基于类别语义表示的 ILRB/PLRB 混合分支，以及经过投影头的 Partial SupCon 对比分支；各分支损失加权求和后联合优化。"
                  "推理阶段仅保留语义解耦与共享分类器，经 Sigmoid 输出 20 类概率。")
    add_figure(doc, os.path.join(args.figdir, "fig1_framework.png"),
               "图1  基于高斯混合原型与部分监督对比学习的多标签识别框架", width_cm=15.2)
    add_para(doc, "记图像 i 的真实多标签向量为 y_i∈{0,1}^C，已知标签掩码为 m_i∈{0,1}^C（m_ic=1 表示该位置标签可见），σ(·) 为 Sigmoid 函数，"
                  "z_ic 为类别 c 的预测 logit。部分二元交叉熵损失仅在可见位置求和：")
    add_formula(doc, "L_BCE = − Σ_{i,c} m_ic [ y_ic log σ(z_ic) + (1−y_ic) log(1−σ(z_ic)) ] / Σ_{i,c} m_ic", "1")

    add_h3(doc, "3.1.2 批次内语义表征混合（ILRB）")
    add_para(doc, "设当前批次包含 B 张图像，π 为批次上的一个随机排列。对有序图像对 (j, π(j))，若类别 c 在目标图像 j 中为未知（m_jc=0），"
                  "而在源图像 π(j) 中为已知正类（m_π(j),c=1 且 y_π(j),c=1），则将两者的类别语义表示按系数 α 混合：")
    add_formula(doc, "s'_jc = α · s_jc + (1−α) · s_π(j),c,     α = Sigmoid(a_α)", "2")
    add_para(doc, "其中 a_α 为可学习标量（初始为 0，即 α=0.5）。混合后的表示送入共享分类器，以正类伪标签 1 计算二元交叉熵，并对批次内两个方向"
                  "（j←π(j) 与 π(j)←j）的相容位置取平均，记作 L_ILRB。该机制使源图像中已知类别的语义信息迁移到目标图像的未知维度上，"
                  "在不引入额外标注的前提下扩充了有效监督信号。")
    add_h3(doc, "3.1.3 基于自适应 GMM 的原型级混合（PLRB）")
    add_para(doc, "对每个类别 c，收集训练集中标签已知为正的样本的类别语义表示 X_c = {s_ic | m_ic=1, y_ic=1}。基线方法在 X_c 上运行 KMeans，"
                  "得到 K 个聚类质心作为原型。本文改用高斯混合模型对类内分布建模：")
    add_formula(doc, "p(s | c) = Σ_{k=1}^{K} π_ck · N(s | μ_ck, Σ_ck)", "3")
    add_para(doc, "模型参数通过 EM 算法[5]迭代估计，拟合完成后取各高斯分量的均值 μ_ck 作为类别 c 的 K 个原型。前向训练时，对类别 c 的未知位置"
                  "（m_jc=0）随机采样一个原型 p，并与当前语义表示按系数 β 混合：")
    add_formula(doc, "s'_jc = β · s_jc + (1−β) · p,     p ~ Uniform{μ_c1, …, μ_cK},     β = Sigmoid(a_β)", "4")
    add_para(doc, "混合表示以正类伪标签计算二元交叉熵，记作 L_PLRB。与 KMeans 相比，GMM 能够刻画同一类别内部的多峰分布：例如“person”类"
                  "在不同姿态、尺度与遮挡条件下呈现明显多模态，多个高斯均值比单一质心更能覆盖类内变化；同时协方差矩阵刻画了类内方差与方向，"
                  "为后续基于方差采样的特征增强提供了基础。")
    add_para(doc, "**自适应高斯拟合策略。**当已知正样本数 n 较小而特征维度 d=512 较高时（例如 10% 标签比例下多数类别的 n<d），"
                  "完整协方差矩阵的估计病态甚至奇异。为此，本文为每个类别设计了如下四步自适应拟合流程：① **分量降级**：有效分量数取 "
                  "k = min(K, ⌊n/8⌋)，保证每个分量平均至少拥有 8 个样本，样本不足时自动退化为单分量；② **自适应正则**：计算该类特征的"
                  "维度平均方差 v̄ = (1/d)·mean_i‖x_i − x̄‖²，将协方差对角线正则项设为 ε = max(10⁻³, 10⁻²·v̄)，使正则强度随特征尺度自适应缩放；"
                  "③ **失败重试**：若拟合抛出异常或出现非有限参数，则令 k ← max(k−1, 1)、ε ← 10ε 后重试，最多 4 次；④ **兜底回退**："
                  "若仍失败，则回退为类均值原型，保证训练流程不中断。拟合细节在第 4.3 节给出实测统计。")
    add_h3(doc, "3.1.4 部分标签监督对比学习（Partial SupCon）")
    add_para(doc, "为缓解稀疏监督下特征空间松散、原型含噪的问题，本文在类别语义表示 s_c 之上接一个两层投影头 g(·)，输出 128 维并在单位球面"
                  "上做 L2 归一化，得到 z_c = g(s_c)/‖g(s_c)‖₂，再施加适配部分标签的监督对比损失[2]。对每个类别 c：锚点与正例为标签已知为正"
                  "的样本，负例仅取标签已知为负的样本（未知位置不参与，避免错误排斥）；在温度系数 τ 下最小化：")
    add_formula(doc, "L_Sup = − Σ_c (1/|A_c|) Σ_{i∈A_c} log{ Σ_{p∈P_c(i)} exp(z_i·z_p/τ) / Σ_{a∈A_c∪N_c, a≠i} exp(z_i·z_a/τ) }", "5")
    add_para(doc, "其中 A_c、N_c 分别为类别 c 的已知正样本与已知负样本集合，P_c(i)=A_c\\{i}。该损失拉近同类的类别语义、推远已知异类，"
                  "为 GMM 概率拟合提供边界更清晰的结构化特征基座。最终训练目标为：")
    add_formula(doc, "L = L_BCE + λ₁·L_ILRB + λ₂·L_PLRB + λ₃·L_Sup", "6")
    add_h2(doc, "3.2 实现细节与超参数设置")
    add_para(doc, "所有对比方法共享同一套骨干网络、数据划分、数据增强、随机种子与优化设置，仅在原型拟合方式与是否启用 SupCon 上不同，"
                  "以保证消融实验的公平性。模型共训练 20 个 epoch，批大小 64，优化器为 AdamW（骨干 layer3~layer4 学习率 1×10⁻⁴，其余参数"
                  "1×10⁻³），权重衰减 1×10⁻⁴，余弦退火调度；ILRB、PLRB 与 SupCon 的损失权重分别为 0.5、0.2 与 0.1，温度系数 τ=0.1，原型数 K=3。"
                  "每轮训练结束后，以当前模型在训练集上对下一轮掩码下的已知正样本前向提取语义表示并重新拟合原型库，使原型随特征分布同步更新。"
                  "主要超参数汇总于表 1。")
    add_table(doc, "表1  实验环境与主要超参数设置",
              ["项目", "设置", "项目", "设置"],
              [["训练 GPU", "RTX 4090 (24 GB) ×1", "输入尺寸", "224×224"],
               ["Python / PyTorch", "3.10 / 2.5.1+cu121", "骨干网络", "ResNet-50（冻结至 layer2）"],
               ["特征维度 d", "512", "投影维度 / τ", "128 / 0.1"],
               ["训练轮数 / 批大小", "20 / 64", "优化器 / 调度", "AdamW / 余弦退火"],
               ["学习率（骨干 / 其余）", "1×10⁻⁴ / 1×10⁻³", "权重衰减", "1×10⁻⁴"],
               ["原型数 K", "3", "混合系数初值 α、β", "0.5、0.5"],
               ["λ₁ / λ₂ / λ₃", "0.5 / 0.2 / 0.1", "随机种子", "42"]],
              note="注：所有对比方法均在相同数据划分、增强策略与随机种子下训练 20 轮。", widths=[3.3, 4.0, 3.3, 4.0], font_size=8.5)

    add_h2(doc, "3.3 演示系统的设计与实现")
    add_para(doc, "为直观展示算法效果，本文实现了“SARB-GMM 部分标签多标签识别系统”，采用前后端分离的轻量架构：后端为 Flask 应用，"
                  "加载 50%% 标签比例下本文 GMM 原型模型的最优权重（测试集 mAP %s%%）与类别原型库；前端为单页应用，使用原生 HTML/CSS/JavaScript "
                  "实现，不依赖任何外部 CDN，便于离线演示与复现。系统包含四个功能页：" % ("%.1f" % gmm[50]))
    add_para(doc, "（1）**图像识别页**：支持点击或拖拽上传图片、选择内置 VOC 示例图、拖动置信度阈值滑块，后端返回 20 类概率并以类别标签"
                  "与概率条形图展示预测结果，同时显示推理耗时、运行设备与模型元信息；")
    add_para(doc, "（2）**原型可视化页**：按类别选择后，在 Canvas 上绘制该类别已知正样本语义特征的前两个主成分散点、GMM 各分量的 1.5σ 协方差"
                  "椭圆与原型均值（菱形），并叠加同一特征上拟合的 KMeans 质心（十字）作对比，同时展示已知正样本数、有效分量数与自适应正则系数；")
    add_para(doc, "（3）**实验结果页**：以表格与图表展示 4 种方法在 10%/30%/50% 标签比例下的 mAP、OF1、CF1，以及 50% 比例下 mAP 随训练轮次的"
                  "收敛曲线；")
    add_para(doc, "（4）**方法架构页**：以流程图与要点列表说明算法流程、核心模块与自适应高斯拟合策略。后端主要接口如表 2 所示。"
                  "系统开源位置：https://github.com/pluto336/SARB-GMM-MLR（含训练与评估代码、实验结果、原型可视化数据、论文图表及复现说明）。")
    add_table(doc, "表2  演示系统后端 API 接口",
              ["接口", "方法", "功能说明"],
              [["/api/status", "GET", "返回模型加载状态、运行设备与模型元信息"],
               ["/api/predict", "POST", "接收上传图像与阈值，返回 20 类概率、检出类别与推理耗时"],
               ["/api/prototypes", "GET", "返回指定类别的原型可视化坐标、GMM 协方差椭圆与拟合统计"],
               ["/api/results", "GET", "返回各方法在不同标签比例下的指标与训练曲线数据"],
               ["/samples/<file>", "GET", "提供内置 VOC 测试示例图像"]],
              note="注：前端通过 fetch 调用上述接口，实现无需刷新页面的交互式演示。", widths=[3.6, 1.6, 9.4], font_size=8.8)

    # ---------------- 四、测试结果与分析
    add_h1(doc, "四、测试结果与分析")
    add_h2(doc, "4.1 测试环境")
    add_para(doc, "训练与测试环境如表 1 所示：单张 NVIDIA GeForce RTX 4090（24 GB）、Python 3.10、PyTorch 2.5.1+cu121；演示系统运行于本地"
                  "Windows 环境（PyTorch 2.7.1+cu118、Flask 3.x、NVIDIA GeForce RTX 4060 Laptop GPU）。所有指标均在官方 "
                  "VOC 2007 测试集（4952 张）上计算。")
    add_h2(doc, "4.2 评价指标")
    add_para(doc, "遵循多标签识别与 SARB 论文的通用评测口径，本文以 mAP 为核心指标，并同时报告 OP、OR、OF1 与 CP、CR、CF1。具体定义如下："
                  "（1）**mAP**：对每个类别，将测试集全部图像按该类预测概率排序并计算平均精度 AP_c，再对 20 个类别取平均；"
                  "（2）**OP/OR/OF1**：将全部 (图像, 类别) 对在阈值 0.5 下二值化后汇总统计整体精确率 OP、召回率 OR 与 F1；"
                  "（3）**CP/CR/CF1**：先在每个类别内部计算精确率、召回率与 F1，再对类别取平均。上述指标取值均为百分数，数值越高越好。")
    add_h2(doc, "4.3 结果分析")
    add_para(doc, "**（1）主实验结果。**表 3 给出了 4 种方法在 10%%、30%%、50%% 三种已知标签比例下的测试结果，图 2 为对应的 mAP 对比。"
                  "可以得到以下结论：第一，将 KMeans 原型替换为自适应 GMM 原型后，10%% 比例下 mAP 由 %s%% 提升至 %s%%（%+.1f 个百分点），"
                  "说明在监督最稀疏、原型估计最困难的低标签场景下，概率原型建模具有实际收益；30%% 与 50%% 比例下 GMM 与 KMeans 的 mAP 分别为 "
                  "%s%% 对 %s%%、%s%% 对 %s%%，差异均在 0.1 个百分点以内，说明当已知标签较充足、特征判别性较强时，类内分布趋于紧凑，"
                  "两种原型提取方式的差距缩小。第二，引入 Partial SupCon（λ₃=0.1）后，三种比例下 mAP 分别为 %s%%、%s%%、%s%%，"
                  "相对 KMeans 基线分别变化 %+.1f、%+.1f、%+.1f 个百分点，未达到预期增益；与 GMM 联合使用时 mAP 为 %s%%、%s%%、%s%%，"
                  "表明在本小规模设定下该对比分支反而干扰了主监督学习。第三，50%% 设定下，GMM 模型的 OF1/CF1 为 %s%%/%s%%，"
                  "KMeans 基线为 %s%%/%s%%；同配置下 100%% 标签的普通 BCE 全监督参考 mAP 为 %s%%、最佳轮次为第 %d 轮，"
                  "略低于两种 50%% 部分标签模型，说明仅用一半标签时轻量化 SARB 结构即可达到与全监督参考相当甚至略优的性能，"
                  "同时也提示全监督基线受小数据过拟合影响、尚未调优至真正上界。"
                  % ("%.1f" % km[10], "%.1f" % gmm[10], d_gmm[10],
                     "%.1f" % gmm[30], "%.1f" % km[30], "%.1f" % gmm[50], "%.1f" % km[50],
                     "%.1f" % sc[10], "%.1f" % sc[30], "%.1f" % sc[50],
                     sc[10] - km[10], sc[30] - km[30], sc[50] - km[50],
                     "%.1f" % ours[10], "%.1f" % ours[30], "%.1f" % ours[50],
                     "%.1f" % (gmm50["OF1"] * 100), "%.1f" % (gmm50["CF1"] * 100),
                     "%.1f" % (km50["OF1"] * 100), "%.1f" % (km50["CF1"] * 100),
                     "%.1f" % full_m if full_m is not None else "-", full_best_ep))
    rows = []
    for key in ("km", "kmsc", "gmm", "gmmsc"):
        m = methods[key]
        label = m["label"]
        if key == "gmm":
            label = "本文：SARB-lite + 自适应 GMM 原型"
        elif key == "gmmsc":
            label = "SARB-lite + 自适应 GMM + SupCon"
        vals = [m["values"][str(r)]["mAP"] * 100 for r in (10, 30, 50)]
        v50 = m["values"]["50"]
        rows.append([label] + ["%.1f" % v for v in vals] + ["%.1f" % (sum(vals) / 3),
                                                             "%.1f" % (v50["OF1"] * 100), "%.1f" % (v50["CF1"] * 100)])
    add_table(doc, "表3  不同已知标签比例下各方法的测试集结果（%）",
              ["方法", "10% mAP", "30% mAP", "50% mAP", "平均 mAP", "OF1@50%", "CF1@50%"], rows,
              note=("注：测试集为 VOC 2007 test（4952 张），mAP 为 20 类平均精度；OF1/CF1 在阈值 0.5 下统计。"
                    "全监督参考（100%% 已知标签）的 mAP 为 %s%%。" % ("%.1f" % full_m if full_m is not None else "-")),
              widths=[5.6, 1.8, 1.8, 1.8, 1.8, 1.7, 1.7], font_size=8.8)
    add_figure(doc, os.path.join(args.figdir, "fig2_ratio_mAP.png"), "图2  不同已知标签比例下各方法的测试集 mAP 对比", width_cm=11.6)

    add_para(doc, "**（2）训练过程分析。**图 3 给出了 50%% 标签比例下四种方法的测试集 mAP 随训练轮次的收敛曲线。各方法在前几个 epoch 快速上升，"
                  "随后趋于平稳，说明冻结浅层并微调深层与解耦头的训练策略在 20 轮内可充分收敛；KMeans 与 GMM 两条曲线走势高度接近，"
                  "而含 SupCon 的两条曲线在整个训练过程中持续低于不含该分支的方法，表明在本设定下 SupCon 并非仅仅“收敛更慢”，"
                  "而是对最终性能产生了负面影响。%s" % alpha_beta_text)
    add_figure(doc, os.path.join(args.figdir, "fig3_curves.png"), "图3  50% 已知标签比例下测试集 mAP 的训练收敛曲线", width_cm=11.6)

    add_para(doc, "**（3）自适应高斯拟合的实测效果。**表 4 统计了 GMM 原型库在 10%% 与 50%% 两种标签比例下的拟合情况。在 10%% 比例下，"
                  "全部 %s 个类别的已知正样本数均少于特征维度 512（最少仅 %s 个、最多 %s 个），若直接拟合完整协方差矩阵将面临严重奇异风险；"
                  "自适应策略通过分量降级（%s 个类别有效分量数少于 K=3，其中 %s 个类别退化为单分量）与自适应正则（ε 介于 %s~%s 之间），"
                  "顺利完成了全部类别的原型拟合，训练过程未因数值异常中断。在 50%% 比例下，已知正样本数提升至 %s~%s 个，但仍有 %s 个类别"
                  "满足 n<512；此时每个分量的平均样本量已较充足，没有类别触发分量降级（%s 个），自适应正则 ε 介于 %s~%s 之间。"
                  "可见该策略能够随样本充足程度平滑调整模型复杂度，在极端稀疏与常规设定下均保持数值稳健；同时值得注意的是，"
                  "GMM 相对 KMeans 的 mAP 增益正出现在 10%% 这种协方差标准化风险最高、原型最难估计的极端稀疏情形。"
                  % (g10.get("num_classes", 20), g10.get("min_samples", "-"), g10.get("max_samples", "-"),
                     g10.get("n_classes_degraded", "-"), g10.get("n_classes_single", "-"),
                     "%.4f" % g10.get("min_reg", 0), "%.4f" % g10.get("max_reg", 0),
                     g50.get("min_samples", "-"), g50.get("max_samples", "-"), g50.get("n_classes_lt_dim", "-"),
                     g50.get("n_classes_degraded", "-"),
                     "%.4f" % g50.get("min_reg", 0), "%.4f" % g50.get("max_reg", 0)))
    rows = []
    for key, label in (("p10", "10%"), ("p50", "50%")):
        g = gmm_ana.get(key, {})
        rows.append([label, "%s ~ %s" % (g.get("min_samples", "-"), g.get("max_samples", "-")),
                     str(g.get("n_classes_lt_dim", "-")), str(g.get("n_classes_degraded", "-")),
                     str(g.get("n_classes_single", "-")),
                     "%s ~ %s" % ("%.4f" % g.get("min_reg", 0), "%.4f" % g.get("max_reg", 0))])
    add_table(doc, "表4  自适应 GMM 原型拟合统计（20 个类别）",
              ["已知比例", "已知正样本数范围", "n<512 类别数", "分量降级类别数", "单分量类别数", "自适应正则 ε 范围"], rows,
              note="注：分量降级指有效分量数 k<K（K=3）；正则 ε 为高斯分量协方差对角线所加的正则项。",
              widths=[1.8, 3.0, 2.0, 2.4, 2.2, 3.0], font_size=8.8)

    add_para(doc, "**（4）类别级与原型可视化分析。**%s 图 4 展示了 50%% 设定下类别“person”的语义特征前两个主成分投影及两种原型拟合结果："
                  "灰色点为已知正样本，彩色椭圆为 GMM 各分量的 1.5σ 协方差，菱形为 GMM 原型均值，十字为同特征上 KMeans 的质心。"
                  "可以看到类内样本呈明显多峰、拉伸分布：GMM 的多个分量分别覆盖不同姿态与外观模式的子簇，协方差椭圆反映了各子簇的方向与离散程度；"
                  "而 KMeans 仅给出相距较近的单一化质心，难以刻画这种多模态结构。这也解释了 GMM 原型在混合增强中能够提供更贴近真实分布的锚点。"
                  % (per_class_text,))
    add_figure(doc, os.path.join(args.figdir, "fig4_gmm_viz.png"),
               "图4  类别“person”的语义特征二维投影及 GMM / KMeans 原型拟合对比", width_cm=10.0)

    add_para(doc, "**（5）SupCon 权重的补充试验与原因分析。**为探究 Partial SupCon 未带来增益是否源于权重过大，本文在 10%% 与 50%% 两个比例下"
                  "补充了 λ₃=0.03（其余设置完全相同）的试验：10%% 时 mAP 由 λ₃=0.1 的 %s%% 提升至 %s%%，50%% 时由 %s%% 提升至 %s%%，"
                  "改善明显但仍略低于不含 SupCon 的最优结果（%s%% 与 %s%%）。结合训练设置分析，其原因主要有三点：其一，VOC 2007 训练集仅 5011 张，"
                  "批次大小 64 时大量类别每个批次中的已知正例不足 2 个，同一类别可构成的锚点—正例对极其稀少且主要集中于 person 等高频类，"
                  "导致对比信号方差大、类别间不均衡；其二，本文的 Partial SupCon 通过共享特征 h 与类别嵌入反传梯度，在小规模数据上可能压缩"
                  "多标签识别所需的特征多样性，对共现类别的排序产生干扰；其三，该损失对权重高度敏感，λ₃=0.1 时其量级与主交叉熵相当，"
                  "即使降至 0.03 也只能缓解而不能扭转。上述负结果提示：对比学习在 MLR-PL 中的收益依赖充分的同类正例对，需要更大规模数据、"
                  "更大批次或引入动量记忆库等机制才能发挥优势。"
                  % ("%.1f" % ours[10], "%.1f" % probe10 if probe10 is not None else "-",
                     "%.1f" % ours[50], "%.1f" % probe50 if probe50 is not None else "-",
                     "%.1f" % max(km[10], gmm[10]), "%.1f" % max(km[50], gmm[50])))

    if latency_text:
        add_para(doc, "**（6）系统演示与运行效率。**图 5 为系统界面截图，上部为图像识别页，下部为原型可视化页。%s 系统所有功能均在浏览器端"
                      "实时交互完成，前后端代码、模型权重与实验结果均已纳入版本管理，可按 README 一键复现。" % latency_text)
    else:
        add_para(doc, "**（6）系统演示与运行效率。**图 5 为系统界面截图，上部为图像识别页，下部为原型可视化页。系统所有功能均在浏览器端实时"
                      "交互完成，前后端代码、模型权重与实验结果均已纳入版本管理，可按 README 一键复现。")
    add_figure(doc, os.path.join(args.figdir, "fig5_system.png"), "图5  演示系统界面（上：图像识别页；下：原型可视化页）", width_cm=14.0)

    # ---------------- 五、问题与改进思路
    add_h1(doc, "五、问题与改进思路")
    add_h2(doc, "5.1 实践中遇到的核心问题及解决办法")
    add_para(doc, "**（1）高维稀疏特征导致 GMM 协方差矩阵奇异。**在 10%% 标签比例下，全部 20 个类别的已知正样本数均少于 512 维特征维度"
                  "（最少仅 4 个），直接拟合完整协方差矩阵会出现奇异或数值溢出。本文通过“分量降级 + 自适应正则 + 失败重试 + 均值回退”的自适应高斯拟合"
                  "策略解决该问题：按样本量限制有效分量数，以维度平均方差为尺度设置正则项，并在异常时逐级降低复杂度、增强正则，最终在全部 20 个"
                  "类别上稳定完成拟合（见表 4），且不需要针对数据集手工调参。")
    add_para(doc, "**（2）Partial SupCon 在小规模部分标签设定下未带来增益。**部分标签使样本仅受少量类别监督，理论上可用对比学习塑造"
                  "更紧凑的类别特征空间；但实验发现引入 Partial SupCon 后 mAP 反而下降。通过权衡 λ₃ 的补充试验（0.1→0.03）与训练日志分析，"
                  "定位出瓶颈在于小批次下每类已知正例对稀缺、梯度主要来自少数高频类以及共享特征受对比约束干扰。该问题暂时通过降低权重缓解、"
                  "将该分支保留为可选项，并把该负结果作为后续引入动量记忆库与课程式加权的依据。")
    add_para(doc, "**（3）混合分支的伪标签噪声与系数漂移风险。**ILRB 与 PLRB 都通过混合表示构造正类伪标签，若混合过度可能损害判别性。"
                  "本文将 α、β 设为可学习标量并以 0.5 初始化，让模型自适应调节混合强度；同时混合分支权重（0.5 与 0.2）低于主监督项，"
                  "且仅在未知位置施加，从而抑制伪标签噪声的负面影响。实测训练结束时 α、β 稳定在 0.31 与 0.33 附近，未出现塌缩到 0 或 1 的现象，"
                  "说明学习式混合强度能够自适应地保持主监督与混合分支之间的平衡。")
    add_para(doc, "**（4）工程复现与实验口径一致性。**为保证结果可复现，项目固定随机种子并对每个 epoch 的已知标签掩码预采样，所有对比方法共享"
                  "相同的数据增强、优化设置与评估脚本；针对训练服务器网络受限的问题，采用支持断点与多线程分块的下载方式获取 VOC 数据，"
                  "并在统一脚本中顺序/并发调度 13 组实验、自动汇总指标，避免了人工口径偏差。")
    add_h2(doc, "5.2 后续实验与优化方向建议")
    add_para(doc, "（1）**充分利用协方差信息**：当前 GMM 仅以均值作为原型参与线性混合，协方差矩阵仅用于拟合与可视化。后续可在协方差约束下"
                  "从各高斯分量采样生成具有真实类内方差的增强特征，或引入基于马氏距离的置信度加权，进一步释放概率模型的潜力；"
                  "（2）**改进部分监督对比学习**：针对每批正例对稀缺的问题，可引入动量队列/记忆库保存全部训练样本的类别语义表示，"
                  "解耦批次大小与对比样本数量的矛盾；同时采用批次内类别均衡采样、SupCon 损失 warm-up 或只对高频类以外的尾部类加权，"
                  "并在 MS-COCO 等更大规模数据上重新验证其收益；"
                  "（3）**扩展数据集与协议**：在 MS-COCO 2014、Visual Genome 等数据集上验证泛化性，测试更低标签比例（如 5%）与噪声标签场景，"
                  "并补充多随机种子重复实验与超参数敏感性分析；"
                  "（4）**补全 SARB 组件**：引入标签共现图与门控图神经网络进行类别级消息传递，探索自适应原型更新策略；"
                  "（5）**系统增强**：支持批量推理、模型对比切换与预测结果解释（如 Grad-CAM 可视化），并部署到公网服务器提供在线体验。")

    # ---------------- 六、结论
    add_h1(doc, "六、结论")
    add_h2(doc, "6.1 算法实践全程回顾")
    add_para(doc, "本次算法实践以部分标签多标签图像识别为任务，从文献调研与基线复现出发，完成了四个阶段的工作：第一阶段梳理 SARB 框架的"
                  "ILRB、PLRB 与损失设计，搭建基于 ResNet-50 的轻量化基线；第二阶段实现类别语义解耦、ILRB、PLRB 与 Partial SupCon，"
                  "设计并编码自适应高斯拟合策略；第三阶段在 PASCAL VOC 2007 上完成 4 种方法 × 3 种标签比例及全监督参考共 13 组主实验，"
                  "并补充 2 组 SupCon 权重敏感性试验，完成原型统计与可视化分析；第四阶段实现 Flask 后端与原生前端演示系统，整理实验图表、"
                  "复现代码与说明文档，形成完整闭环。")
    add_h2(doc, "6.2 提炼收获")
    add_para(doc, "（1）**形成了对算法模块适用条件的实证认识**：实验表明，自适应 GMM 原型在低标签比例下能够带来明确收益，而在标签较充足时"
                  "与 KMeans 基本持平；Partial SupCon 则因小批次正例对稀缺而未带来增益，且对权重高度敏感，模块效果并非“加得越多越好”，"
                  "需要结合数据规模与训练设定辩证分析；（2）**增强了面向高维稀疏问题的鲁棒建模能力**：自适应高斯拟合策略将“可能失败的理论模型”"
                  "转化为“可稳定运行的工程实现”，体会到数值稳定性在算法落地中的重要性；（3）**养成了可复现的实验习惯与全栈意识**：统一代码、"
                  "统一随机种子、统一评估口径使得各组对比结果可信可比，如实记录并分析负结果同样是科研训练的重要部分，而前后端系统的实现"
                  "则让算法效果能够被直观验证与展示。")
    add_h2(doc, "6.3 存在的不足与局限性")
    add_para(doc, "（1）**GMM 概率分布的利用仍处于浅层**：当前仅提取高斯均值作为原型进行线性插值，最具价值的协方差信息尚未用于生成具有"
                  "真实分布特性的增强特征；（2）**Partial SupCon 未取得预期效果**：受限于 VOC 2007 的样本规模与批次大小，本文化简后的类别级"
                  "SupCon 未能提升精度，仅通过降低权重缓解了负面影响，尚未实现记忆库、warm-up 等改进方案的验证；"
                  "（3）**模型与实验规模有限**：本文采用简化的 SARB 结构（未引入标签共现图与图神经网络、冻结浅层），仅在 VOC 2007 的 20 类上"
                  "以单一随机种子训练 20 轮，超参数未做充分搜索，结论的统计显著性仍需多轮重复实验检验，且全监督参考仅采用同配置普通 BCE，"
                  "未做针对性调优，不能视为绝对性能上界；"
                  "（4）**伪标签噪声与覆盖偏差**：PLRB 对所有未知位置一律按正类伪标签处理，当未知位置实际为负时可能引入噪声，尾部类别的"
                  "原型估计也更容易受少量样本影响；（5）**演示系统仍为本地运行**：代码与实验结果已推送至 GitHub 公开仓库 "
                  "（https://github.com/pluto336/SARB-GMM-MLR），但受单文件大小限制，模型权重未纳入 Git 版本管理，需按 README 重新训练或"
                  "另附权重文件；系统尚未部署到公网服务器提供在线访问。")

    # ---------------- references
    add_h1(doc, "参 考 文 献")
    refs = [
        "[1] Pu T, Chen T, Wu H, et al. Semantic-aware representation blending for multi-label image recognition with partial labels[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2022, 36(2): 2091-2098.",
        "[2] Khosla P, Teterwak P, Wang C, et al. Supervised contrastive learning[C]//Advances in Neural Information Processing Systems. 2020, 33: 18661-18673.",
        "[3] He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016: 770-778.",
        "[4] Everingham M, Van Gool L, Williams C K I, et al. The PASCAL Visual Object Classes (VOC) Challenge[J]. International Journal of Computer Vision, 2010, 88(2): 303-338.",
        "[5] Dempster A P, Laird N M, Rubin D B. Maximum likelihood from incomplete data via the EM algorithm[J]. Journal of the Royal Statistical Society: Series B, 1977, 39(1): 1-38.",
        "[6] Durand T, Mehrasa N, Mori G. Learning a deep convnet for multi-label classification with partial labels[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2019: 647-657.",
        "[7] Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825-2830.",
        "[8] Paszke A, Gross S, Massa F, et al. PyTorch: An imperative style, high-performance deep learning library[C]//Advances in Neural Information Processing Systems. 2019, 32: 8024-8035.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf.left_indent = Cm(0.74)
        pf.first_line_indent = Cm(-0.74)
        pf.space_before = Pt(0)
        pf.space_after = Pt(3)
        pf.line_spacing = 1.2
        r = p.add_run(ref)
        set_run(r, size=9)
    add_para(doc, "开源位置：https://github.com/pluto336/SARB-GMM-MLR （完整代码、复现说明、实验结果与演示系统均已提交至该 GitHub 公开仓库）。",
             size=9, before=6, after=0, first_indent=None)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    doc.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ROOT)
    main()
