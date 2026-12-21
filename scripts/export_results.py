"""Aggregate per-run summaries into results.json / results/table.md for the demo app and paper."""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = [
    ("km", "SARB-lite（KMeans 原型）"),
    ("gmm", "SARB-lite + 自适应 GMM（本文）"),
    ("kmsc", "SARB-lite + Partial SupCon"),
    ("gmmsc", "SARB-lite + GMM + SupCon"),
]
RATIOS = [10, 30, 50]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_history(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", default=os.path.join(ROOT, "outputs"))
    p.add_argument("--app-data", default=os.path.join(ROOT, "app", "static", "data"))
    p.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    args = p.parse_args()

    methods = []
    curves = {}
    for key, label in METHODS:
        values = {}
        for r in RATIOS:
            tag = "%s_p%02d" % (key, r)
            sp = os.path.join(args.out_root, tag, "summary.json")
            if os.path.exists(sp):
                m = load_json(sp)["best_test_metrics"]
                values[str(r)] = {k: m[k] for k in ["mAP", "OP", "OR", "OF1", "CP", "CR", "CF1"]}
            hp = os.path.join(args.out_root, tag, "history.jsonl")
            if r == 50 and os.path.exists(hp):
                curves[label] = [round(row["test_mAP"], 4) for row in load_history(hp)]
        methods.append({"key": key, "label": label, "is_ours": key == "gmm", "values": values})

    full = None
    sp = os.path.join(args.out_root, "full_p100", "summary.json")
    if os.path.exists(sp):
        m = load_json(sp)["best_test_metrics"]
        full = {"label": "全监督参考（100% 已知标签）",
                **{k: m[k] for k in ["mAP", "OP", "OR", "OF1", "CP", "CR", "CF1"]}}

    payload = {
        "ratios": RATIOS,
        "methods": methods,
        "full_label": full,
        "curves": curves,
        "curves_note": "prob=50% 时测试集 mAP 随训练轮次的变化",
        "footnote": "PASCAL VOC 2007（20 类，trainval 5011 张训练 / test 4952 张测试），ResNet-50 骨干，"
                    "20 epochs，batch size 64，AdamW，统一随机种子 seed=42；mAP 为 20 类平均精度均值。",
    }
    os.makedirs(args.app_data, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    with open(os.path.join(args.app_data, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.results_dir, "all_results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # markdown table
    lines = ["| 方法 | 10% mAP | 30% mAP | 50% mAP | 50% OF1 | 50% CF1 |", "|---|---|---|---|---|---|"]
    for m in methods:
        vals = m["values"]
        row = [m["label"]]
        for r in RATIOS:
            row.append(("%.1f" % (vals[str(r)]["mAP"] * 100)) if str(r) in vals else "-")
        row.append(("%.1f" % (vals["50"]["OF1"] * 100)) if "50" in vals else "-")
        row.append(("%.1f" % (vals["50"]["CF1"] * 100)) if "50" in vals else "-")
        lines.append("| " + " | ".join(row) + " |")
    if full:
        lines.append("| %s | %.1f | %.1f | %.1f | %.1f | %.1f |" % (
            full["label"], full["mAP"] * 100, full["mAP"] * 100, full["mAP"] * 100,
            full["OF1"] * 100, full["CF1"] * 100))
    with open(os.path.join(args.results_dir, "table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
