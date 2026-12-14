import glob
import json
import os

MAIN = [("Baseline CNN", "baseline_relu_ce_s42"),
        ("Augmented CNN", "augmented_relu_ce_s42"),
        ("CustomNet (ReLU, CE)", "custom_relu_ce_aug_s42"),
        ("Transfer (MobileNetV2)", "transfer_relu_ce_s42")]
ACT = [("ReLU", "custom_relu_ce_aug_s42"),
       ("Swish", "custom_swish_ce_aug_s42"),
       ("HardSwish", "custom_hardswish_ce_aug_s42")]
LOSS = [("Cross-entropy", "custom_relu_ce_aug_s42"),
        ("Label smoothing (eps=0.1)", "custom_relu_ls_aug_s42"),
        ("Focal (gamma=2)", "custom_relu_focal_aug_s42")]
LAYER = [("Without ResidualConv+SE", "augmented_relu_ce_s42"),
         ("With ResidualConv+SE", "custom_relu_ce_aug_s42")]


def load(results_dir="results"):
    
    runs = {}
    for f in glob.glob(os.path.join(results_dir, "*", "metrics.json")):
        with open(f) as fh:
            r = json.load(fh)
        runs[r["run"]] = r
    return runs


def table(title, rows, runs):
    
    out = [f"### {title}", "",
           "| Variant | Accuracy | Macro-F1 | Top-5 | Params | Latency ms/img (bs=1) |",
           "|---|---|---|---|---|---|"]
    for label, run in rows:
        r = runs.get(run)
        if r is None:
            out.append(f"| {label} | n/a | n/a | n/a | n/a | n/a |")
        else:
            out.append(f"| {label} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
                       f"{r['top5']:.4f} | {r['params']:,} | {r['latency_ms_bs1']:.1f} |")
    return "\n".join(out) + "\n"


def per_class(runs):
    
    names = list(next(iter(runs.values()))["per_class_f1"].keys())
    out = ["### Per-class F1 (test set)", "",
           "| Run | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for run, r in sorted(runs.items()):
        out.append(f"| {run} | " + " | ".join(f"{r['per_class_f1'][n]:.3f}" for n in names) + " |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    runs = load()
    if not runs:
        raise SystemExit("No results found in results/*/metrics.json")
    text = "\n".join([table("Main model comparison", MAIN, runs),
                      table("Ablation 1: activation", ACT, runs),
                      table("Ablation 2: loss", LOSS, runs),
                      table("Ablation 3: layers", LAYER, runs),
                      per_class(runs)])
    with open("results/tables.md", "w") as fh:
        fh.write(text)
    print(text)