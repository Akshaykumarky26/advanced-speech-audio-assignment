import argparse
import json
import os
import random
import numpy as np

def distribution_entropy(counts: dict) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    K = len(counts)
    if K <= 1:
        return 0.0
    H = 0.0
    for v in counts.values():
        if v > 0:
            p = v / total
            H -= p * np.log2(p)
    return H / np.log2(K)

def representation_gap(counts: dict) -> dict:
    total = sum(counts.values())
    if total == 0:
        return {k: 0.0 for k in counts}
    K = len(counts)
    uniform = 1.0 / K
    return {k: round((v / total - uniform) / uniform, 3)
            for k, v in counts.items()}

def documentation_debt(labels: list, missing_sentinel=None) -> float:
    n_missing = sum(1 for l in labels if l is None or l == "" or l == missing_sentinel)
    return n_missing / len(labels) if labels else 0.0

def check_threshold(value: float, threshold: float, direction: str = "ge") -> str:
    if direction == "ge":                                 
        if value >= threshold:
            return "PASS"
        elif value >= threshold * 0.95:
            return "WARN"
        return "FAIL"
    else:                                
        if value <= threshold:
            return "PASS"
        elif value <= threshold * 1.1:
            return "WARN"
        return "FAIL"

def generate_synthetic_metadata(n_samples: int = 5000,
                                seed: int = 42) -> list:
    rng = random.Random(seed)

    gender_dist = {"male": 0.69, "female": 0.22, "other": 0.02, None: 0.07}
    age_dist = {
        "teens": 0.04, "twenties": 0.31, "thirties": 0.22,
        "fourties": 0.14, "fifties": 0.10, "sixties": 0.07,
        "seventies": 0.03, "eighties": 0.02, None: 0.07
    }
    accent_dist = {
        "us": 0.38, "england": 0.18, "australia": 0.06,
        "canada": 0.06, "india": 0.05, "scotland": 0.04,
        "ireland": 0.03, "other": 0.15, None: 0.05
    }

    def sample_from(dist):
        r = rng.random()
        cumulative = 0.0
        for k, p in dist.items():
            cumulative += p
            if r < cumulative:
                return k
        return list(dist.keys())[-1]

    records = []
    for i in range(n_samples):
        records.append({
            "id": f"cv_{i:06d}",
            "gender": sample_from(gender_dist),
            "age":    sample_from(age_dist),
            "accent": sample_from(accent_dist),
        })

    return records

def run_audit(records: list) -> dict:
    n = len(records)

    gender_labels = [r["gender"] for r in records]
    gender_known  = [l for l in gender_labels if l is not None]
    gender_counts_all = {}
    for l in gender_known:
        gender_counts_all[l] = gender_counts_all.get(l, 0) + 1

    n_male   = gender_counts_all.get("male", 0)
    n_female = gender_counts_all.get("female", 0)
    mf_ratio = round(n_male / max(n_female, 1), 2)

    gender_binary = {"male": n_male, "female": n_female}
    gender_entropy = distribution_entropy(gender_binary)
    gender_missing = documentation_debt(gender_labels)
    gender_gap = representation_gap(gender_binary)

    age_labels = [r["age"] for r in records]
    age_known  = [l for l in age_labels if l is not None]
    age_counts = {}
    for l in age_known:
        age_counts[l] = age_counts.get(l, 0) + 1
    age_entropy = distribution_entropy(age_counts)
    age_missing = documentation_debt(age_labels)
    age_gap = representation_gap(age_counts)

    accent_labels = [r["accent"] for r in records]
    accent_known  = [l for l in accent_labels if l is not None]
    accent_counts = {}
    for l in accent_known:
        accent_counts[l] = accent_counts.get(l, 0) + 1
    accent_entropy = distribution_entropy(accent_counts)
    accent_missing = documentation_debt(accent_labels)
    accent_gap = representation_gap(accent_counts)

    n_missing_any = sum(
        1 for r in records
        if r["gender"] is None or r["age"] is None or r["accent"] is None
    )
    total_debt = n_missing_any / n

    metrics = [
        ("Gender M:F ratio",      mf_ratio,       1.5,  "le"),
        ("Gender entropy",        gender_entropy,  0.85, "ge"),
        ("Age entropy",           age_entropy,     0.85, "ge"),
        ("Accent entropy",        accent_entropy,  0.85, "ge"),
        ("Gender missing label",  gender_missing,  0.05, "le"),
        ("Age missing label",     age_missing,     0.05, "le"),
        ("Accent missing label",  accent_missing,  0.05, "le"),
        ("Total documentation debt", total_debt,   0.05, "le"),
    ]

    metric_results = []
    for name, value, threshold, direction in metrics:
        status = check_threshold(value, threshold, direction)
        metric_results.append({
            "metric":    name,
            "value":     round(value, 4),
            "threshold": threshold,
            "status":    status,
        })

    return {
        "n_samples":      n,
        "metrics":        metric_results,
        "gender_counts":  gender_counts_all,
        "age_counts":     age_counts,
        "accent_counts":  accent_counts,
        "gender_gap":     gender_gap,
        "age_gap":        age_gap,
        "accent_gap":     accent_gap,
    }

def plot_bias_charts(report: dict, save_path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not available, skipping plot.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for ax, (title, counts) in zip(
        axes,
        [("Gender Distribution", report["gender_counts"]),
         ("Age Distribution", report["age_counts"]),
         ("Accent Distribution", report["accent_counts"])]
    ):
        labels = list(counts.keys())
        values = [counts[k] for k in labels]
        ax.bar(labels, values, color="gray", edgecolor="black")
        ax.set_title(title)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Mozilla Common Voice Bias Audit", fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Bias plot saved: {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=5000)
    parser.add_argument("--out_dir",   default="audit_outputs")
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Generating synthetic metadata ({args.n_samples} samples)...")
    records = generate_synthetic_metadata(args.n_samples, args.seed)

    print("Running bias audit...")
    report = run_audit(records)

    print(f"\n{'Metric':<30} {'Value':>10} {'Threshold':>12} {'Status':>8}")
    print("-" * 64)
    for m in report["metrics"]:
        print(f"{m['metric']:<30} {m['value']:>10.4f} {m['threshold']:>12} {m['status']:>8}")

    print(f"\nRepresentation gap (gender): {report['gender_gap']}")
    print(f"Representation gap (age):    {report['age_gap']}")

    json_path = os.path.join(args.out_dir, "audit_summary.json")
    summary = {
        "n_samples": report["n_samples"],
        "metrics":   report["metrics"],
        "gender_gap": report["gender_gap"],
        "age_gap":    report["age_gap"],
        "accent_gap": report["accent_gap"],
    }
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAudit saved: {json_path}")

    plot_bias_charts(report, os.path.join(args.out_dir, "audit_bias_plots.png"))

if __name__ == "__main__":
    main()
