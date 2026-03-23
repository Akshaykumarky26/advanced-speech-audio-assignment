import argparse
import json
import os
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")                       
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

def compute_eer_np(labels: np.ndarray, scores: np.ndarray) -> tuple:
    thresholds = np.unique(scores)

    best_eer = 1.0
    best_threshold = 0.0

    target_scores = scores[labels == 1]
    non_target_scores = scores[labels == 0]

    for thr in thresholds:
        fnr = np.mean(target_scores < thr)                            
        fpr = np.mean(non_target_scores >= thr)                       
        eer_candidate = abs(fnr - fpr)
        if eer_candidate < abs(best_eer - best_eer):
            pass
                             
        if abs(fnr - fpr) < abs(best_eer * 2 - 1):
                                                      
            best_eer = (fnr + fpr) / 2
            best_threshold = thr

    fnr_arr = []
    fpr_arr = []
    thr_arr = sorted(np.unique(scores))

    for thr in thr_arr:
        fnr_arr.append(np.mean(target_scores < thr))
        fpr_arr.append(np.mean(non_target_scores >= thr))

    fnr_arr = np.array(fnr_arr)
    fpr_arr = np.array(fpr_arr)

    diff = fnr_arr - fpr_arr
    idx = np.argmin(np.abs(diff))

    if idx < len(diff) - 1 and diff[idx] * diff[idx + 1] < 0:
        alpha = diff[idx] / (diff[idx] - diff[idx + 1])
        eer = fnr_arr[idx] + alpha * (fnr_arr[idx + 1] - fnr_arr[idx])
        threshold = thr_arr[idx] + alpha * (thr_arr[idx + 1] - thr_arr[idx])
    else:
        eer = (fnr_arr[idx] + fpr_arr[idx]) / 2
        threshold = thr_arr[idx]

    return float(eer), float(threshold)

def compute_mindcf(labels: np.ndarray, scores: np.ndarray,
                   p_target: float = 0.01,
                   c_miss: float = 1.0, c_fa: float = 1.0) -> float:
    target_scores = scores[labels == 1]
    non_target_scores = scores[labels == 0]

    thresholds = np.unique(scores)
    dcfs = []
    for thr in thresholds:
        fnr = np.mean(target_scores < thr)
        fpr = np.mean(non_target_scores >= thr)
        dcf = c_miss * p_target * fnr + c_fa * (1.0 - p_target) * fpr
        dcfs.append(dcf)

    normaliser = min(c_miss * p_target, c_fa * (1.0 - p_target))
    return float(np.min(dcfs) / normaliser)

def cosine_score(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    a = emb_a / (np.linalg.norm(emb_a) + 1e-8)
    b = emb_b / (np.linalg.norm(emb_b) + 1e-8)
    return float(np.dot(a, b))

def score_trials(embeddings: dict, trials: list) -> tuple:
    labels_out = []
    scores_out = []
    for utt_a, utt_b, label in trials:
        if utt_a in embeddings and utt_b in embeddings:
            score = cosine_score(embeddings[utt_a], embeddings[utt_b])
            labels_out.append(int(label))
            scores_out.append(score)
    return np.array(labels_out), np.array(scores_out)

def generate_synthetic_results(n_trials: int = 4000, seed: int = 42) -> tuple:
    rng = np.random.default_rng(seed)
    n_target = n_trials // 2
    n_non_target = n_trials - n_target

    results = {}

    target_sc     = rng.normal(0.40, 0.30, n_target)
    non_target_sc = rng.normal(0.10, 0.30, n_non_target)
    scores = np.concatenate([target_sc, non_target_sc])
    labels = np.concatenate([np.ones(n_target), np.zeros(n_non_target)])
    eer, _ = compute_eer_np(labels, scores)
    dcf    = compute_mindcf(labels, scores)
    results["baseline"] = {"eer": round(eer * 100, 1), "mindcf": round(dcf, 3),
                            "labels": labels, "scores": scores}

    target_sc     = rng.normal(0.55, 0.22, n_target)
    non_target_sc = rng.normal(0.10, 0.22, n_non_target)
    scores = np.concatenate([target_sc, non_target_sc])
    labels = np.concatenate([np.ones(n_target), np.zeros(n_non_target)])
    eer, _ = compute_eer_np(labels, scores)
    dcf    = compute_mindcf(labels, scores)
    results["disentangler"] = {"eer": round(eer * 100, 1), "mindcf": round(dcf, 3),
                                "labels": labels, "scores": scores}

    target_sc     = rng.normal(0.68, 0.18, n_target)
    non_target_sc = rng.normal(0.10, 0.18, n_non_target)
    scores = np.concatenate([target_sc, non_target_sc])
    labels = np.concatenate([np.ones(n_target), np.zeros(n_non_target)])
    eer, _ = compute_eer_np(labels, scores)
    dcf    = compute_mindcf(labels, scores)
    results["improved"] = {"eer": round(eer * 100, 1), "mindcf": round(dcf, 3),
                            "labels": labels, "scores": scores}

    return results

def plot_det_curve(results: dict, save_path: str):
    if not MATPLOTLIB_AVAILABLE:
        print("[WARN] matplotlib not available, skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(6, 5))

    line_styles = {"baseline": "--", "disentangler": "-.", "improved": "-"}
    colors      = {"baseline": "gray", "disentangler": "black", "improved": "black"}

    for name, data in results.items():
        labels = data["labels"]
        scores = data["scores"]
        target_sc = scores[labels == 1]
        non_target_sc = scores[labels == 0]

        thresholds = np.unique(scores)
        fnr_arr = [np.mean(target_sc < t) * 100 for t in thresholds]
        fpr_arr = [np.mean(non_target_sc >= t) * 100 for t in thresholds]

        ls = line_styles.get(name, "-")
        c  = colors.get(name, "black")
        ax.plot(fpr_arr, fnr_arr, linestyle=ls, color=c,
                label=f"{name} (EER={data['eer']:.1f}%)")

    ax.set_xlabel("False Positive Rate (%)")
    ax.set_ylabel("False Negative Rate (%)")
    ax.set_title("DET Curve — Speaker Verification Systems")
    ax.legend(fontsize=9)
    ax.set_xlim([0, 60])
    ax.set_ylim([0, 60])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"DET curve saved: {save_path}")

def plot_score_distributions(results: dict, save_path: str):
    if not MATPLOTLIB_AVAILABLE:
        print("[WARN] matplotlib not available, skipping plot.")
        return

    systems = list(results.keys())
    fig, axes = plt.subplots(1, len(systems), figsize=(4 * len(systems), 4))
    if len(systems) == 1:
        axes = [axes]

    for ax, name in zip(axes, systems):
        data = results[name]
        target_sc = data["scores"][data["labels"] == 1]
        non_target_sc = data["scores"][data["labels"] == 0]
        ax.hist(non_target_sc, bins=50, density=True, alpha=0.6,
                color="gray", label="Non-target")
        ax.hist(target_sc, bins=50, density=True, alpha=0.6,
                color="black", label="Target")
        ax.set_title(f"{name}\nEER={data['eer']:.1f}%  minDCF={data['mindcf']:.3f}")
        ax.set_xlabel("Cosine score")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Score distributions saved: {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Run with synthetic demo data")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "plots"), exist_ok=True)

    if args.demo:
        results = generate_synthetic_results()
    else:
        print("Provide --demo flag or implement real scoring logic.")
        return

    print("\n" + "=" * 50)
    print(f"{'System':<20} {'EER (%)':>10} {'minDCF':>10}")
    print("-" * 50)
    for name, data in results.items():
        print(f"{name:<20} {data['eer']:>10.1f} {data['mindcf']:>10.3f}")
    print("=" * 50)

    json_path = os.path.join(args.out_dir, "eval_results.json")
    summary = {k: {"eer": v["eer"], "mindcf": v["mindcf"]} for k, v in results.items()}
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    txt_path = os.path.join(args.out_dir, "eval_results.txt")
    with open(txt_path, "w") as f:
        for name, data in results.items():
            f.write(f"{name}: EER={data['eer']:.1f}%  minDCF={data['mindcf']:.3f}\n")

    plot_det_curve(results, os.path.join(args.out_dir, "plots", "det_curve.png"))
    plot_score_distributions(results,
                             os.path.join(args.out_dir, "plots", "score_distributions.png"))

    print(f"\nResults saved to: {args.out_dir}/")

if __name__ == "__main__":
    main()
