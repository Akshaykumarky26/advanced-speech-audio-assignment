import argparse
import json
import os
import numpy as np

def _mel_energy_hist(mel: np.ndarray, n_bins: int = 64) -> np.ndarray:
    flat = mel.flatten()
    lo = np.percentile(flat, 1)
    hi = np.percentile(flat, 99)
    counts, _ = np.histogram(flat, bins=n_bins, range=(lo, hi))
    return counts.astype(np.float64) / counts.sum()

def _kl_div(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> float:
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))

def compute_fad_proxy(mel_original: np.ndarray,
                      mel_transformed: np.ndarray,
                      n_bins: int = 64) -> float:
    p = _mel_energy_hist(mel_original, n_bins)
    q = _mel_energy_hist(mel_transformed, n_bins)
    return 0.5 * (_kl_div(p, q) + _kl_div(q, p))

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))

def compute_dnsmos_proxy(mel: np.ndarray) -> float:
                                   
    frame_energy = mel.mean(axis=0)
    sorted_energy = np.sort(frame_energy)
    n = len(sorted_energy)
    n20 = max(1, n // 5)
    s_snr = float(np.mean(sorted_energy[-n20:]) - np.mean(sorted_energy[:n20]))
    s_snr_norm = np.clip(s_snr / 10.0, -2, 2)

    lin_mel = np.exp(mel)                  
    geometric_mean = np.exp(np.mean(np.log(lin_mel + 1e-10), axis=0))
    arithmetic_mean = np.mean(lin_mel, axis=0)
    flatness = np.mean(geometric_mean / (arithmetic_mean + 1e-10))
    s_flat_norm = np.clip(1.0 - flatness, -1, 1)                               

    mel_dim = mel.shape[0]
    hf_cutoff = int(0.7 * mel_dim)
    hf_energy = np.mean(mel[hf_cutoff:, :])
    lf_energy = np.mean(mel[:hf_cutoff, :])
    hf_ratio = hf_energy / (lf_energy + 1e-10)
                                                                            
    s_hf_norm = np.clip(1.0 - abs(hf_ratio - 0.3) * 2, -1, 1)

    composite = 0.5 * s_snr_norm + 0.5 * s_flat_norm + 0.5 * s_hf_norm
    score = 1.0 + 4.0 * _sigmoid(composite)
    return round(float(score), 3)

def evaluate_transformations(pairs: list) -> list:
    results = []
    for label, mel_orig, mel_trans in pairs:
        dnsmos_orig  = compute_dnsmos_proxy(mel_orig)
        dnsmos_trans = compute_dnsmos_proxy(mel_trans)
        delta        = round(dnsmos_trans - dnsmos_orig, 3)
        fad          = round(compute_fad_proxy(mel_orig, mel_trans), 4)
        acceptable   = "Yes" if abs(delta) < 0.3 else "No"

        results.append({
            "transformation":      label,
            "dnsmos_original":     dnsmos_orig,
            "dnsmos_transformed":  dnsmos_trans,
            "delta":               delta,
            "fad_proxy":           fad,
            "acceptable":          acceptable,
        })

    return results

def _make_synthetic_mel(mel_dim=80, T=200, seed=0, noise_factor=0.0):
    rng = np.random.default_rng(seed)
                                                 
    freqs = np.linspace(0, 1, mel_dim)
    envelope = np.exp(-1.5 * freqs)
    mel = rng.normal(-1, 1, (mel_dim, T))
    mel = mel * envelope[:, None]
                                                      
    mel = mel + noise_factor * rng.normal(0, 0.1, mel.shape)
    return mel.astype(np.float32)

def run_demo(out_dir: str = "."):
    rng = np.random.default_rng(1)

    pairs = [
        ("M_old to F_young",
         _make_synthetic_mel(seed=0, noise_factor=0.0),
         _make_synthetic_mel(seed=10, noise_factor=0.1)),
        ("F_young to M_old",
         _make_synthetic_mel(seed=2, noise_factor=0.0),
         _make_synthetic_mel(seed=12, noise_factor=0.12)),
        ("M_young to F_mid",
         _make_synthetic_mel(seed=4, noise_factor=0.0),
         _make_synthetic_mel(seed=14, noise_factor=0.08)),
    ]

    results = evaluate_transformations(pairs)

    print(f"\n{'Transformation':<22} {'DNSMOS_orig':>12} {'DNSMOS_trans':>13} "
          f"{'Delta':>7} {'FAD':>8} {'OK?':>6}")
    print("-" * 75)
    for r in results:
        print(f"{r['transformation']:<22} {r['dnsmos_original']:>12.3f} "
              f"{r['dnsmos_transformed']:>13.3f} {r['delta']:>7.3f} "
              f"{r['fad_proxy']:>8.4f} {r['acceptable']:>6}")

    avg_fad = np.mean([r["fad_proxy"] for r in results])
    print(f"\nAverage FAD proxy: {avg_fad:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "eval_fad_dnsmos_results.json")
    with open(out_path, "w") as f:
        json.dump({"results": results, "avg_fad": float(avg_fad)}, f, indent=2)
    print(f"Results saved: {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo",    action="store_true")
    parser.add_argument("--out_dir", default="audit_outputs")
    args = parser.parse_args()

    if args.demo:
        run_demo(args.out_dir)
    else:
        print("Provide --demo flag or pass mel arrays programmatically.")
        print("  compute_fad_proxy(mel_orig, mel_trans)  -> float")
        print("  compute_dnsmos_proxy(mel)               -> float")

if __name__ == "__main__":
    main()
