import numpy as np
import os

def synthesise_source(mel_dim: int = 80, duration_frames: int = 200,
                      seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
                                             
    freqs = np.linspace(0, 1, mel_dim)
    envelope = np.exp(-2 * freqs)                         

    mel = rng.normal(0, 1, (mel_dim, duration_frames))
    mel = mel * envelope[:, None]
    return mel.astype(np.float32)

def run_demo():
    print("Privacy-Preserving Module Demo")
    print("=" * 45)

    mel_source = synthesise_source(mel_dim=80, duration_frames=200)
    print(f"Source mel shape: {mel_source.shape}")

    try:
        from privacymodule import PrivacyPreservingModule
        model = PrivacyPreservingModule(mel_dim=80)

        transformations = [
            ("M_old to F_young",  "female", "young"),
            ("F_young to M_old",  "female", "senior"),
            ("M_young to F_mid",  "female", "middle"),
        ]

        for label, tgt_gender, tgt_age in transformations:
            mel_out = model.transform(mel_source, tgt_gender, tgt_age)
            mse = float(np.mean((mel_out - mel_source) ** 2))
            cos_sim = float(np.dot(mel_source.flatten(), mel_out.flatten()) /
                            (np.linalg.norm(mel_source) * np.linalg.norm(mel_out) + 1e-8))
            print(f"\n  {label}:")
            print(f"    MSE (source vs transformed): {mse:.4f}")
            print(f"    Cosine similarity:           {cos_sim:.4f}")

    except Exception as e:
        print(f"\n[NOTE] Full model requires PyTorch: {e}")
        print("Showing numpy-only quality metrics on synthetic data:")

        mel_source = synthesise_source(mel_dim=80, duration_frames=200, seed=1)
        mel_target = synthesise_source(mel_dim=80, duration_frames=200, seed=99)
        mse = float(np.mean((mel_target - mel_source) ** 2))
        print(f"  MSE (random): {mse:.4f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        mel_t = synthesise_source(mel_dim=80, duration_frames=200, seed=99)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].imshow(mel_source, aspect="auto", origin="lower", cmap="gray")
        axes[0].set_title("Source (Male/Young)")
        axes[0].set_xlabel("Frame")
        axes[0].set_ylabel("Mel bin")

        axes[1].imshow(mel_t, aspect="auto", origin="lower", cmap="gray")
        axes[1].set_title("Target Style Reference (Female/Young)")
        axes[1].set_xlabel("Frame")

        plt.suptitle("Mel Spectrogram — Privacy Transformation Demo", fontsize=12)
        plt.tight_layout()

        out_path = "audit_outputs/pp_demo_mel.png"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"\nDemo plot saved: {out_path}")

    except ImportError:
        print("[NOTE] Install matplotlib for visualisation.")

if __name__ == "__main__":
    run_demo()
