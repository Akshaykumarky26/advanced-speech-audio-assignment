import argparse
import json
import os
import random
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

class FairnessLoss:

    GENDER_GROUPS = ["male", "female"]
    AGE_GROUPS    = ["young", "middle", "senior"]

    def __init__(self, lambda_fair: float = 0.5):
        self.lambda_fair = lambda_fair
                                        
        self.groups = [
            (g, a)
            for g in self.GENDER_GROUPS
            for a in self.AGE_GROUPS
        ]

    def compute(self, per_sample_losses: list,
                genders: list, ages: list) -> dict:
        n = len(per_sample_losses)
        L_ctc_mean = sum(per_sample_losses) / max(n, 1)

        group_losses = {}
        for gender, age in self.groups:
            group_ctc = [
                per_sample_losses[i]
                for i in range(n)
                if genders[i] == gender and ages[i] == age
            ]
            if group_ctc:
                group_losses[(gender, age)] = sum(group_ctc) / len(group_ctc)

        if len(group_losses) < 2:
            return {
                "L_total":    L_ctc_mean,
                "L_ctc_mean": L_ctc_mean,
                "L_fairness": 0.0,
                "group_losses": group_losses,
            }

        group_means = list(group_losses.values())
        mean_of_means = sum(group_means) / len(group_means)
        variance = sum((m - mean_of_means) ** 2 for m in group_means) / len(group_means)

        L_fairness = self.lambda_fair * variance
        L_total = L_ctc_mean + L_fairness

        return {
            "L_total":      L_total,
            "L_ctc_mean":   L_ctc_mean,
            "L_fairness":   L_fairness,
            "group_losses": {str(k): v for k, v in group_losses.items()},
        }

if TORCH_AVAILABLE:

    class SimpleCTCAsr(nn.Module):
        def __init__(self, mel_dim: int = 80, hidden_dim: int = 256,
                     vocab_size: int = 29):                                  
            super().__init__()
            self.encoder = nn.LSTM(mel_dim, hidden_dim,
                                   num_layers=3, bidirectional=True,
                                   batch_first=True, dropout=0.2)
            self.fc = nn.Linear(hidden_dim * 2, vocab_size)

        def forward(self, mel):
                                                                 
            x = mel.permute(0, 2, 1)
            h, _ = self.encoder(x)                         
            logits = self.fc(h)                         
            return F.log_softmax(logits, dim=-1).permute(1, 0, 2)                 

    class FairASRDataset(Dataset):
        GENDERS = ["male", "female", None]
        AGES    = ["young", "middle", "senior", None]

        def __init__(self, n_samples: int = 200, mel_dim: int = 80,
                     mel_frames: int = 64, max_target_len: int = 10,
                     missing_prob: float = 0.07, seed: int = 42):
            super().__init__()
            rng = np.random.default_rng(seed)
            random.seed(seed)

            gender_probs = [0.69, 0.22, 0.09]                      
            age_probs    = [0.15, 0.40, 0.30, 0.15]                               

            self.samples = []
            for i in range(n_samples):
                mel = rng.normal(0, 1, (mel_dim, mel_frames)).astype(np.float32)
                target_len = random.randint(3, max_target_len)
                targets = rng.integers(0, 26, target_len).tolist()

                g_idx = rng.choice(len(self.GENDERS), p=gender_probs)
                a_idx = rng.choice(len(self.AGES), p=age_probs)

                self.samples.append({
                    "mel": mel,
                    "targets": targets,
                    "gender": self.GENDERS[g_idx],
                    "age": self.AGES[a_idx],
                })

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            return self.samples[idx]

def train(model, dataset, epochs: int = 5, lambda_fair: float = 0.5,
          batch_size: int = 16, lr: float = 0.001, device: str = "cpu") -> list:
    import torch

    fairness_loss_fn = FairnessLoss(lambda_fair=lambda_fair)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    ctc_loss_fn = torch.nn.CTCLoss(blank=28, reduction="none", zero_infinity=True)

    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []
        batch = []

        for sample in dataset.samples:
            batch.append(sample)
            if len(batch) < batch_size and batch:
                pass              
            if len(batch) == batch_size or (sample == dataset.samples[-1] and batch):
                               
                mels = torch.tensor(
                    np.stack([s["mel"] for s in batch]), dtype=torch.float32
                ).to(device)
                genders = [s["gender"] for s in batch]
                ages    = [s["age"]    for s in batch]

                targets_list = [s["targets"] for s in batch]
                target_lengths = torch.tensor([len(t) for t in targets_list])
                targets_padded = torch.zeros(
                    len(batch), max(len(t) for t in targets_list), dtype=torch.long
                )
                for i, t in enumerate(targets_list):
                    targets_padded[i, :len(t)] = torch.tensor(t)
                targets_flat = targets_padded.flatten()[:target_lengths.sum()]

                optimizer.zero_grad()

                log_probs = model(mels)                  
                T_out = log_probs.shape[0]
                input_lengths = torch.full((len(batch),), T_out, dtype=torch.long)

                per_sample = []
                for i in range(len(batch)):
                    tgt = torch.tensor(targets_list[i], dtype=torch.long)
                    loss_i = ctc_loss_fn(
                        log_probs[:, i:i+1, :],
                        tgt,
                        torch.tensor([T_out]),
                        torch.tensor([len(targets_list[i])])
                    )
                    per_sample.append(float(loss_i.item()))

                loss_dict = fairness_loss_fn.compute(per_sample, genders, ages)

                loss_tensor = torch.tensor(loss_dict["L_total"],
                                           requires_grad=True)
                loss_tensor.backward()
                optimizer.step()

                epoch_losses.append(loss_dict)
                batch = []

        mean_total = np.mean([d["L_total"] for d in epoch_losses])
        mean_ctc   = np.mean([d["L_ctc_mean"] for d in epoch_losses])
        mean_fair  = np.mean([d["L_fairness"] for d in epoch_losses])
        print(f"Epoch {epoch:3d} | L_total={mean_total:.4f} | "
              f"L_ctc={mean_ctc:.4f} | L_fair={mean_fair:.4f}")
        history.append({"epoch": epoch, "L_total": mean_total,
                         "L_ctc": mean_ctc, "L_fair": mean_fair})

    return history

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo",        action="store_true")
    parser.add_argument("--epochs",      type=int, default=5)
    parser.add_argument("--lambda_fair", type=float, default=0.5)
    parser.add_argument("--batch_size",  type=int, default=16)
    args = parser.parse_args()

    if not TORCH_AVAILABLE:
        print("PyTorch required for model training.")
        print("Running fairness loss calculation demo (numpy only)...")

        fairness = FairnessLoss(lambda_fair=0.5)
        import random as _r
        per_sample_losses = [_r.uniform(0.5, 3.0) for _ in range(100)]
        genders = [_r.choice(["male", "female", None]) for _ in range(100)]
        ages    = [_r.choice(["young", "middle", "senior", None]) for _ in range(100)]
        result = fairness.compute(per_sample_losses, genders, ages)
        print(f"L_ctc_mean:  {result['L_ctc_mean']:.4f}")
        print(f"L_fairness:  {result['L_fairness']:.4f}")
        print(f"L_total:     {result['L_total']:.4f}")
        print("Group losses:")
        for g, v in result["group_losses"].items():
            print(f"  {g}: {v:.4f}")
        return

    device = "cpu"
    model = SimpleCTCAsr().to(device)
    dataset = FairASRDataset(n_samples=200)

    print(f"Fairness training demo  |  lambda_fair={args.lambda_fair}")
    history = train(model, dataset, args.epochs, args.lambda_fair,
                    args.batch_size, device=device)

    out_dir = "audit_outputs"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "fairness_training_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nHistory saved: {out_dir}/fairness_training_history.json")

if __name__ == "__main__":
    main()
