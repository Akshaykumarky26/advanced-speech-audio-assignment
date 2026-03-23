import argparse
import json
import os
import math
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
    print("[WARN] PyTorch not available. Training disabled.")

if TORCH_AVAILABLE:

    class SEModule(nn.Module):
        def __init__(self, channels: int, bottleneck: int = 128):
            super().__init__()
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(channels, bottleneck),
                nn.ReLU(),
                nn.Linear(bottleneck, channels),
                nn.Sigmoid(),
            )

        def forward(self, x):
            return x * self.se(x).unsqueeze(-1)

    class TDNNBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, kernel: int, dilation: int = 1):
            super().__init__()
            pad = (kernel - 1) * dilation // 2
            self.conv = nn.Conv1d(in_ch, out_ch, kernel, dilation=dilation, padding=pad)
            self.bn = nn.BatchNorm1d(out_ch)
            self.act = nn.ReLU()
            self.se = SEModule(out_ch)

        def forward(self, x):
            return self.se(self.act(self.bn(self.conv(x))))

    class ECAPATDNNBackbone(nn.Module):
        def __init__(self, mel_dim: int = 80, emb_dim: int = 192,
                     channels: int = 512):
            super().__init__()
            self.frame1 = TDNNBlock(mel_dim, channels, kernel=5)
            self.frame2 = TDNNBlock(channels, channels, kernel=3, dilation=2)
            self.frame3 = TDNNBlock(channels, channels, kernel=3, dilation=3)

            self.attention = nn.Sequential(
                nn.Conv1d(channels * 3, 128, 1),
                nn.ReLU(),
                nn.Tanh(),
                nn.Conv1d(128, channels, 1),
                nn.Softmax(dim=2),
            )
            self.bn_pool = nn.BatchNorm1d(channels * 2)
            self.fc = nn.Linear(channels * 2, emb_dim)
            self.bn_emb = nn.BatchNorm1d(emb_dim)

        def forward(self, x):
                                
            h1 = self.frame1(x)
            h2 = self.frame2(h1)
            h3 = self.frame3(h2)
            cat = torch.cat([h1, h2, h3], dim=1)                
            w = self.attention(cat)                             
            mean = (h3 * w).sum(dim=2)
            std = (h3 ** 2 * w).sum(dim=2) - mean ** 2
            std = torch.sqrt(std.clamp(min=1e-7))
            stats = torch.cat([mean, std], dim=1)              
            e = self.bn_emb(self.fc(self.bn_pool(stats)))
            return F.normalize(e, dim=1)                            

    class GradientReversalFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, alpha):
            ctx.alpha = alpha
            return x.clone()

        @staticmethod
        def backward(ctx, grad_output):
            return -ctx.alpha * grad_output, None

    class GradientReversalLayer(nn.Module):
        def __init__(self, alpha: float = 1.0):
            super().__init__()
            self.alpha = alpha

        def forward(self, x):
            return GradientReversalFunction.apply(x, self.alpha)

    class DisentanglerAE(nn.Module):
        def __init__(self, emb_dim: int = 192, code_dim: int = 128,
                     use_grl: bool = True, grl_alpha: float = 1.0):
            super().__init__()
                     
            self.encoder = nn.Sequential(
                nn.Linear(emb_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                nn.Linear(256, code_dim), nn.BatchNorm1d(code_dim),
            )
                     
            self.decoder = nn.Sequential(
                nn.Linear(code_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
                nn.Linear(256, emb_dim),
            )
                                                                    
            self.use_grl = use_grl
            if use_grl:
                self.grl = GradientReversalLayer(grl_alpha)
                self.residual_classifier = nn.Linear(emb_dim, 256)                   

        def forward(self, e):
            c = F.normalize(self.encoder(e), dim=1)                
            e_hat = self.decoder(c)                                            
            r = e - e_hat                                                     
            return c, e_hat, r

        def adversarial_residual(self, r):
            if self.use_grl:
                r_rev = self.grl(r)
                return self.residual_classifier(r_rev)
            return None

    class AAMSoftmax(nn.Module):
        def __init__(self, in_features: int, n_classes: int,
                     scale: float = 30.0, margin: float = 0.2):
            super().__init__()
            self.scale = scale
            self.margin = margin
            self.weight = nn.Parameter(torch.FloatTensor(n_classes, in_features))
            nn.init.xavier_uniform_(self.weight)
            self.cos_m = math.cos(margin)
            self.sin_m = math.sin(margin)
            self.th = math.cos(math.pi - margin)
            self.mm = math.sin(math.pi - margin) * margin

        def forward(self, x, labels):
                                     
            cosine = F.linear(F.normalize(x), F.normalize(self.weight))
            sine = torch.sqrt(1.0 - cosine ** 2 + 1e-6)
            phi = cosine * self.cos_m - sine * self.sin_m
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

            one_hot = torch.zeros_like(cosine)
            one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
            output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
            return F.cross_entropy(self.scale * output, labels)

    class SpeakerRecognitionSystem(nn.Module):
        def __init__(self, n_speakers: int = 1000, emb_dim: int = 192,
                     code_dim: int = 128, use_disentangler: bool = True,
                     use_grl: bool = True):
            super().__init__()
            self.backbone = ECAPATDNNBackbone(emb_dim=emb_dim)
            self.use_disentangler = use_disentangler

            if use_disentangler:
                self.disentangler = DisentanglerAE(emb_dim, code_dim, use_grl)
                self.classifier = AAMSoftmax(code_dim, n_speakers)
            else:
                self.classifier = AAMSoftmax(emb_dim, n_speakers)

        def embed(self, mel):
            e = self.backbone(mel)
            if self.use_disentangler:
                c, _, _ = self.disentangler(e)
                return c
            return e

    def train_one_epoch(model, dataloader, optimiser,
                        lambda1: float = 1.0,
                        lambda2: float = 0.5,
                        lambda3: float = 0.3,
                        device: str = "cpu") -> dict:
        model.train()
        totals = {"loss_total": 0.0, "loss_sv": 0.0,
                  "loss_rec": 0.0, "loss_swap": 0.0, "loss_adv": 0.0}
        n_steps = 0

        for mel_a, mel_b, labels in dataloader:
            mel_a = mel_a.to(device)
            mel_b = mel_b.to(device)
            labels = labels.to(device)

            optimiser.zero_grad()

            e_a = model.backbone(mel_a)
            c_a, e_hat_a, r_a = model.disentangler(e_a)

            e_b = model.backbone(mel_b)
            c_b, e_hat_b, r_b = model.disentangler(e_b)

            loss_sv = model.classifier(c_a, labels) + model.classifier(c_b, labels)

            loss_rec = F.mse_loss(e_hat_a, e_a) + F.mse_loss(e_hat_b, e_b)

            e_swap_a = model.disentangler.decoder(c_a) + r_b
            e_swap_b = model.disentangler.decoder(c_b) + r_a
            c_swap_a, _, _ = model.disentangler(e_swap_a)
            c_swap_b, _, _ = model.disentangler(e_swap_b)
            loss_swap = F.mse_loss(c_swap_a, c_a.detach()) + F.mse_loss(c_swap_b, c_b.detach())

            if model.disentangler.use_grl:
                adv_logits_a = model.disentangler.adversarial_residual(r_a)
                adv_logits_b = model.disentangler.adversarial_residual(r_b)
                loss_adv = (F.cross_entropy(adv_logits_a, labels)
                            + F.cross_entropy(adv_logits_b, labels))
            else:
                loss_adv = torch.tensor(0.0, device=device)

            loss = (loss_sv
                    + lambda1 * loss_rec
                    + lambda2 * loss_swap
                    - lambda3 * loss_adv)                                     
                                                                                   
            loss.backward()
            optimiser.step()

            totals["loss_total"] += loss.item()
            totals["loss_sv"]    += loss_sv.item()
            totals["loss_rec"]   += loss_rec.item()
            totals["loss_swap"]  += loss_swap.item()
            totals["loss_adv"]   += loss_adv.item()
            n_steps += 1

        return {k: v / max(n_steps, 1) for k, v in totals.items()}

def main():
    parser = argparse.ArgumentParser(description="Train disentangled speaker system")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    if not TORCH_AVAILABLE:
        print("PyTorch is required for training.")
        return

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = SpeakerRecognitionSystem(
        n_speakers=cfg["model"]["n_speakers"],
        emb_dim=cfg["model"]["emb_dim"],
        code_dim=cfg["model"]["code_dim"],
        use_disentangler=cfg["model"]["use_disentangler"],
        use_grl=cfg["model"]["use_grl"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print("Training loop requires actual audio data. See configs/config.yaml for setup.")

if __name__ == "__main__":
    main()
