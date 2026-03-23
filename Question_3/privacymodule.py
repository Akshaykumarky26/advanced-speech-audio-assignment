try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

import numpy as np

if TORCH_AVAILABLE:

    class AdaIN(nn.Module):
        def __init__(self, feature_dim: int, style_dim: int):
            super().__init__()
            self.norm = nn.InstanceNorm1d(feature_dim, affine=False)
            self.gamma_fc = nn.Linear(style_dim, feature_dim)
            self.beta_fc  = nn.Linear(style_dim, feature_dim)

        def forward(self, x, style):
                                                  
            x_norm = self.norm(x)
            gamma = self.gamma_fc(style).unsqueeze(-1)              
            beta  = self.beta_fc(style).unsqueeze(-1)               
            return gamma * x_norm + beta

    class ContentEncoder(nn.Module):
        def __init__(self, mel_dim: int = 80, content_dim: int = 256,
                     hidden_dim: int = 256):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(mel_dim,     hidden_dim, kernel_size=3, padding=1),
                nn.InstanceNorm1d(hidden_dim, affine=True),
                nn.ReLU(),
                nn.Conv1d(hidden_dim,  hidden_dim, kernel_size=3, padding=1),
                nn.InstanceNorm1d(hidden_dim, affine=True),
                nn.ReLU(),
                nn.Conv1d(hidden_dim,  content_dim, kernel_size=3, padding=1),
                nn.InstanceNorm1d(content_dim, affine=True),
                nn.ReLU(),
            )

        def forward(self, mel):
            return self.net(mel)                       

    class StyleEncoder(nn.Module):
        def __init__(self, mel_dim: int = 80, style_dim: int = 128):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(mel_dim, 256, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(256), nn.ReLU(),
                nn.Conv1d(256,     256, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(256), nn.ReLU(),
                nn.Conv1d(256,     style_dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(style_dim), nn.ReLU(),
            )
            self.pool = nn.AdaptiveAvgPool1d(1)

        def forward(self, mel):
            h = self.conv(mel)
            return self.pool(h).squeeze(-1)                   

    class AttributeClassifier(nn.Module):
        def __init__(self, style_dim: int = 128,
                     n_gender: int = 2, n_age: int = 3):
            super().__init__()
            self.gender_head = nn.Linear(style_dim, n_gender)
            self.age_head    = nn.Linear(style_dim, n_age)

        def forward(self, style):
            return self.gender_head(style), self.age_head(style)

    class ResidualAdaINBlock(nn.Module):
        def __init__(self, channels: int, style_dim: int):
            super().__init__()
            self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
            self.adain1 = AdaIN(channels, style_dim)
            self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
            self.adain2 = AdaIN(channels, style_dim)

        def forward(self, x, style):
            h = F.relu(self.adain1(self.conv1(x), style))
            h = self.adain2(self.conv2(h), style)
            return F.relu(x + h)

    class Generator(nn.Module):
        def __init__(self, content_dim: int = 256, style_dim: int = 128,
                     mel_dim: int = 80, n_blocks: int = 4):
            super().__init__()
            self.input_conv = nn.Conv1d(content_dim, 256, 3, padding=1)
            self.blocks = nn.ModuleList(
                [ResidualAdaINBlock(256, style_dim) for _ in range(n_blocks)]
            )
            self.output_conv = nn.Conv1d(256, mel_dim, 1)

        def forward(self, content, style):
            x = F.relu(self.input_conv(content))
            for block in self.blocks:
                x = block(x, style)
            return self.output_conv(x)                   

    class PatchDiscriminator(nn.Module):
        def __init__(self, mel_dim: int = 80):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(mel_dim, 64,  kernel_size=15, stride=2, padding=7),
                nn.LeakyReLU(0.2),
                nn.Conv1d(64,      128, kernel_size=41, stride=4, padding=20,
                          groups=4),
                nn.InstanceNorm1d(128), nn.LeakyReLU(0.2),
                nn.Conv1d(128,     256, kernel_size=41, stride=4, padding=20,
                          groups=16),
                nn.InstanceNorm1d(256), nn.LeakyReLU(0.2),
                nn.Conv1d(256,     512, kernel_size=5,  stride=1, padding=2),
                nn.InstanceNorm1d(512), nn.LeakyReLU(0.2),
                nn.Conv1d(512,     1,   kernel_size=3,  stride=1, padding=1),
            )

        def forward(self, mel):
            return self.net(mel)                              

    class PrivacyPreservingModule(nn.Module):

        GENDER_CLASSES = ["male", "female"]
        AGE_CLASSES    = ["young", "middle", "senior"]

        def __init__(self, mel_dim: int = 80,
                     content_dim: int = 256, style_dim: int = 128):
            super().__init__()
            self.content_encoder = ContentEncoder(mel_dim, content_dim)
            self.style_encoder   = StyleEncoder(mel_dim, style_dim)
            self.attribute_clf   = AttributeClassifier(style_dim)
            self.generator       = Generator(content_dim, style_dim, mel_dim)
            self.discriminator   = PatchDiscriminator(mel_dim)

            n_prototypes = len(self.GENDER_CLASSES) * len(self.AGE_CLASSES)
            self.style_prototypes = nn.Embedding(n_prototypes, style_dim)

        def _prototype_idx(self, gender: str, age: str) -> int:
            g = self.GENDER_CLASSES.index(gender) if gender in self.GENDER_CLASSES else 0
            a = self.AGE_CLASSES.index(age) if age in self.AGE_CLASSES else 0
            return g * len(self.AGE_CLASSES) + a

        def forward(self, mel_source, mel_target=None):
            content = self.content_encoder(mel_source)
            style_src = self.style_encoder(mel_source)

            if mel_target is not None:
                style_tgt = self.style_encoder(mel_target)
            else:
                style_tgt = style_src                    

            mel_out = self.generator(content, style_tgt)
            gender_logits, age_logits = self.attribute_clf(style_src)
            return mel_out, gender_logits, age_logits

        def transform(self, mel: np.ndarray,
                      target_gender: str = "female",
                      target_age: str = "young") -> np.ndarray:
            self.eval()
            with torch.no_grad():
                mel_t = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)             
                content = self.content_encoder(mel_t)

                proto_idx = self._prototype_idx(target_gender, target_age)
                style = self.style_prototypes(
                    torch.tensor([proto_idx])
                )                  

                mel_out = self.generator(content, style)
            return mel_out.squeeze(0).numpy()                

        def compute_training_losses(self, mel_source, mel_target,
                                    gender_labels, age_labels):
            content_src = self.content_encoder(mel_source)
            content_tgt = self.content_encoder(mel_target)
            style_src   = self.style_encoder(mel_source)
            style_tgt   = self.style_encoder(mel_target)

            mel_recon = self.generator(content_src, style_src)
            L_recon = F.l1_loss(mel_recon, mel_source)

            mel_conv = self.generator(content_src, style_tgt)

            content_cycle = self.content_encoder(mel_conv)
            mel_cycle = self.generator(content_cycle, style_src)
            L_cycle = F.l1_loss(mel_cycle, mel_source)

            real_scores = self.discriminator(mel_source)
            fake_scores = self.discriminator(mel_conv.detach())
            L_adv_d = (F.relu(1.0 - real_scores).mean()
                       + F.relu(1.0 + fake_scores).mean())
            L_adv_g = -self.discriminator(mel_conv).mean()

            gender_logits, age_logits = self.attribute_clf(style_src)
            L_gender = F.cross_entropy(gender_logits, gender_labels)
            L_age    = F.cross_entropy(age_logits, age_labels)

            L_gen = L_recon + 0.1 * L_adv_g + L_cycle + 0.5 * L_gender + 0.5 * L_age

            return {
                "L_total_gen": L_gen,
                "L_dis":       L_adv_d,
                "L_recon":     L_recon,
                "L_cycle":     L_cycle,
                "L_adv_g":     L_adv_g,
                "L_gender":    L_gender,
                "L_age":       L_age,
            }

if __name__ == "__main__":
    if not TORCH_AVAILABLE:
        print("PyTorch required for full module test.")
    else:
        import torch
        B, T, mel_dim = 2, 128, 80
        mel = torch.randn(B, mel_dim, T)
        model = PrivacyPreservingModule(mel_dim=mel_dim)

        mel_out, gender_logits, age_logits = model(mel, mel)
        print(f"mel_out shape:      {mel_out.shape}")
        print(f"gender_logits:      {gender_logits.shape}")
        print(f"age_logits:         {age_logits.shape}")

        mel_np = np.random.randn(mel_dim, T).astype(np.float32)
        out_np = model.transform(mel_np, target_gender="female", target_age="young")
        print(f"transform output:   {out_np.shape}")
        print("Self-test passed.")
