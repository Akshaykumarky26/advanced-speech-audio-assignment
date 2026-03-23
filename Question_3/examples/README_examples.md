# Q3 Examples — Ethical Auditing & Privacy-Preserving Speech Processing

## Quick Start

### 1. Run the Bias Audit

```bash
cd Question_3
python audit.py --n_samples 5000 --out_dir audit_outputs
```

This generates:
- `audit_outputs/audit_summary.json` — structured audit report
- `audit_outputs/audit_bias_plots.png` — bar charts for gender, age, accent

Key metrics checked:
| Metric | Threshold | Implication |
|--------|-----------|-------------|
| M:F ratio | ≤ 1.5 | Gender balance |
| Gender entropy | ≥ 0.85 | Even gender representation |
| Age entropy | ≥ 0.85 | Covers all age groups |
| Accent entropy | ≥ 0.85 | Multi-accent coverage |
| Missing labels | ≤ 5% | Documentation quality |

---

### 2. Privacy-Preserving Transformation Demo

```bash
python pp_demo.py
```

Demonstrates attribute transformation (gender/age) while preserving phoneme
content, using the PrivacyPreservingModule with AdaIN-based generation.

---

### 3. Fairness Loss Demo (NumPy — no GPU needed)

```bash
python train_fair.py --demo
```

Or with full PyTorch training:
```bash
python train_fair.py --epochs 5 --lambda_fair 0.5
```

The fairness loss minimises the variance of CTC losses across demographic
groups:
```
L_total = L_ctc_mean + 0.5 * Var_{g in G}[L_ctc(g)]
```

---

### 4. FAD / DNSMOS Evaluation

```bash
python evaluation_scripts/eval_fad_dnsmos.py --demo --out_dir audit_outputs
```

Outputs per-transformation quality assessment:
- **FAD proxy**: symmetric KL divergence of Mel distributions (lower = better)
- **DNSMOS proxy**: composite quality score [1-5] (delta < 0.3 = acceptable)

---

## API Usage

```python
# Audit
from audit import generate_synthetic_metadata, run_audit
records = generate_synthetic_metadata(5000)
report = run_audit(records)
print(report["metrics"])

# Privacy module
from privacymodule import PrivacyPreservingModule
import numpy as np
model = PrivacyPreservingModule()
mel = np.random.randn(80, 200).astype(np.float32)
transformed = model.transform(mel, target_gender="female", target_age="young")

# Fairness loss
from train_fair import FairnessLoss
fl = FairnessLoss(lambda_fair=0.5)
result = fl.compute([1.2, 0.8, 1.5, ...], ["male","female",...], ["young","middle",...])
print(result["L_total"])

# FAD / DNSMOS
from evaluation_scripts.eval_fad_dnsmos import compute_fad_proxy, compute_dnsmos_proxy
fad = compute_fad_proxy(mel_original, mel_transformed)
score = compute_dnsmos_proxy(mel)
```

---

## File Structure

```
Question_3/
├── audit.py               — Dataset bias audit
├── privacymodule.py       — Voice attribute transformation (AdaIN GAN)
├── pp_demo.py             — Demo script for privacy module
├── train_fair.py          — Fairness-aware ASR training
├── evaluation_scripts/
│   └── eval_fad_dnsmos.py — FAD proxy + DNSMOS proxy metrics
├── audit_outputs/
│   ├── audit_summary.json
│   ├── audit_bias_plots.png
│   └── eval_fad_dnsmos_results.json
├── examples/
│   └── README_examples.md  ← you are here
└── report.docx
```
