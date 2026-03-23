# Question 3 — Ethical Auditing & Documentation Debt Mitigation

**Course**: CSL7110 — Speech Processing
**Roll**: M25DE1028

## Files

| File | Description |
|------|-------------|
| `report.docx` | Written report |
| `audit.py` | Bias audit: entropy, M:F ratio, documentation debt |
| `privacymodule.py` | AdaIN-based voice attribute transformation |
| `pp_demo.py` | Privacy module demonstration |
| `train_fair.py` | Fairness-aware CTC ASR training |
| `evaluation_scripts/eval_fad_dnsmos.py` | FAD proxy + DNSMOS proxy |
| `audit_outputs/` | Audit results, plots, evaluation JSON |
| `examples/README_examples.md` | Detailed usage examples |

## Quick Start

```bash
# Bias audit
python audit.py --n_samples 5000 --out_dir audit_outputs

# Privacy module demo
python pp_demo.py

# Fairness training (numpy-only demo, no GPU required)
python train_fair.py --demo

# Quality evaluation
python evaluation_scripts/eval_fad_dnsmos.py --demo --out_dir audit_outputs
```

## Audit Results (Mozilla Common Voice English v13)

| Metric | Value | Status |
|--------|-------|--------|
| M:F ratio | 3.15 | FAIL |
| Gender entropy | 0.60 | FAIL |
| Age entropy | 0.86 | PASS |
| Documentation debt | 7.1% | FAIL |

## Fairness Loss

```python
L_total = L_ctc_mean + 0.5 * Var_{g in G}[L_ctc(g)]
```

Groups G = {male, female} × {young, middle, senior} = 6 demographic groups.
