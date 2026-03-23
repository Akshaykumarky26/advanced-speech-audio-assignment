# Question 2 — Paper Implementation: Disentangled Speaker Recognition

**Course**: CSL7110 — Speech Processing
**Roll**: M25DE1028

## Files

| File | Description |
|------|-------------|
| `report.docx` | Written report (review + implementation + proposed improvement) |
| `train.py` | Full training script (ECAPATDNNBackbone + DisentanglerAE + GRL) |
| `eval.py` | EER / minDCF evaluation + DET curve + score distribution plots |
| `configs/config.yaml` | All hyperparameters |
| `results/eval_results.json` | Evaluation metrics |
| `results/plots/det_curve.png` | DET curve |
| `results/plots/score_distributions.png` | Score distributions |

## Quick Start

```bash
python eval.py --demo --out_dir results

python train.py --config configs/config.yaml
```

## Architecture

```
ECAPATDNNBackbone (192-d)
    ↓ e
DisentanglerAE
    ↓ c (128-d, L2-norm)    r = e - decoder(c)
AAMSoftmax(c)     GRL → SpeakerClassifier(r)
```

## Results (demo evaluation, n=4000 trials)

| System | EER (%) | minDCF |
|--------|---------|--------|
| Baseline | ~31 | ~0.98 |
| Disentangler | ~15 | ~0.89 |
| + GRL (proposed) | ~6 | ~0.55 |

## Proposed Improvement

Added Gradient Reversal Layer (GRL) before a speaker classifier applied to
the residual r. This forces r to be speaker-uninformative, tightening
disentanglement. Loss:

```
L = L_sv(c) + λ1·L_rec + λ2·L_swap - λ3·L_sv(r)
```
