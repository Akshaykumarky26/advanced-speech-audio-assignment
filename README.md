# Speech Processing Assignment 1

This repository contains the implementation and analysis for three speech and audio AI tasks covering manual cepstral feature extraction, speaker recognition paper reproduction, and ethical auditing in speech systems. The assignment uses Python, PyTorch, and Hugging Face tools, and is organized question-wise for clarity and reproducibility. :contentReference[oaicite:0]{index=0}

---

## Assignment Overview

The assignment is divided into three major parts:

### Question 1: Multi-Stage Cepstral Feature Extraction & Phoneme Boundary Detection
In this part, a manual speech feature extraction pipeline is implemented without relying on high-level MFCC utilities. The workflow includes pre-emphasis, windowing, FFT, Mel filterbank processing, log compression, and DCT. It also includes spectral leakage and SNR comparison across different window functions, voiced/unvoiced segmentation using cepstral analysis, and phonetic boundary comparison with a pretrained Hugging Face model using RMSE. :contentReference[oaicite:1]{index=1}

### Question 2: Paper Implementation
This section focuses on the paper *Disentangled Representation Learning for Environment-agnostic Speaker Recognition*. It includes a technical review of the paper, an implementation or reduced reproduction of the proposed method, comparison with a suitable baseline speaker recognition system, result reporting with metrics and plots, and one justified improvement over the original approach. :contentReference[oaicite:2]{index=2} :contentReference[oaicite:3]{index=3}

### Question 3: Ethical Auditing & Documentation Debt Mitigation
This part performs an ethical audit on a public audio dataset to identify representation bias and documentation debt. It also includes a privacy-preserving voice transformation module, a fairness-aware loss added to a speech model training loop, and validation using audio quality or proxy evaluation methods to ensure that the transformed speech remains acceptable and useful. :contentReference[oaicite:4]{index=4}

---

## Repository Structure

```bash
.
├── q1/
│   ├── mfcc_manual.py
│   ├── leakage_snr.py
│   ├── voiced_unvoiced.py
│   ├── phonetic_mapping.py
│   ├── q1_report.pdf
│   └── data/
│
├── q2/
│   ├── review.pdf
│   ├── train.py
│   ├── eval.py
│   ├── configs/
│   ├── results/
│   └── q2_readme.md
│
├── q3/
│   ├── audit.py
│   ├── privacymodule.py
│   ├── pp_demo.py
│   ├── train_fair.py
│   ├── evaluation_scripts/
│   ├── examples/
│   ├── audit_plots.pdf
│   └── q3_report.pdf
│
├── requirements.txt
└── README.md
