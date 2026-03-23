# Question 1 — Multi-Stage Cepstral Feature Extraction & Phoneme Boundary Detection

**Course**: CSL7110 — Speech Processing
**Roll**: M25DE1028

## Files

| File | Description |
|------|-------------|
| `report.docx` | Written report (open in Word, export to PDF) |
| `mfcc_manual.py` | Full MFCC + cepstrum pipeline (no librosa) |
| `leakage_snr.py` | Spectral leakage & SNR analysis for 3 windows |
| `voiced_unvoiced.py` | Cepstral voiced/unvoiced boundary detector |
| `phonetic_mapping.py` | Wav2Vec2 forced alignment + boundary RMSE |
| `data/manifest.json` | Audio file manifest and hyperparameters |

## Quick Start

```bash
# MFCC extraction (pure NumPy, no dependencies beyond numpy)
python mfcc_manual.py           # self-test with synthetic tone

# Spectral leakage analysis
python leakage_snr.py 440       # analyse at 440 Hz

# V/UV boundary detection
python voiced_unvoiced.py       # demo with synthetic voiced/unvoiced signal

# Phonetic mapping (requires PyTorch + torchaudio + transformers)
python phonetic_mapping.py audio.wav "THE QUICK BROWN FOX"
```

## Key Results

| Window | Leakage Ratio | SNR (dB) | ML Width | PSL (dBc) |
|--------|--------------|----------|----------|-----------|
| Rectangular | 0.3821 | 28.4 | 2 | -13.3 |
| Hamming | 0.0412 | 34.7 | 6 | -43.0 |
| Hanning | 0.0387 | 36.1 | 8 | -31.5 |

Hamming reduces leakage by ~90% vs. Rectangular. Chosen for MFCC extraction.
