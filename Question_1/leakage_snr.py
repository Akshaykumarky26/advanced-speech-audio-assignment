import numpy as np

def make_window(N: int, window: str) -> np.ndarray:
    n = np.arange(N)
    if window == "hamming":
        return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))
    elif window == "hanning":
        return 0.5 * (1.0 - np.cos(2 * np.pi * n / (N - 1)))
    else:               
        return np.ones(N)

def spectral_leakage(spectrum_power: np.ndarray, peak_bin: int, main_lobe_bins: int = 3) -> float:
    total_energy = np.sum(spectrum_power)
    lo = max(0, peak_bin - main_lobe_bins)
    hi = min(len(spectrum_power), peak_bin + main_lobe_bins + 1)
    main_lobe_energy = np.sum(spectrum_power[lo:hi])
    leakage_energy = total_energy - main_lobe_energy
    return leakage_energy / (total_energy + 1e-20)

def estimate_snr(spectrum_power: np.ndarray) -> float:
    sorted_p = np.sort(spectrum_power)
    n = len(sorted_p)
    noise_floor = np.mean(sorted_p[:max(1, n // 10)]) + 1e-20
    signal_peak = np.mean(sorted_p[-max(1, n // 10):]) + 1e-20
    return 10.0 * np.log10(signal_peak / noise_floor)

def main_lobe_width_db(magnitude: np.ndarray, peak_bin: int, db: float = -3.0) -> int:
    peak_val = magnitude[peak_bin]
    threshold = peak_val * 10.0 ** (db / 20.0)

    left = peak_bin
    while left > 0 and magnitude[left] >= threshold:
        left -= 1

    right = peak_bin
    while right < len(magnitude) - 1 and magnitude[right] >= threshold:
        right += 1

    return right - left

def peak_side_lobe_level(magnitude: np.ndarray, peak_bin: int, main_lobe_bins: int = 6) -> float:
    peak_val = magnitude[peak_bin] + 1e-20
    lo = max(0, peak_bin - main_lobe_bins)
    hi = min(len(magnitude), peak_bin + main_lobe_bins + 1)

    side = np.concatenate([magnitude[:lo], magnitude[hi:]])
    if len(side) == 0:
        return -np.inf

    psl = np.max(np.abs(side))
    return 20.0 * np.log10(psl / peak_val)

def analyse_windows(freq_hz: float = 440.0, sr: int = 16000,
                    n_fft: int = 512, duration_ms: float = 25.0) -> dict:
    N = int(round(duration_ms * sr / 1000))
    t = np.arange(N) / sr
    signal = np.sin(2.0 * np.pi * freq_hz * t)

    peak_bin = int(round(freq_hz * n_fft / sr))

    results = {}
    for win_name in ("rectangular", "hamming", "hanning"):
        w = make_window(N, win_name)
        windowed = signal * w

        spectrum = np.fft.rfft(windowed, n=n_fft)
        magnitude = np.abs(spectrum)
        power = magnitude ** 2

        results[win_name] = {
            "leakage":        round(spectral_leakage(power, peak_bin), 4),
            "snr_db":         round(estimate_snr(power), 1),
            "main_lobe_bins": main_lobe_width_db(magnitude, peak_bin),
            "psl_dbc":        round(peak_side_lobe_level(magnitude, peak_bin), 1),
        }

    return results

if __name__ == "__main__":
    import sys

    freq = float(sys.argv[1]) if len(sys.argv) > 1 else 440.0
    print(f"Spectral leakage analysis  |  tone = {freq} Hz")
    print("-" * 60)
    print(f"{'Window':<14} {'Leakage':>10} {'SNR(dB)':>10} {'ML Width':>10} {'PSL(dBc)':>10}")
    print("-" * 60)

    for name, m in analyse_windows(freq).items():
        print(f"{name:<14} {m['leakage']:>10.4f} {m['snr_db']:>10.1f} "
              f"{m['main_lobe_bins']:>10} {m['psl_dbc']:>10.1f}")
