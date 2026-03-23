import numpy as np

def _pre_emphasis(signal, alpha=0.97):
    return np.append(signal[0], signal[1:] - alpha * signal[:-1])

def _frame(signal, sr, frame_ms=25.0, shift_ms=10.0):
    frame_len = int(round(frame_ms * sr / 1000))
    frame_step = int(round(shift_ms * sr / 1000))
    n_frames = 1 + (len(signal) - frame_len) // frame_step
    indices = (np.tile(np.arange(frame_len), (n_frames, 1))
               + np.tile(np.arange(0, n_frames * frame_step, frame_step),
                         (frame_len, 1)).T)
    return signal[indices]

def _hamming(N):
    n = np.arange(N)
    return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))

def _real_cepstrum(frame: np.ndarray, n_fft: int = 512) -> np.ndarray:
    spectrum = np.fft.rfft(frame, n=n_fft)
    log_mag = np.log(np.abs(spectrum) + 1e-10)
                                       
    sym = np.concatenate([log_mag, np.flip(log_mag[1:-1])])
    return np.real(np.fft.ifft(sym, n=n_fft))

def voiced_unvoiced_decision(frame: np.ndarray,
                             sr: int = 16000,
                             theta: float = 0.35,
                             f_min: float = 50.0,
                             f_max: float = 500.0,
                             n_fft: int = 512) -> str:
    w = _hamming(len(frame))
    cep = _real_cepstrum(frame * w, n_fft)

    q_lo = max(1, int(sr / f_max))
    q_hi = min(n_fft // 2, int(sr / f_min))

    if q_hi <= q_lo:
        return "unvoiced"

    low_q_energy = np.mean(np.abs(cep[1:q_lo])) + 1e-10
    high_q_peak = np.max(np.abs(cep[q_lo:q_hi]))
    normalised_peak = high_q_peak / low_q_energy

    return "voiced" if normalised_peak > theta else "unvoiced"

def detect_boundaries(signal: np.ndarray,
                      sr: int = 16000,
                      frame_ms: float = 25.0,
                      shift_ms: float = 10.0,
                      theta: float = 0.35) -> list:
    signal = _pre_emphasis(signal)
    frames = _frame(signal, sr, frame_ms, shift_ms)
    shift = shift_ms / 1000.0

    labels = []
    for i, frame in enumerate(frames):
        label = voiced_unvoiced_decision(frame, sr, theta)
        time_s = i * shift + (frame_ms / 2000.0)                   
        labels.append((i, round(time_s, 4), label))

    return labels

def boundary_times(labels: list) -> list:
    transitions = []
    for i in range(1, len(labels)):
        prev_label = labels[i - 1][2]
        curr_label = labels[i][2]
        if prev_label != curr_label:
            t = labels[i][1]
            direction = "V->U" if prev_label == "voiced" else "U->V"
            transitions.append((t, direction))
    return transitions

def cepstral_liftering(cepstrum: np.ndarray,
                       cutoff_ms: float = 1.5,
                       sr: int = 16000,
                       mode: str = "low") -> np.ndarray:
    n_fft = cepstrum.shape[-1]
    cutoff_bin = int(round(cutoff_ms * sr / 1000))

    lifter_mask = np.zeros(n_fft)
    if mode == "low":
        lifter_mask[:cutoff_bin] = 1.0
        lifter_mask[-cutoff_bin:] = 1.0                             
    else:        
        lifter_mask[cutoff_bin:n_fft - cutoff_bin] = 1.0

    return cepstrum * lifter_mask

if __name__ == "__main__":
    import sys, wave

    if len(sys.argv) < 2:
                                                        
        sr = 16000
        t = np.linspace(0, 2.0, 2 * sr, endpoint=False)
        voiced_seg = 0.3 * np.sin(2 * np.pi * 120 * t[:sr])                                
        unvoiced_seg = 0.1 * np.random.randn(sr)                                               
        signal = np.concatenate([voiced_seg, unvoiced_seg])
    else:
        import importlib, sys as _sys
                  
        with wave.open(sys.argv[1], "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        signal = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0

    labels = detect_boundaries(signal, sr)
    transitions = boundary_times(labels)

    n_voiced = sum(1 for _, _, l in labels if l == "voiced")
    n_unvoiced = len(labels) - n_voiced
    print(f"Total frames : {len(labels)}")
    print(f"Voiced       : {n_voiced}  ({100*n_voiced/len(labels):.1f}%)")
    print(f"Unvoiced     : {n_unvoiced} ({100*n_unvoiced/len(labels):.1f}%)")
    print(f"\nTransition boundaries ({len(transitions)}):")
    for t, d in transitions[:10]:
        print(f"  {t:.3f} s  {d}")
    if len(transitions) > 10:
        print(f"  ... ({len(transitions) - 10} more)")
