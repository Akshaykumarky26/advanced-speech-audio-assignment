import numpy as np
import wave

def load_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    dtype = {1: np.int8, 2: np.int16, 4: np.int32}[sampwidth]
    samples = np.frombuffer(raw, dtype=dtype).astype(np.float64)

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)                   

    max_val = 2 ** (8 * sampwidth - 1)
    samples /= max_val
    return samples, sr

def pre_emphasis(signal: np.ndarray, alpha: float = 0.97) -> np.ndarray:
    return np.append(signal[0], signal[1:] - alpha * signal[:-1])

def frame_signal(signal: np.ndarray, sr: int,
                 frame_ms: float = 25.0, shift_ms: float = 10.0) -> np.ndarray:
    frame_len = int(round(frame_ms * sr / 1000))
    frame_step = int(round(shift_ms * sr / 1000))
    n_frames = 1 + (len(signal) - frame_len) // frame_step

    indices = (np.tile(np.arange(frame_len), (n_frames, 1))
               + np.tile(np.arange(0, n_frames * frame_step, frame_step),
                         (frame_len, 1)).T)
    return signal[indices]

def window_frames(frames: np.ndarray, window: str = "hamming") -> np.ndarray:
    N = frames.shape[1]
    if window == "hamming":
        w = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(N) / (N - 1))
    elif window == "hanning":
        w = 0.5 * (1 - np.cos(2 * np.pi * np.arange(N) / (N - 1)))
    else:               
        w = np.ones(N)
    return frames * w

def hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def mel_filterbank(sr: int, n_fft: int = 512,
                   n_filters: int = 26,
                   f_min: float = 0.0, f_max: float = None) -> np.ndarray:
    if f_max is None:
        f_max = sr / 2.0

    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)

    mel_points = np.linspace(mel_min, mel_max, n_filters + 2)
    hz_points = mel_to_hz(mel_points)

    bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    H = np.zeros((n_filters, n_fft // 2 + 1))
    for m in range(1, n_filters + 1):
        f_m_minus = bin_points[m - 1]
        f_m       = bin_points[m]
        f_m_plus  = bin_points[m + 1]

        for k in range(f_m_minus, f_m):
            if f_m - f_m_minus > 0:
                H[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus - f_m > 0:
                H[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)

    return H

def dct(x: np.ndarray, n_cep: int = 13) -> np.ndarray:
    M = x.shape[-1]
    n = np.arange(n_cep)
    m = np.arange(M)
    dct_mat = np.cos(np.pi * np.outer(n, (m + 0.5)) / M)              
    return x @ dct_mat.T                

def lifter(mfcc: np.ndarray, L: int = 22) -> np.ndarray:
    n = np.arange(mfcc.shape[-1])
    lift_coef = 1.0 + (L / 2.0) * np.sin(np.pi * n / L)
    return mfcc * lift_coef

def delta_features(feat: np.ndarray, N: int = 2) -> np.ndarray:
    T, D = feat.shape
    denominator = 2.0 * sum(k ** 2 for k in range(1, N + 1))
    delta = np.zeros_like(feat)
    padded = np.pad(feat, ((N, N), (0, 0)), mode="edge")

    for t in range(T):
        num = sum(k * (padded[t + N + k] - padded[t + N - k]) for k in range(1, N + 1))
        delta[t] = num / denominator

    return delta

def extract_mfcc(path: str,
                 n_mfcc: int = 13,
                 n_filters: int = 26,
                 n_fft: int = 512,
                 frame_ms: float = 25.0,
                 shift_ms: float = 10.0,
                 window: str = "hamming",
                 alpha: float = 0.97,
                 L: int = 22) -> np.ndarray:
    signal, sr = load_wav(path)

    signal = pre_emphasis(signal, alpha)

    frames = frame_signal(signal, sr, frame_ms, shift_ms)

    frames = window_frames(frames, window)

    power = (1.0 / n_fft) * np.abs(np.fft.rfft(frames, n=n_fft)) ** 2                   

    H = mel_filterbank(sr, n_fft, n_filters)

    log_mel = np.log(power @ H.T + 1e-10)                  

    mfcc_coeff = dct(log_mel, n_mfcc)               

    mfcc_coeff = lifter(mfcc_coeff, L)

    d1 = delta_features(mfcc_coeff)
    d2 = delta_features(d1)

    return np.hstack([mfcc_coeff, d1, d2])                 

def compute_cepstrum(path: str,
                     n_fft: int = 512,
                     frame_ms: float = 25.0,
                     shift_ms: float = 10.0) -> np.ndarray:
    signal, sr = load_wav(path)
    signal = pre_emphasis(signal)
    frames = frame_signal(signal, sr, frame_ms, shift_ms)
    frames = window_frames(frames, "hamming")

    spectrum = np.fft.rfft(frames, n=n_fft)
    log_magnitude = np.log(np.abs(spectrum) + 1e-10)

    full_log = np.concatenate([log_magnitude,
                                np.flip(log_magnitude[:, 1:-1], axis=1)], axis=1)
    cepstrum = np.real(np.fft.ifft(full_log, n=n_fft))

    return cepstrum              

if __name__ == "__main__":
    import os, sys

    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    tone = (0.3 * np.sin(2 * np.pi * 440 * t) +
            0.1 * np.sin(2 * np.pi * 1320 * t)).astype(np.float32)

    test_wav = "/tmp/test_tone.wav"
    with wave.open(test_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        pcm = (tone * 32767).astype(np.int16)
        wf.writeframes(pcm.tobytes())

    feats = extract_mfcc(test_wav)
    print(f"MFCC shape: {feats.shape}")                     
    cep = compute_cepstrum(test_wav)
    print(f"Cepstrum shape: {cep.shape}")                    
    print("Self-test passed.")
