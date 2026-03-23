import numpy as np

VOICED_PHONES = {
    "AH", "AE", "AA", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY",
    "OW", "OY", "UH", "UW",           
    "B", "D", "G", "V", "Z", "ZH", "DH", "JH",                           
    "M", "N", "NG", "L", "R", "W", "Y",                               
}

UNVOICED_PHONES = {
    "P", "T", "K", "F", "S", "SH", "TH", "CH", "HH",                       
}

def phone_voicing(phone: str) -> str:
    base = phone.rstrip("012")                        
    if base in ("SIL", "SP", "<s>", "</s>", "|"):
        return "sil"
    if base in VOICED_PHONES:
        return "voiced"
    return "unvoiced"

def get_wav2vec2_emissions(wav_path: str):
    try:
        import torch
        import torchaudio
        from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
    except ImportError:
        raise ImportError(
            "Install with: pip install torch torchaudio transformers --break-system-packages"
        )

    MODEL_ID = "facebook/wav2vec2-base-960h"
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)
    model.eval()

    waveform, sr = torchaudio.load(wav_path)
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(sr, 16000)
        waveform = resampler(waveform)
        sr = 16000
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    inputs = processor(waveform.squeeze().numpy(), sampling_rate=sr, return_tensors="pt",
                       padding=True)
    with torch.no_grad():
        logits = model(inputs.input_values).logits             

    emissions = torch.log_softmax(logits[0], dim=-1).numpy()
    vocab = list(processor.tokenizer.get_vocab().keys())
    return emissions, vocab, sr

def ctc_greedy_decode(emissions: np.ndarray, vocab: list) -> str:
    blank_idx = vocab.index("<pad>") if "<pad>" in vocab else 0
    token_ids = np.argmax(emissions, axis=-1)

    prev = -1
    decoded = []
    for tid in token_ids:
        if tid != blank_idx and tid != prev:
            decoded.append(vocab[tid])
        prev = tid

    return " ".join(decoded)

def ctc_forced_alignment(emissions: np.ndarray,
                         vocab: list,
                         transcript: str) -> list:
    try:
        import torch
        import torchaudio

        blank_idx = vocab.index("<pad>") if "<pad>" in vocab else 0
        tokens = [vocab.index(c) if c in vocab else blank_idx
                  for c in transcript.upper().replace(" ", "|")]

        emissions_t = torch.tensor(emissions).unsqueeze(0)
        token_ids_t = torch.tensor(tokens).unsqueeze(0)
        input_lengths = torch.tensor([emissions.shape[0]])
        target_lengths = torch.tensor([len(tokens)])

        result = torchaudio.functional.forced_align(
            emissions_t, token_ids_t, input_lengths, target_lengths,
            blank=blank_idx
        )
        token_spans = result[0]                             

        aligned = []
        for span, tok in zip(token_spans, tokens):
            aligned.append({
                "token": vocab[tok],
                "start_frame": int(span.start),
                "end_frame": int(span.end),
            })
        return aligned

    except Exception:
                                            
        tokens = transcript.upper().split()
        if not tokens:
            return []
        T = emissions.shape[0]
        step = T / len(tokens)
        aligned = []
        for i, tok in enumerate(tokens):
            aligned.append({
                "token": tok,
                "start_frame": int(i * step),
                "end_frame": int((i + 1) * step) - 1,
            })
        return aligned

def compute_boundary_rmse(aligned_segs: list,
                          manual_labels: list,
                          sr: int = 16000,
                          shift_ms: float = 10.0,
                          emission_stride_ms: float = 20.0) -> float:
                                               
    manual_transitions = []
    for i in range(1, len(manual_labels)):
        if manual_labels[i][2] != manual_labels[i - 1][2]:
            manual_transitions.append(manual_labels[i][1])

    align_transitions = []
    for seg in aligned_segs[1:]:                                     
        t = seg["start_frame"] * emission_stride_ms / 1000.0
        align_transitions.append(t)

    if not manual_transitions or not align_transitions:
        return float("nan")

    squared_errors = []
    for mt in manual_transitions:
        diffs = [abs(mt - at) for at in align_transitions]
        closest_ms = min(diffs) * 1000.0
        squared_errors.append(closest_ms ** 2)

    return float(np.sqrt(np.mean(squared_errors)))

if __name__ == "__main__":
    import sys, os

    if len(sys.argv) < 2:
        print("Usage: python phonetic_mapping.py <audio.wav> [transcript]")
        print("\nRunning demo with synthetic signal...")

        import wave
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        tone = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
        test_wav = "/tmp/demo_phoneme.wav"
        with wave.open(test_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes((tone * 32767).astype(np.int16).tobytes())

        wav_path = test_wav
        transcript = "HELLO WORLD"
    else:
        wav_path = sys.argv[1]
        transcript = sys.argv[2] if len(sys.argv) > 2 else None

    print(f"File: {wav_path}")

    emissions, vocab, sr = get_wav2vec2_emissions(wav_path)
    print(f"Emissions shape: {emissions.shape}")

    if transcript is None:
        transcript = ctc_greedy_decode(emissions, vocab)
        print(f"Decoded transcript: {transcript}")
    else:
        print(f"Using transcript: {transcript}")

    aligned = ctc_forced_alignment(emissions, vocab, transcript)
    print(f"\nAligned segments ({len(aligned)}):")
    for seg in aligned[:10]:
        print(f"  {seg['token']:8s}  frames {seg['start_frame']:4d}-{seg['end_frame']:4d}")

    from voiced_unvoiced import detect_boundaries
    import wave as _wave
    with _wave.open(wav_path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    signal = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    manual = detect_boundaries(signal, sr)

    rmse = compute_boundary_rmse(aligned, manual, sr)
    print(f"\nBoundary RMSE: {rmse:.1f} ms")
