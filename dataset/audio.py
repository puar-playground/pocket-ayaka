import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 24000
FRAME_SIZE = 1920  # samples per latent frame (80 ms)
LEAD, TRAIL = 0.06, 0.20  # seconds kept before the first and after the last audible 10 ms


def load_audio(path):
    """Mono 24 kHz float32 audio with the silence at both ends cut, padded to a whole number of latent frames."""
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(1)

    # audible = within 40 dB of the loudest 10 ms
    hop = sample_rate // 100
    num_hops = len(audio) // hop
    energy = 20 * np.log10(np.sqrt((audio[: num_hops * hop].reshape(num_hops, hop) ** 2).mean(1)) + 1e-7)
    audible = np.where(energy > energy.max() - 40)[0]
    start = max(int((audible[0] / 100 - LEAD) * sample_rate), 0)
    end = int(((audible[-1] + 1) / 100 + TRAIL) * sample_rate)
    audio = audio[start:end]

    if sample_rate != SAMPLE_RATE:
        g = np.gcd(sample_rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, sample_rate // g).astype(np.float32)
    return np.pad(audio, (0, -len(audio) % FRAME_SIZE))
