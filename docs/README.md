# Model details
The diagrams below are cartoon versions (`cartoon/*.jpg`) of the plain `.jpg` diagrams in this folder, whose
`.drawio` sources are here too (open them with [draw.io](https://app.diagrams.net)). The example text in all of them is `My GPU ran for 3.5 hours，好慢！`.

## 1. Audio: the Mimi codec
![codec](cartoon/codec.jpg)

* Audio is mono at 24 kHz. The codec turns it into latents of 32 numbers per frame at 12.5 Hz
  (one frame = 80 ms = 1920 samples).
* Encode (`mimi.encode_to_latent`, only used by `prepare_data.py`): waveform `[B, 1, N]` → latents `[B, T, 32]`,
  `T = N / 1920`.
* Decode (`model.mimi.decode_latents`): latents `[T, 32]` → waveform `[1920·T]`.
* The flow model works on normalized latents `(z − mean) / std` (per dimension, stored in `flow_lm`).

## 2. Text
![text](cartoon/text.jpg)

* `text.normalize`: numbers and symbols become words, abbreviations are spelled, marks become `, . ? !`.
* `text.encode`: each Hanzi becomes one tone-numbered syllable token (ids 4000–5506); English words and marks go
  through the English sentencepiece model of Pocket TTS (ids 0–3999). Id 5507 is padding.
* The whole text is given at once as a prefix; only the audio is generated autoregressively.

## 3. The AR transformer and its sequence
![AR transformer](cartoon/ar_transformer.jpg)

| positions | content | color |
|---|---|---|
| 0 | `text_start`, a learned vector | purple |
| 1 … L | the text embeddings | green (prefix) |
| L + 1 | `input_projection(audio_start)`: a learned 32-dim start latent, projected 32 → 512 | orange (generation region) |
| L + 1 + t | `input_projection(z_t)`: the latent of frame t, projected 32 → 512 | orange (generation region) |

* There is no reference audio and no speaker prompt. The prefix is run once and kept in the KV cache.
* The output at the position of frame t → `output_norm` + `head_projection` (512 → 64) → `h [B, 64]`, which predicts
  frame t + 1. Outputs at prefix positions are not used.
* The eos head (64 → 1) stops generation when its logit is above −1.
* Autoregression: each new 32-dim latent goes through `input_projection` (32 → 512) and is appended as the next
  position.

## 4. The drift head
![drift head](cartoon/drift_head.jpg)

`nn/drift_head.py`, class `DriftHead`, built as `self.drift_head` in `model/flow_lm.py`. It maps noise
`ε [B, 32] ~ N(0, 0.3)` and the condition `h [B, 64]` to a normalized latent `[B, 32]` in one step.

## 5. Training
![training](cartoon/training.jpg)

## 6. Parameters
| part | parameters | used for |
|---|---|---|
| AR transformer | 12.60M | synthesis |
| text embedding | 2.82M | synthesis |
| drift head, projections, eos head | 0.89M | synthesis |
| Mimi decoder | 2.62M | synthesis |
| **total for synthesis** | **18.93M** | |
| Mimi encoder | 9.75M | preparing training data only |
