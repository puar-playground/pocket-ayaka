# Pocket Ayaka
A small text-to-speech model with a single voice that reads Mandarin, English and mixed text. It has 18.9M parameters
(a 16.3M autoregressive flow model + a 2.6M Mimi decoder), runs faster than real time on a laptop CPU and needs no
reference audio.

Pocket Ayaka is a modified version of Kyutai's **Pocket TTS**
([GitHub](https://github.com/kyutai-labs/pocket-tts) | [Hugging Face](https://huggingface.co/kyutai/pocket-tts) |
[demo](https://kyutai.org/pocket-tts) | [paper](https://arxiv.org/abs/2509.06926)). It keeps the Pocket TTS
architecture, layers and Mimi codec, and starts from the weights of the small English Pocket TTS model. The changes:
* a bilingual tokenizer: the English sentencepiece pieces of Pocket TTS plus one token per tone-numbered Mandarin
  syllable, with a text frontend for numbers, abbreviations and punctuation (`text/`);
* one built-in voice: trained without any voice prompt, so synthesis needs no reference audio;
* the Mimi decoder fine-tuned on the target voice (`train_decoder.py`);
* long texts cut into pieces of about 10 s (`text/chunks.py`);
* a small standalone training code base (`train.py`) for the AR transformer and its drift head.

![overview](docs/overview.jpg)

The model structure (codec, text input, AR transformer, drift head, training) is described in [docs/](docs/README.md).

## 1. Installation
With [uv](https://docs.astral.sh/uv/) (tested with Python 3.10, torch 2.11):
```
curl -LsSf https://astral.sh/uv/install.sh | sh     # install uv, once
cd pocket-ayaka
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt
```
`pypinyin` is pinned: its dictionary decides the pinyin of polyphones, so another version can change the tokens.

## 2. Synthesis
```
python synthesize.py --text "My GPU ran for 3.5 hours，好慢！" --output out.wav
python synthesize.py --text_file article.txt --output article.wav --threads 8
```
In Python:
```
from model import PocketAyaka
tts = PocketAyaka.from_checkpoint("puar-playground/pocket-ayaka", device="cpu")   # or a local .safetensors file
audio = tts.synthesize(text)          # float32 numpy array, 24 kHz
for piece in tts.stream(text):        # piece by piece, for playback while generating
    ...
```
* The weights are downloaded once from
  [huggingface.co/puar-playground/pocket-ayaka](https://huggingface.co/puar-playground/pocket-ayaka) and cached;
  `--checkpoint` (and `--init` of the training scripts) also takes a local `.safetensors` file. That repo also runs
  without this code base, with `AutoModel.from_pretrained(..., trust_remote_code=True)`; `python export_hf.py --out
  <folder>` writes its files.
* Long texts are cut into pieces of about 10 s (`text/chunks.py`), generated one by one and joined with pauses that
  follow the punctuation.
* `--temperature` (default 0.3) is the variance of the drift head noise; lower is steadier.
* `python -c "import text; print(text.normalize('...'))"` shows exactly what the model will read.

## 3. Training
Two independent parts that read the same data directory.

1. Data. A manifest is a jsonl file with one sentence per line; splits are `train`, `real` (recordings of the target
   voice, repeated in training), `valid` and `real_valid`:
   ```
   {"id": "0001", "wav": "/data/0001.wav", "text": "Hello, traveler.", "split": "train"}
   ```
   ```
   python prepare_data.py --manifest manifest.jsonl --out data/
   ```
2. AR transformer and heads (defaults are the settings of the released model):
   ```
   torchrun --nproc-per-node 8 train.py --data data/ --run_dir runs/flow --compile
   ```
3. Mimi decoder (encoder frozen, one GPU):
   ```
   python train_decoder.py --data data/ --run_dir runs/decoder --init runs/flow/pocket-ayaka.safetensors
   ```
Runs resume from their last checkpoint and keep `RUN/pocket-ayaka.safetensors` ready for `synthesize.py --checkpoint`.

## 4. Code structure
```
synthesize.py        read a text aloud
prepare_data.py      manifest -> tokens + Mimi latents
train.py             train the AR transformer and its heads
train_decoder.py     fine-tune the Mimi decoder
model/               PocketAyaka (text -> audio), FlowLM, FlowLMTrainer, Mimi codec, discriminators
nn/                  layers: streaming transformer, attention, convolutions, SEANet, drift head
text/                normalization, tokenizer, chunking, and their assets
dataset/             audio loading, latent dataset with length-bucketed batches, decoder crops
losses/              drifting loss, end-of-speech loss, mel / GAN losses
utils/               Muon optimizer, EMA, learning rate schedule
docs/                model details and diagrams
hf/, export_hf.py   the Hugging Face model repo (weights on huggingface.co/puar-playground/pocket-ayaka, fp32,
                     including the Mimi encoder used by prepare_data.py)
```

## 5. Credits and references
Code in `nn/` and `model/mimi.py`, the Mimi codec weights and the English tokenizer come from
[Pocket TTS](https://github.com/kyutai-labs/pocket-tts) (MIT license, see `LICENSE`).

Pocket TTS:
* Pocket TTS: [GitHub](https://github.com/kyutai-labs/pocket-tts), [model card](https://huggingface.co/kyutai/pocket-tts)
* Tech reports: [Pocket TTS: a high-quality TTS with voice cloning that runs on CPU](https://kyutai.org/blog/2026-01-13-pocket-tts),
  [Building a Pocket TTS with a drifting objective](https://kyutai.org/blog/2026-09-28-pocket-tts-drifting),
  [The tiny TTS was actually 10x too big](https://kyutai.org/blog/2026-10-20-pocket-tts-small)
* Continuous Audio Language Models, the approach behind Pocket TTS ([arXiv 2509.06926](https://arxiv.org/abs/2509.06926))

Components:
* Mimi codec: Moshi: a speech-text foundation model for real-time dialogue ([arXiv 2410.00037](https://arxiv.org/abs/2410.00037))
* Drifting loss of the drift head: Generative Modeling via Drifting ([arXiv 2602.04770](https://arxiv.org/abs/2602.04770))
* MLP with AdaLN used as the drift head: Autoregressive Image Generation without Vector Quantization
  ([arXiv 2406.11838](https://arxiv.org/abs/2406.11838))
* Muon optimizer: [github.com/KellerJordan/Muon](https://github.com/KellerJordan/Muon); its orthogonalization:
  The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm
  ([arXiv 2505.16932](https://arxiv.org/abs/2505.16932))
* Decoder fine-tuning losses and discriminators: HiFi-GAN: Generative Adversarial Networks for Efficient and High
  Fidelity Speech Synthesis ([arXiv 2010.05646](https://arxiv.org/abs/2010.05646))
