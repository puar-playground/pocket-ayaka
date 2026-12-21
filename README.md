# Pocket Ayaka
A small text-to-speech model with a single voice that reads Mandarin, English and mixed text. It has 18.9M parameters
(a 16.3M autoregressive flow model + a 2.6M Mimi decoder), runs faster than real time on a laptop CPU and needs no
reference audio. Weights: [huggingface.co/puar-playground/pocket-ayaka](https://huggingface.co/puar-playground/pocket-ayaka).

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
cd pocket-ayaka
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt
```
The weights are not in this repository; download them from
[Hugging Face](https://huggingface.co/puar-playground/pocket-ayaka) (115 MB):
```
hf download puar-playground/pocket-ayaka model.safetensors --local-dir checkpoints
```
The scripts use `checkpoints/model.safetensors` and download it themselves if it is missing; `--checkpoint` (or
`--init`) also takes any other `.safetensors` file, e.g. one of your own training runs.

`pypinyin` is pinned: its dictionary decides the pinyin of polyphones, so another version can change the tokens.

## 2. Synthesis
```
python synthesize.py --text "My GPU ran for 3.5 hours，好慢！" --output out.wav
python synthesize.py --text_file article.txt --output article.wav --threads 8
```
In Python:
```
from model import PocketAyaka
tts = PocketAyaka.from_checkpoint("checkpoints/model.safetensors", device="cpu")
audio = tts.synthesize(text)          # float32 numpy array, 24 kHz
for piece in tts.stream(text):        # piece by piece, for playback while generating
    ...
```
* Long texts are cut into pieces of about 10 s (`text/chunks.py`), generated one by one and joined with pauses that
  follow the punctuation.
* `--temperature` (default 0.3) is the variance of the drift head noise; lower is steadier.
* `python -c "import text; print(text.normalize('...'))"` shows exactly what the model will read.

## 3. Hugging Face
The model repo also runs without this code base, through transformers:
```
from transformers import AutoModel
tts = AutoModel.from_pretrained("puar-playground/pocket-ayaka", trust_remote_code=True)
audio = tts.synthesize(text)
```
It holds `model.safetensors`, a flat copy of the inference code (`model/`, `nn/`, `text/`) with `text/assets/`, and
the transformers wrapper of `hf/` (`config.json`, `PocketAyakaConfig`, `PocketAyakaModel`). After a change to the
inference code or a new checkpoint, write its files again and upload them:
```
python export_hf.py --out ../pocket-ayaka-hf --checkpoint checkpoints/pocket-ayaka.safetensors
hf upload puar-playground/pocket-ayaka ../pocket-ayaka-hf . --repo-type model
```
`export_hf.py` leaves the model card (`README.md`) and the samples of that folder alone.

For the browser (onnxruntime-web), the model is also exported to ONNX, into `onnx/` of the same folder:
```
python export_onnx.py --out ../pocket-ayaka-hf/onnx --fp16
```
It checks every graph against the PyTorch model; the browser uses the `*_fp16.onnx` files (weights stored as float16,
float32 arithmetic). The text frontend stays in Python: the browser gets token ids from `text.chunk` and
`text.encode`.

## 4. Training
Two independent parts that read the same data directory. `--checkpoint` / `--init` default to the released weights
(`checkpoints/model.safetensors`), which also hold the Mimi encoder that `prepare_data.py` needs.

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

## 5. Code structure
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
checkpoints/         model.safetensors, downloaded from Hugging Face (not in the repository)
hf/                  transformers wrapper of the Hugging Face model repo (config, PreTrainedModel)
export_hf.py         write the files of the Hugging Face model repo
export_onnx.py       export the model to ONNX for the browser
```

## 6. Credits and references
Code in `nn/` and `model/mimi.py`, the Mimi codec weights and the English tokenizer come from
[Pocket TTS](https://github.com/kyutai-labs/pocket-tts) (MIT license, see `licenses/pocket-tts-MIT.txt`).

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

## 7. License

**Non-commercial use only.** Code and weights are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (`LICENSE`); the code that comes from Pocket TTS keeps
its MIT license. The voice is that of 神里绫华 (Kamisato Ayaka) from *Genshin Impact*: the model was trained on game
recordings of her voice, taken from the Hugging Face dataset
[simon3000/genshin-voice](https://huggingface.co/datasets/simon3000/genshin-voice), and on speech generated from them with bilibili IndexTTS2. This is an unofficial fan project,
not affiliated with or endorsed by miHoYo / HoYoverse or the voice actor, and the license grants no rights to the
character or the voice. Do not use it to impersonate anyone. See `NOTICE.md` for the reasons, the conditions of use
and the third-party licenses (`licenses/`).

仅限非商业用途。声音来自《原神》角色神里绫华，录音取自 Hugging Face 数据集 [simon3000/genshin-voice](https://huggingface.co/datasets/simon3000/genshin-voice)，权利属于米哈游及配音演员；本项目为非官方同人项目。详见 `NOTICE.md`。
