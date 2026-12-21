# Pocket Ayaka: license and notices

**Pocket Ayaka is for non-commercial use only.** The code of this repository and the model weights are released under
the [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/)
license (CC BY-NC 4.0, see `LICENSE`), with the exceptions and additional conditions below.

## Why non-commercial

* **The voice.** The voice is that of 神里绫华 (Kamisato Ayaka), a character of *Genshin Impact*. The model was trained
  on recordings of her voice from the game and on speech generated from those recordings. The recordings were taken
  from the Hugging Face dataset [simon3000/genshin-voice](https://huggingface.co/datasets/simon3000/genshin-voice) (voice lines unpacked from the game,
  "Copyright © COGNOSPHERE. All Rights Reserved."; the dataset gives no license). The character, the game recordings
  and the voice belong to miHoYo / HoYoverse (COGNOSPHERE) and to the voice actor. No permission was obtained from them:
  this is an unofficial fan project, not affiliated with or endorsed by miHoYo / HoYoverse or the voice actor. The
  CC BY-NC 4.0 license only covers what the author of this repository has rights to; it grants no rights to the
  character, the recordings or the voice.
* **IndexTTS2.** Part of the training data was generated with bilibili IndexTTS2, under the bilibili Model Use License
  Agreement (`licenses/bilibili-model-license-zh.txt`, the governing Chinese version, and
  `licenses/bilibili-model-license-en.txt`). That agreement allows its outputs to be used to improve other AI models
  only for non-commercial models (section 3.4 c), so Pocket Ayaka must remain non-commercial, and so must anything
  trained with it or with its outputs.

## Conditions of use

Beyond CC BY-NC 4.0, you must not use Pocket Ayaka, or audio made with it, to:

* impersonate the voice actor or any real person, or present the audio as a genuine recording of them or as official
  content of *Genshin Impact*;
* deceive, defraud or harass anyone, or produce content that is illegal where it is made or used;
* deploy it in high-risk settings (medical diagnosis, autonomous driving, military use, critical infrastructure,
  large-scale biometric surveillance, automated decisions on credit or employment).

If you share the model or anything derived from it, keep this notice and the files in `licenses/` with it, and pass
these conditions on to those you share it with.

As required by the bilibili Model Use License Agreement (section 4.1 a): 该衍生品对原模型所作的任何改动与原模型原始权利人无关，
原始权利人对该衍生品不背书、不担保、不承担责任。(Any changes this derivative makes to the original model are unrelated to
the original model's right holder, who does not endorse, warrant or take responsibility for this derivative.)

If you hold rights in the voice or the character and want this model taken down, please open an issue in this
repository or on the Hugging Face model page.

## Third-party components

* **Pocket TTS** by Kyutai ([github.com/kyutai-labs/pocket-tts](https://github.com/kyutai-labs/pocket-tts)). The code in
  `nn/` and `model/mimi.py` comes from Pocket TTS and stays under its MIT license (`licenses/pocket-tts-MIT.txt`). The
  model is built on the Pocket TTS weights (Mimi codec, English tokenizer), released by Kyutai under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); Pocket Ayaka modifies them (new text frontend, retrained
  flow model, fine-tuned decoder). Kyutai does not endorse this model.
* **IndexTTS2** by bilibili ([github.com/index-tts/index-tts](https://github.com/index-tts/index-tts)): used only to
  generate training data; none of its code or weights is included.

The model is provided "as is", without warranty of any kind.

---

## 中文说明

**Pocket Ayaka 仅限非商业用途。** 本仓库的代码和模型权重以 CC BY-NC 4.0（署名—非商业性使用 4.0 国际）许可发布，并附加以上条件。

* 模型的声音是《原神》角色神里绫华的声音，训练数据包括游戏中的语音录音（取自 Hugging Face 数据集 [simon3000/genshin-voice](https://huggingface.co/datasets/simon3000/genshin-voice)，由游戏解包得到，版权属于 COGNOSPHERE，该数据集未给出许可），以及用这些录音经 bilibili IndexTTS2 合成的语音。角色、游戏录音和声音的权利属于米哈游（miHoYo / HoYoverse）和配音演员，本项目未获得其授权，是非官方的同人项目，与米哈游及配音演员无关。本许可只涵盖作者本人享有权利的部分，不授予任何关于角色、录音或声音的权利。
* 按照《bilibili模型使用许可协议》第 3.4 条 c 款，用 IndexTTS2 的输出改进的模型只能是非商业用途的，因此本模型及用它或它的输出训练的任何模型都不得商用。
* 不得用本模型冒充配音演员或任何真实人物，不得把合成语音当作真人录音或《原神》官方内容，不得用于欺诈、骚扰或违法用途，不得用于高风险场景。
* 分享本模型或其衍生品时，请保留本说明和 `licenses/` 中的文件，并让接收方同样遵守这些条件。
* 如您是该声音或角色的权利人并希望下架本模型，请在本仓库或 Hugging Face 模型页提出 issue。
