"""Pocket Ayaka for transformers:

    tts = AutoModel.from_pretrained("puar-playground/pocket-ayaka", trust_remote_code=True)
    audio = tts.synthesize(text)  # float32 numpy array, 24 kHz

The other .py files of this repo are the inference code of github.com/puar-playground/pocket-ayaka (written by its
export_hf.py); this file only wraps it as a PreTrainedModel.
"""
import os

from transformers import PreTrainedModel
from transformers.utils import cached_file

from .configuration_pocket_ayaka import PocketAyakaConfig
from .flow_lm import FlowLM
from .mimi import build_mimi
from .pocket_ayaka import PocketAyaka
from .resources import set_dir

ASSETS = ("acronyms_letters.txt", "acronyms_words.txt", "english_tokenizer.model", "syllables.json")


class PocketAyakaModel(PreTrainedModel):
    config_class = PocketAyakaConfig
    base_model_prefix = "pocket_ayaka"
    _keys_to_ignore_on_load_unexpected = [r"^drifting_temperature$"]  # a training setting kept in the checkpoint

    def __init__(self, config):
        super().__init__(config)
        self.flow_lm = FlowLM()
        self.mimi = build_mimi()
        self.sample_rate = config.sample_rate
        if config.name_or_path:  # the text frontend reads assets/ of the same repo and revision
            files = [cached_file(config.name_or_path, f"assets/{name}", revision=getattr(config, "_commit_hash", None))
                     for name in ASSETS]
            set_dir(os.path.dirname(files[0]))
        self.post_init()

    def _init_weights(self, module):
        pass  # every weight comes from the checkpoint

    # text -> audio, as in the code base
    autocast = PocketAyaka.autocast
    read_piece = PocketAyaka.read_piece
    pieces = PocketAyaka.pieces
    stream = PocketAyaka.stream
    synthesize = PocketAyaka.synthesize
