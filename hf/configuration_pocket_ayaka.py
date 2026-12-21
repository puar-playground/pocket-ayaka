from transformers import PretrainedConfig


class PocketAyakaConfig(PretrainedConfig):
    """Pocket Ayaka has no settable sizes: the layers are fixed in flow_lm.py and mimi.py."""

    model_type = "pocket_ayaka"

    def __init__(self, sample_rate=24000, **kwargs):
        self.sample_rate = sample_rate
        super().__init__(**kwargs)
