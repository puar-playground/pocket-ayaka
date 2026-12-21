from typing import NoReturn

import torch
from torch import nn

from nn.conv import pad_for_conv1d
from nn.dummy_quantizer import DummyQuantizer
from nn.resample import ConvDownsample1d, ConvTrUpsample1d
from nn.seanet import SEANetDecoder, SEANetEncoder
from nn.stateful_module import ModelState, init_states, stamp_state_names
from nn.transformer import ProjectedTransformer


class MimiModel(nn.Module):
    """The Mimi codec (Kyutai): 24 kHz audio <-> 32 latent numbers per 80 ms frame."""

    def __init__(
        self,
        encoder: SEANetEncoder,
        decoder: SEANetDecoder,
        quantizer: DummyQuantizer,
        frame_rate: float,
        encoder_frame_rate: float,
        sample_rate: int,
        channels: int,
        inner_dim: int | None,
        outer_dim: int | None,
        encoder_transformer: ProjectedTransformer,
        decoder_transformer: ProjectedTransformer,
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.encoder_transformer = encoder_transformer
        self.decoder_transformer = decoder_transformer
        self.quantizer = quantizer
        self.frame_rate = frame_rate
        self.sample_rate = sample_rate
        self.channels = channels
        self.encoder_frame_rate = encoder_frame_rate

        # We will need the dimension for the resampling. In general the encoder will be a SeanetEncoder
        # which exposes a `dimension` attribute.
        dimension = encoder.dimension
        assert isinstance(dimension, int), (
            f"Dimension should be int, got {dimension} of type {type(dimension)}."
        )
        self.dimension = dimension

        if encoder_frame_rate != frame_rate:
            assert self.encoder_frame_rate > self.frame_rate, "Cannot upsample with conv."
            downsample_stride = self.encoder_frame_rate / self.frame_rate
            assert downsample_stride == int(downsample_stride), (
                f"Only integer strides are supported, got {downsample_stride}"
            )

            # v2 of models
            self.downsample = ConvDownsample1d(
                int(downsample_stride), dimension=dimension, out_dimension=inner_dim
            )
            self.upsample = ConvTrUpsample1d(
                int(downsample_stride), dimension=decoder.dimension, in_dimension=outer_dim
            )

    @property
    def frame_size(self) -> int:
        return int(self.sample_rate / self.frame_rate)

    def _to_framerate(self, x: torch.Tensor) -> torch.Tensor:
        # Convert from the encoder frame rate to the overall framerate.
        _, _, length = x.shape
        frame_rate = self.encoder_frame_rate
        new_frame_rate = self.frame_rate
        if frame_rate == new_frame_rate:
            return x
        return self.downsample(x, model_state=None)

    def _to_encoder_framerate(self, x: torch.Tensor, mimi_state: ModelState) -> torch.Tensor:
        # Convert from overall framerate to the encoder frame rate.
        _, _, length = x.shape
        frame_rate = self.encoder_frame_rate
        new_frame_rate = self.frame_rate
        if frame_rate == new_frame_rate:
            return x
        return self.upsample(x, mimi_state)

    def forward(self, x: torch.Tensor) -> NoReturn:
        raise NotImplementedError()

    def decode_from_latent(self, latent: torch.Tensor, mimi_state: ModelState) -> torch.Tensor:
        """Decodes [B, T, C] quantizer-space latents (as produced by
        encode_to_latent or the flow LM) back to audio."""
        latent = self.quantizer(latent.transpose(-1, -2))
        emb = self._to_encoder_framerate(latent, mimi_state)
        (emb,) = self.decoder_transformer(emb, mimi_state)
        out = self.decoder(emb, mimi_state)
        # out contains extra padding added by the encoder and decoder
        return out

    def encode_to_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Projects a batch of waveforms to unquantized latent space.

        Args:
            x (torch.Tensor): Float tensor of shape [B, C, T].

        Returns:
            Unquantized embeddings of shape [B, T, C].
        """
        assert x.dim() == 3, (
            f"CompressionModel._encode_to_unquantized_latent expects audio of shape [B, C, T] but got {x.shape}"
        )

        frame_size = self.frame_size

        # The underlying convolutions no longer accept partial inputs,
        # `x` needs to be exactly a multiple of the frame size,
        # reproducing the previous padding behavior here.
        x = pad_for_conv1d(x, frame_size, frame_size)
        emb = self.encoder(x, model_state=None)

        (emb,) = self.encoder_transformer(emb, model_state=None)
        emb = self._to_framerate(emb)
        return emb.transpose(-1, -2)


def build_mimi():
    """Mimi with the sizes of the Pocket TTS codec: a large encoder and the small decoder."""
    common = dict(channels=1, n_residual_layers=1, ratios=[6, 5, 4], residual_kernel_size=3, last_kernel_size=3,
                  dilation_base=2, pad_mode="constant", compress=2)
    encoder = SEANetEncoder(dimension=512, n_filters=64, kernel_size=7, **common)
    decoder = SEANetDecoder(dimension=128, n_filters=32, kernel_size=3, **common)
    encoder_transformer = ProjectedTransformer(input_dimension=512, output_dimensions=(512,), d_model=512, num_heads=8,
                                               num_layers=2, layer_scale=0.01, context=250, max_period=10000.0,
                                               dim_feedforward=2048)
    decoder_transformer = ProjectedTransformer(input_dimension=128, output_dimensions=(128,), d_model=128, num_heads=4,
                                               num_layers=12, layer_scale=0.01, context=50, max_period=10000.0,
                                               dim_feedforward=384)
    mimi = MimiModel(encoder=encoder,
                     decoder=decoder,
                     quantizer=DummyQuantizer(dimension=32, output_dimension=128),
                     frame_rate=12.5,
                     encoder_frame_rate=24000 / encoder.hop_length,
                     sample_rate=24000,
                     channels=1,
                     inner_dim=32,
                     outer_dim=128,
                     encoder_transformer=encoder_transformer,
                     decoder_transformer=decoder_transformer)
    stamp_state_names(mimi)
    return mimi


@torch.no_grad()
def decode_latents(mimi, latents):
    """Audio [num_samples] of latents [num_frames, 32]."""
    upsample = round(mimi.encoder_frame_rate / mimi.frame_rate)
    state = init_states(mimi, batch_size=1, sequence_length=(len(latents) + 8) * upsample)
    audio = mimi.decode_from_latent(latents.float()[None], state)
    return audio[0, 0]


def decode_batch(mimi, latents):
    """Audio [B, 1, T * 1920] of latents [B, T, 32], with gradients (for decoder training)."""
    upsample = round(mimi.encoder_frame_rate / mimi.frame_rate)
    state = init_states(mimi, batch_size=latents.shape[0], sequence_length=(latents.shape[1] + 2) * upsample)
    return mimi.decode_from_latent(latents, state)[..., : latents.shape[1] * 1920]
