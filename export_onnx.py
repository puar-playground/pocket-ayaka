"""Export Pocket Ayaka to ONNX, for onnxruntime-web (the model runs in the browser, the text frontend does not).

Two graphs, written to OUT/ (default ../pocket-ayaka-hf/onnx, uploaded with the rest of the Hugging Face repo):

    flow_lm.onnx        one step of the AR transformer with its KV cache, the drift head and the eos head
        tokens      int64 [N]                  text ids, the first one TEXT_START; N = 0 after the first step
        latent      float32 [1, 32]            the previous (normalized) latent, audio_start at the first step
        noise       float32 [1, 32]            Gaussian noise * sqrt(temperature)
        past_k/v    float32 [8, 1, P, 8, 64]   the cache, P = 0 at the first step
      ->  next_latent [1, 32], eos_logit [1, 1], present_k/v [8, 1, P + N + 1, 8, 64]

    mimi_decoder.onnx   the Mimi decoder over a whole piece (fresh streaming state, as decode_latents)
        latents     float32 [1, T, 32]         normalized latents, as flow_lm returns them
      ->  audio [1, 1, T * 1920] at 24 kHz

    flow_lm.json        audio_start, text_start id, eos threshold and the sizes the browser code needs

Every graph is checked against the PyTorch model (same noise). --fp16 also writes *_fp16.onnx: the same graphs with
their weights stored as float16 and cast back to float32 when the session loads, half the download for the same
float32 arithmetic (int8 weight quantization was tried and moves the latents too far).

    python export_onnx.py --out ../pocket-ayaka-hf/onnx --fp16
"""
import argparse
import json
import math
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import PocketAyaka, decode_latents
from nn.conv import StreamingConv1d, StreamingConvTranspose1d
from nn.seanet import SEANetResnetBlock
from text import NUM_TOKENS, encode

ROOT = os.path.dirname(os.path.abspath(__file__))
TEXT_START = NUM_TOKENS + 1  # the row after the padding row of the text table holds text_start


def rope(x, offset, max_period):
    """x [B, T, H, D] rotated for positions offset + arange(T) (interleaved pairs, as nn/rope.py)."""
    b, t, h, d = x.shape
    freqs = torch.exp(torch.arange(d // 2, dtype=torch.float32) * (-math.log(max_period) * 2 / d))
    ts = (torch.arange(t, dtype=torch.float32) + offset).view(-1, 1, 1)
    cos, sin = torch.cos(freqs * ts), torch.sin(freqs * ts)
    x = x.view(b, t, h, d // 2, 2)
    xr, xi = x[..., 0], x[..., 1]
    return torch.stack([xr * cos - xi * sin, xr * sin + xi * cos], dim=-1).view(b, t, h, d)


def attention(attn, x, past_k, past_v, offset, context, max_period):
    """Self-attention of x [1, T, C] after past keys/values [1, P, H, D]; returns output, all keys, all values."""
    b, t, _ = x.shape
    h, d = attn.num_heads, attn.dim_per_head
    projected = attn.in_proj(x)
    q = projected[..., : attn.attn_dim].view(b, t, h, d)
    k, v = projected[..., attn.attn_dim:].view(b, t, 2, h, d).unbind(dim=2)
    q, k = rope(q, offset, max_period), rope(k, offset, max_period)
    if past_k is not None:
        k, v = torch.cat([past_k, k], dim=1), torch.cat([past_v, v], dim=1)
    pos_q = offset + torch.arange(t).view(-1, 1)
    pos_k = torch.arange(k.shape[1]).view(1, -1)
    delta = pos_q - pos_k
    mask = delta >= 0
    if context is not None:
        mask = mask & (delta < context)
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), mask)
    return attn.out_proj(out.transpose(1, 2).reshape(b, t, h * d)), k, v


def transformer_layer(layer, x, past_k, past_v, offset, context, max_period):
    update, k, v = attention(layer.self_attn, layer.norm1(x), past_k, past_v, offset, context, max_period)
    x = x + layer.layer_scale_1(update)
    update = layer.linear2(F.gelu(layer.linear1(layer.norm2(x)), approximate="tanh"))
    return x + layer.layer_scale_2(update), k, v


class FlowLMStep(nn.Module):
    def __init__(self, flow_lm):
        super().__init__()
        self.flow = flow_lm
        self.table = nn.Parameter(torch.cat([flow_lm.text_embedding.weight, flow_lm.text_start[0]], dim=0))
        assert self.table.shape[0] == TEXT_START + 1

    def forward(self, tokens, latent, noise, past_k, past_v):
        flow = self.flow
        x = torch.cat([self.table[tokens], flow.input_projection(latent)], dim=0)[None]
        offset = past_k.shape[2]
        keys, values = [], []
        for i, layer in enumerate(flow.transformer.layers):
            x, k, v = transformer_layer(layer, x, past_k[i], past_v[i], offset, None, flow.transformer.max_period)
            keys.append(k)
            values.append(v)
        h = flow.head_input(x[:, -1])
        return flow.drift_head(h, noise), flow.eos_head(h), torch.stack(keys), torch.stack(values)


def stateless_conv(layer, x):
    """StreamingConv1d from a fresh state: zeros on the left (pad_mode constant)."""
    conv = layer.conv
    return conv(F.pad(x, ((conv.kernel_size[0] - 1) * conv.dilation[0] + 1 - conv.stride[0], 0)))


def stateless_convtr(layer, x):
    """StreamingConvTranspose1d from a fresh state: the tail that would go to the next step is dropped."""
    y = layer.convtr(x)
    tail = layer.convtr.kernel_size[0] - layer.convtr.stride[0]
    return y[..., :-tail] if tail else y


class MimiDecoder(nn.Module):
    def __init__(self, mimi, latent_mean, latent_std):
        super().__init__()
        self.mimi = mimi
        self.register_buffer("latent_mean", latent_mean.clone())
        self.register_buffer("latent_std", latent_std.clone())

    def forward(self, latents):
        mimi = self.mimi
        x = (latents * self.latent_std + self.latent_mean).transpose(1, 2)
        x = mimi.quantizer(x)
        x = stateless_convtr(mimi.upsample.convtr, x)
        projected = mimi.decoder_transformer
        assert projected.input_proj is None and isinstance(projected.output_projs[0], nn.Identity)
        x = x.transpose(1, 2)
        for layer in projected.transformer.layers:
            x, _, _ = transformer_layer(layer, x, None, None, 0, projected.transformer.context,
                                        projected.transformer.max_period)
        x = x.transpose(1, 2)
        for layer in mimi.decoder.model:
            if isinstance(layer, StreamingConv1d):
                x = stateless_conv(layer, x)
            elif isinstance(layer, StreamingConvTranspose1d):
                x = stateless_convtr(layer, x)
            elif isinstance(layer, SEANetResnetBlock):
                v = x
                for sub in layer.block:
                    v = stateless_conv(sub, v) if isinstance(sub, StreamingConv1d) else sub(v)
                x = x + v
            else:
                x = layer(x)
        return x


def export(module, args, path, input_names, output_names, dynamic_axes):
    torch.onnx.export(module, args, path, input_names=input_names, output_names=output_names,
                      dynamic_axes=dynamic_axes, opset_version=17, dynamo=False)


def check_flow_lm(tts, path, text):
    """Run the ONNX graph step by step next to FlowLM.generate's own loop, with the same noise."""
    import onnxruntime as ort

    session = ort.InferenceSession(path)
    flow = tts.flow_lm
    tokens = torch.tensor(encode(text))
    generator = torch.Generator().manual_seed(0)
    unit_noises = [torch.randn(1, flow.latent_dim, generator=generator) for _ in range(40)]
    noises = [n * 0.3 ** 0.5 for n in unit_noises]

    # PyTorch: generate() with its torch.randn replaced by ours (it scales by sqrt(temperature) itself)
    with torch.no_grad():
        noise_iter = iter(unit_noises)
        original = torch.randn
        torch.randn = lambda *a, **k: next(noise_iter)
        try:
            reference = flow.generate(tokens, max_frames=40, eos_threshold=1e9)
        finally:
            torch.randn = original
        reference = (reference - flow.latent_mean) / flow.latent_std

    past = np.zeros((8, 1, 0, 8, 64), dtype=np.float32)
    feeds = dict(tokens=np.array([TEXT_START] + tokens.tolist(), dtype=np.int64),
                 latent=flow.audio_start.detach().numpy()[None], past_k=past, past_v=past)
    worst = 0.0
    for step in range(len(reference)):
        latent, eos, past_k, past_v = session.run(None, {**feeds, "noise": noises[step].numpy()})
        worst = max(worst, float(np.abs(latent - reference[step].numpy()).max()))
        feeds = dict(tokens=np.zeros(0, dtype=np.int64), latent=latent, past_k=past_k, past_v=past_v)
    return worst


def check_decoder(tts, path, num_frames=60):
    import onnxruntime as ort

    session = ort.InferenceSession(path)
    latents = torch.randn(num_frames, 32, generator=torch.Generator().manual_seed(1))
    flow = tts.flow_lm
    reference = decode_latents(tts.mimi, latents * flow.latent_std + flow.latent_mean).numpy()
    (audio,) = session.run(None, {"latents": latents.numpy()[None]})
    return float(np.abs(audio[0, 0] - reference).max()), float(np.abs(reference).max())


def fp16_weights(path, min_size=1024):
    """A copy of the graph whose large float32 weights are stored as float16, each followed by a Cast to float32."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(path)
    graph = model.graph
    casts, kept = [], []
    for weight in graph.initializer:
        array = numpy_helper.to_array(weight)
        if weight.data_type != TensorProto.FLOAT or array.size < min_size:
            kept.append(weight)
            continue
        kept.append(numpy_helper.from_array(array.astype(np.float16), weight.name + "_fp16"))
        casts.append(helper.make_node("Cast", [weight.name + "_fp16"], [weight.name], to=TensorProto.FLOAT))
    del graph.initializer[:]
    graph.initializer.extend(kept)
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    out = path.replace(".onnx", "_fp16.onnx")
    onnx.save(model, out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=os.path.join(ROOT, "checkpoints/model.safetensors"))
    parser.add_argument("--out", default=os.path.join(ROOT, "../pocket-ayaka-hf/onnx"))
    parser.add_argument("--fp16", action="store_true", help="also write *_fp16.onnx, weights stored as float16")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tts = PocketAyaka.from_checkpoint(args.checkpoint, "cpu")
    flow = tts.flow_lm
    assert flow.transformer.context is None

    with torch.no_grad():
        flow_path = os.path.join(args.out, "flow_lm.onnx")
        past = torch.zeros(8, 1, 3, 8, 64)
        export(FlowLMStep(flow).eval(),
               (torch.tensor([TEXT_START, 5, 6]), torch.zeros(1, 32), torch.zeros(1, 32), past, past),
               flow_path, ["tokens", "latent", "noise", "past_k", "past_v"],
               ["next_latent", "eos_logit", "present_k", "present_v"],
               {"tokens": {0: "num_tokens"}, "past_k": {2: "past"}, "past_v": {2: "past"},
                "present_k": {2: "total"}, "present_v": {2: "total"}})

        decoder_path = os.path.join(args.out, "mimi_decoder.onnx")
        export(MimiDecoder(tts.mimi, flow.latent_mean, flow.latent_std).eval(), (torch.zeros(1, 20, 32),),
               decoder_path, ["latents"], ["audio"], {"latents": {1: "frames"}, "audio": {2: "samples"}})

    with open(os.path.join(args.out, "flow_lm.json"), "w") as f:
        json.dump({"text_start": TEXT_START, "audio_start": flow.audio_start.tolist(), "latent_dim": flow.latent_dim,
                   "num_layers": len(flow.transformer.layers), "num_heads": 8, "head_dim": 64,
                   "eos_threshold": -1.0, "max_frames": 250, "sample_rate": 24000, "samples_per_frame": 1920},
                  f, indent=1)

    text = "My GPU ran for 3.5 hours，好慢！"
    paths = [(flow_path, decoder_path)]
    if args.fp16:
        paths.append((fp16_weights(flow_path), fp16_weights(decoder_path)))
    for fp, dp in paths:
        flow_error = check_flow_lm(tts, fp, text)
        decoder_error, peak = check_decoder(tts, dp)
        size = (os.path.getsize(fp) + os.path.getsize(dp)) / 2 ** 20
        print(f"{os.path.basename(fp)} + {os.path.basename(dp)}: {size:.1f} MB, "
              f"max latent error {flow_error:.2e}, max audio error {decoder_error:.2e} (peak {peak:.2f})")


if __name__ == "__main__":
    main()
