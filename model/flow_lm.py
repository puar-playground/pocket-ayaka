import torch
from torch import nn

from nn.drift_head import DriftHead
from nn.stateful_module import increment_steps, init_states, stamp_state_names
from nn.transformer import StreamingTransformer


class FlowLM(nn.Module):
    """Autoregressive transformer over Mimi latents with a one-step drift head.

    The transformer reads one sequence:
        [text_start, text embeddings..., audio_start, latent_1, latent_2, ...]
    At every audio position it outputs a vector; the drift head turns that vector and Gaussian noise into the next
    latent (32 numbers, 80 ms of audio), and the eos head decides when the sentence is over.
    """

    latent_mean: torch.Tensor
    latent_std: torch.Tensor

    def __init__(self, num_tokens=5507, latent_dim=32, d_model=512, num_heads=8, num_layers=8, head_dim=64,
                 drift_head_width=192, drift_head_blocks=4):
        super(FlowLM, self).__init__()
        self.num_tokens = num_tokens
        self.latent_dim = latent_dim
        self.d_model = d_model

        # inputs: text tokens (the last row is padding) and latents
        self.text_embedding = nn.Embedding(num_tokens + 1, d_model)
        self.text_start = nn.Parameter(torch.randn(1, 1, d_model))
        self.audio_start = nn.Parameter(torch.randn(latent_dim))
        self.input_projection = nn.Linear(latent_dim, d_model, bias=False)
        self.register_buffer("latent_mean", torch.zeros(latent_dim))
        self.register_buffer("latent_std", torch.ones(latent_dim))

        # backbone
        self.transformer = StreamingTransformer(d_model=d_model, num_heads=num_heads, num_layers=num_layers,
                                                dim_feedforward=d_model, max_period=10000.0)
        self.output_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.head_projection = nn.Linear(d_model, head_dim, bias=False)

        # outputs
        self.drift_head = DriftHead(latent_dim=latent_dim, width=drift_head_width, cond_dim=head_dim,
                                    num_blocks=drift_head_blocks)
        self.eos_head = nn.Linear(head_dim, 1)

        stamp_state_names(self)

    def text_prefix(self, tokens):
        """[1, 1 + num_tokens, d_model]: everything before the first audio frame."""
        text = self.text_embedding(tokens)
        return torch.cat([self.text_start[0], text], dim=0)[None]

    def head_input(self, transformer_output):
        return self.head_projection(self.output_norm(transformer_output))

    def sample(self, head_input, noise):
        """One step: the drift head maps noise straight to a (normalized) latent."""
        return self.drift_head(head_input, noise)

    def normalize(self, latents):
        return (latents - self.latent_mean) / self.latent_std

    def forward(self, latents, text_tokens, keep_text):
        """Teacher-forced training pass.

        latents: [B, T, latent_dim] normalized latents, right-padded.
        text_tokens: list of B token tensors (on CPU).
        keep_text: [B] bool (on CPU), False drops the text of that row (classifier-free style dropout).
        Returns the head input [B, T + 1, head_dim]; position t predicts latent t, and the position right after the
        last latent of a row is where its eos head should fire (it exists for every row, the longest one included).
        """
        batch_size = latents.shape[0]
        device = latents.device

        # audio inputs: audio_start, then every latent
        audio_start = self.audio_start.view(1, 1, -1).expand(batch_size, 1, -1)
        audio = self.input_projection(torch.cat([audio_start, latents], dim=1))
        num_frames = audio.shape[1]
        dtype = audio.dtype

        # text inputs, padded with the padding row
        text_lengths = torch.tensor([len(t) for t in text_tokens])
        max_text_length = int(text_lengths.max())
        padded_tokens = torch.full((batch_size, max_text_length), self.num_tokens, dtype=torch.long)
        for i, t in enumerate(text_tokens):
            padded_tokens[i, :len(t)] = t
        text = self.text_embedding(padded_tokens.to(device)).to(dtype)
        text_lengths = text_lengths * keep_text

        # rows: [text_start, text, audio], right-padded
        prefix_lengths = (1 + text_lengths).to(device)
        total_length = int((1 + text_lengths + num_frames).max())
        x = torch.zeros(batch_size, total_length, self.d_model, device=device, dtype=dtype)
        x[:, 0] = self.text_start[0].to(dtype)
        rows = torch.arange(batch_size, device=device)

        text_positions = 1 + torch.arange(max_text_length, device=device)[None].expand(batch_size, -1)
        text_mask = torch.arange(max_text_length, device=device)[None] < text_lengths.to(device)[:, None]
        x[rows[:, None].expand(-1, max_text_length)[text_mask], text_positions[text_mask]] = text[text_mask]
        # keeps the text table in the graph when a whole batch drops its text (needed by DDP)
        x[:, 0] = x[:, 0] + 0.0 * text.sum()

        audio_positions = prefix_lengths[:, None] + torch.arange(num_frames, device=device)[None]
        x[rows[:, None].expand(-1, num_frames).reshape(-1), audio_positions.reshape(-1)] = audio.reshape(-1, self.d_model)

        h = self.head_input(self.transformer(x, None))
        return h.gather(1, audio_positions[:, :, None].expand(-1, -1, h.shape[-1]))

    @torch.no_grad()
    def generate(self, tokens, temperature=0.3, max_frames=250, eos_threshold=-1.0):
        """Latents [num_frames, latent_dim] of one sentence; every new latent is fed back as the next input."""
        device = self.audio_start.device
        prefix = self.text_prefix(tokens.to(device))
        state = init_states(self, batch_size=1, sequence_length=prefix.shape[1] + max_frames + 1)

        previous = self.audio_start.view(1, 1, -1)
        latents = []
        for step in range(max_frames):
            x = self.input_projection(previous)
            if step == 0:
                x = torch.cat([prefix, x], dim=1)
            h = self.head_input(self.transformer(x, state))[:, -1].float()
            increment_steps(self, state, increment=x.shape[1])

            noise = torch.randn(1, self.latent_dim, device=device) * temperature ** 0.5
            latent = self.sample(h, noise)
            if latents and self.eos_head(h).item() > eos_threshold:
                break
            latents.append(latent)
            previous = latent[:, None].to(self.audio_start.dtype)

        latents = torch.cat(latents, dim=0)
        return latents * self.latent_std + self.latent_mean
