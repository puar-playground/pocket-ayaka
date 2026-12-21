from nn.attention import StreamingMultiheadAttention
from utils.muon import MuonWithAuxAdam


def build_optimizer(flow_lm, extra_params=(), lr=1e-4, muon_lr=0.005, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                    momentum=0.95, polar_steps=6):
    """Muon on the 2D weights of the transformer layers, AdamW on everything else.

    The fused q/k/v projection is orthogonalized per block. The text table never gets weight decay: rows of tokens
    that the data does not contain get no gradient, and decay alone would shrink them to zero.
    """
    table = flow_lm.text_embedding.weight
    blocks = {}  # split sizes -> weights
    for layer in flow_lm.transformer.layers:
        fused = {}
        for module in layer.modules():
            if isinstance(module, StreamingMultiheadAttention):
                kv_dim = (module.in_proj.weight.size(0) - module.attn_dim) // 2
                fused[id(module.in_proj.weight)] = (module.attn_dim, kv_dim, kv_dim)
        for p in layer.parameters():
            if p.ndim == 2 and p.requires_grad:
                blocks.setdefault(fused.get(id(p), ()), []).append(p)

    muon_ids = {id(p) for params in blocks.values() for p in params}
    rest = [p for p in list(flow_lm.parameters()) + list(extra_params)
            if p.requires_grad and id(p) not in muon_ids and p is not table]
    # the schedule sets lr * lr_scale; decoupled decay is rescaled to the AdamW decay per step
    muon_scale = muon_lr / lr
    groups = [{"params": params, "use_muon": True, "lr_scale": muon_scale, "weight_decay": weight_decay / muon_scale,
               "momentum": momentum, "split_sizes": list(sizes) or None, "rms_match": False, "polar_steps": polar_steps}
              for sizes, params in blocks.items()]
    groups.append({"params": rest, "lr_scale": 1.0, "betas": betas, "eps": eps, "weight_decay": weight_decay})
    groups.append({"params": [table], "lr_scale": 1.0, "betas": betas, "eps": eps, "weight_decay": 0.0})
    return MuonWithAuxAdam(groups)
