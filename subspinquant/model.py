import weakref
from types import MethodType, SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .backbone import load_base
from .geometry import NodeBases, apply_node_edge
from .upstream import QuantizeLinear, random_hadamard_matrix


class Rotation(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.weight = nn.Parameter(value.float())


class GlobalBasis(nn.Module):
    def __init__(self, initial, edges):
        super().__init__()
        self.R0 = nn.Parameter(initial.clone())
        self.edges = edges

    def materialize(self):
        return [self.R0] * (self.edges + 1), None


def select_basis_forward(self, input, R1=None, R2=None, transpose=False):
    if isinstance(R1, tuple):
        R1 = R1[1] if transpose else R1[0]
    return QuantizeLinear.forward(self, input, R1, R2, transpose)


def decoder_forward(
    self,
    hidden_states,
    attention_mask=None,
    position_ids=None,
    past_key_value=None,
    output_attentions=False,
    use_cache=False,
    cache_position=None,
    position_embeddings=None,
    R1=None,
    **kwargs,
):
    owner = self._basis_owner()
    index = self._basis_index
    bases = owner.active_bases
    factors = owner.active_factors
    for sub in range(2):
        edge = 2 * index + sub
        rin, rout = bases[edge : edge + 2]
        residual = hidden_states
        if sub == 0:
            h = self.input_layernorm(hidden_states)
            h, weights, present = self.self_attn(
                hidden_states=h,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                R1=(rin, rout),
                **kwargs,
            )
        else:
            h = self.mlp(self.post_attention_layernorm(hidden_states), R1=(rin, rout))
        dtype = residual.dtype
        if factors is None:
            aligned = residual
        else:
            aligned = apply_node_edge(residual.float(), factors[edge], factors[edge + 1]).to(dtype)
        hidden_states = aligned + h
    outputs = (hidden_states,)
    if output_attentions:
        outputs += (weights,)
    if use_cache:
        outputs += (present,)
    return outputs


class BasisModel(nn.Module):
    def __init__(self, base, seed=0):
        super().__init__()
        self.base = base
        self.config = base.config
        torch.manual_seed(seed)
        edges = 2 * self.config.num_hidden_layers
        initial = random_hadamard_matrix(self.config.hidden_size, "cuda").float()
        self.path = GlobalBasis(initial, edges)
        head = self.config.hidden_size // self.config.num_attention_heads
        for i, layer in enumerate(base.model.layers):
            layer.self_attn.R2 = Rotation(random_hadamard_matrix(head, "cuda"))
            layer._basis_owner = weakref.ref(self)
            layer._basis_index = i
            layer.forward = MethodType(decoder_forward, layer)
        for module in base.modules():
            if isinstance(module, QuantizeLinear):
                module.forward = MethodType(select_basis_forward, module)
        self.active_bases = None
        self.active_factors = None

    def make_context(self):
        self.active_bases, self.active_factors = self.path.materialize()

    def clear_context(self):
        self.active_bases = None
        self.active_factors = None

    def hidden(self, input_ids, **kwargs):
        self.make_context()
        output = self.base.model(
            input_ids=input_ids, use_cache=False, R1=self.active_bases[0], **kwargs
        )
        h = output.last_hidden_state
        dtype = h.dtype
        return (h.double() @ self.active_bases[-1].double().T).to(dtype)

    def forward(self, input_ids, labels=None, head_chunk=128, **kwargs):
        h = self.hidden(input_ids, **kwargs)
        if labels is None:
            return SimpleNamespace(logits=self.base.lm_head(h).float(), loss=None)

        def score(hidden, target):
            logits = self.base.lm_head(hidden).float()
            return torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="sum"
            )

        losses = []
        for offset in range(0, h.shape[1] - 1, head_chunk):
            end = min(offset + head_chunk, h.shape[1] - 1)
            x = h[:, offset:end]
            y = labels[:, offset + 1 : end + 1]
            if self.training:
                losses.append(checkpoint(score, x, y, use_reentrant=False))
            else:
                losses.append(score(x, y))
        count = (labels[:, 1:] != -100).sum()
        return SimpleNamespace(loss=torch.stack(losses).sum() / count, logits=None)

    def rotation_parameters(self):
        params = list(self.path.parameters())
        params.extend(layer.self_attn.R2.weight for layer in self.base.model.layers)
        return params


def build_model(name, bits, seed, k, parent=None):
    torch.manual_seed(seed)
    base = load_base(name, bits).cuda()
    model = BasisModel(base, seed)
    if parent is not None:
        model.requires_grad_(False)
        anchor = parent["path.R0"].cuda()
        model.path = NodeBases(anchor, 2 * model.config.num_hidden_layers, k, seed + 1)
        for i, layer in enumerate(base.model.layers):
            layer.self_attn.R2.weight.copy_(parent[f"base.model.layers.{i}.self_attn.R2.weight"])
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.train()
