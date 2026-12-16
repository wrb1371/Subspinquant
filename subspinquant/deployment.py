import types
import weakref

import torch
from torch import nn

from .backbone import load_base
from .geometry import apply_subspace
from .packing import restore_packed_layer
from .upstream import ActQuantizer, ActQuantWrapper


class ConstantRotation(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("weight", torch.eye(dim))


class ResidualTransform(nn.Module):
    def __init__(self, u, s):
        super().__init__()
        self.register_buffer("u", u)
        self.register_buffer("s", s)
        self.register_buffer("m", None)

    def forward(self, x):
        if self.m is not None:
            work = x.float()
            return (work + ((work @ self.u) @ self.m) @ self.u.T).to(x.dtype)
        return apply_subspace(x.float(), self.u, self.s).to(x.dtype)

    @torch.no_grad()
    def freeze_small_matrix(self):
        eye = torch.eye(self.s.shape[0], dtype=self.s.dtype, device=self.s.device)
        self.m = self.s - eye
        assert torch.equal(self.m, self.s - eye)
        self.s = None


def static_decoder(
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
    residual = hidden_states
    owner = self._deploy_owner()
    i = self._deploy_index
    h, weights, present = self.self_attn(
        hidden_states=self.input_layernorm(hidden_states),
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_value=past_key_value,
        output_attentions=output_attentions,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        R1=None,
        **{k: v for k, v in kwargs.items() if k != "R1"},
    )
    hidden_states = owner.transforms[2 * i](residual) + h
    residual = hidden_states
    h = self.mlp(self.post_attention_layernorm(hidden_states), R1=None)
    hidden_states = owner.transforms[2 * i + 1](residual) + h
    outputs = (hidden_states,)
    if output_attentions:
        outputs += (weights,)
    if use_cache:
        outputs += (present,)
    return outputs


class DeploymentModel(nn.Module):
    def __init__(self, base, factors):
        super().__init__()
        self.base = base
        self.config = base.config
        self.transforms = nn.ModuleList([ResidualTransform(**f) for f in factors])
        head = base.config.hidden_size // base.config.num_attention_heads
        for i, layer in enumerate(base.model.layers):
            layer.self_attn.R2 = ConstantRotation(head)
            layer._deploy_owner = weakref.ref(self)
            layer._deploy_index = i
            layer.forward = types.MethodType(static_decoder, layer)

            for wrapper in layer.modules():
                if isinstance(wrapper, ActQuantWrapper):
                    old = wrapper.module
                    new = nn.Linear(
                        old.in_features,
                        old.out_features,
                        bias=old.bias is not None,
                        device="meta",
                        dtype=old.weight.dtype,
                    )
                    new.weight = old.weight
                    new.bias = old.bias
                    wrapper.module = new
        for p in self.parameters():
            p.requires_grad_(False)
        self.base.config.use_cache = False

    @property
    def model(self):
        return self.base.model

    @property
    def lm_head(self):
        return self.base.lm_head

    @property
    def device(self):
        return next(self.base.parameters()).device

    @property
    def dtype(self):
        return next(self.base.parameters()).dtype

    def tie_weights(self):
        self.base.tie_weights()

    def forward(self, input_ids=None, labels=None, num_logits_to_keep=0, **kwargs):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        kwargs.pop("return_dict", None)
        output = self.base.model(input_ids=input_ids, return_dict=True, R1=None, **kwargs)
        h = output.last_hidden_state
        logits = self.base.lm_head(h[:, -num_logits_to_keep:]).float()
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=output.past_key_values,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )

    def hidden(self, x):
        return self.base.model(input_ids=x, use_cache=False).last_hidden_state


@torch.no_grad()
def fuse_endpoints(base, r0, rend):
    for weight, r in [(base.model.embed_tokens.weight, r0), (base.lm_head.weight, rend)]:
        for start in range(0, weight.shape[0], 1024):
            block = weight[start : start + 1024]
            block.copy_((block.cuda().double() @ r.cuda().double()).to(block.dtype).cpu())


@torch.no_grad()
def fuse_layer(layer, rin, rmid, rout, r2):
    dtype = layer.self_attn.q_proj.weight.dtype
    for name, r, output in [
        ("self_attn.q_proj", rin, False),
        ("self_attn.k_proj", rin, False),
        ("self_attn.v_proj", rin, False),
        ("self_attn.o_proj", rmid, True),
        ("mlp.up_proj", rmid, False),
        ("mlp.gate_proj", rmid, False),
        ("mlp.down_proj", rout, True),
    ]:
        obj = layer
        for key in name.split("."):
            obj = getattr(obj, key)
        w = obj.weight.data.cuda()
        r = r.cuda().double()
        w = (r.T @ w.double() if output else w.double() @ r).to(dtype)
        if name == "self_attn.v_proj":
            shape = w.T.shape
            hd = r2.shape[0]
            w = (
                (w.T.reshape(-1, shape[-1] // hd, hd).double() @ r2.cuda().double())
                .reshape(shape)
                .T.to(dtype)
            )
        elif name == "self_attn.o_proj":
            shape = w.shape
            hd = r2.shape[0]
            w = (
                (w.reshape(-1, shape[-1] // hd, hd).double() @ r2.cuda().double())
                .reshape(shape)
                .to(dtype)
            )
        obj.weight.data.copy_(w.cpu())

    assert all(m.bias is None for m in layer.modules() if isinstance(m, nn.Linear))


def temporarily_disable_quantizers(model):
    saved = []
    for obj in model.modules():
        if isinstance(obj, ActQuantizer):
            saved.append((obj, obj.bits))
            obj.bits = 16
    return saved


def restore_quantizers(saved):
    for obj, bits in saved:
        obj.bits = bits


@torch.no_grad()
def load_deployment(name, folder, grouped=True):
    spec = torch.load(folder / "spec.pt", map_location="cpu", weights_only=True)
    base = load_base(name, spec["bits"]).eval()
    fuse_endpoints(base, spec["r0"], spec["rend"])
    model = DeploymentModel(base, spec["factors"])
    for i, layer in enumerate(model.model.layers):
        restore_packed_layer(
            layer,
            torch.load(folder / "layers" / f"{i:02d}.pt", map_location="cpu", weights_only=True),
        )
    model.eval().cuda()
    for transform in model.transforms:
        transform.freeze_small_matrix()
    if grouped:
        from .alignment import install_grouped

        install_grouped(model, torch.load(folder / "r3.pt", map_location="cpu", weights_only=True))
    return model
