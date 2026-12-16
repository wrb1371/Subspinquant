import types

import torch
from torch import nn

from .backbone import load_base
from .deployment import (
    DeploymentModel,
    fuse_endpoints,
    fuse_layer,
    restore_quantizers,
    temporarily_disable_quantizers,
)
from .geometry import NodeBases, compile_nodes
from .packing import pack_weight
from .storage import save
from .upstream import GPTQ, QKRotationWrapper, WeightQuantizer, find_qlayers


def tree_to(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: tree_to(v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(tree_to(v, device) for v in value)
    return value


@torch.no_grad()
def capture_inputs(model, samples):
    original = model.model.layers[0]
    inputs = []
    context = {}

    class CapturedInput(Exception):
        pass

    class Catcher(nn.Module):
        def forward(self, x, **kwargs):
            inputs.append(x[0].cpu())
            context.update(tree_to(kwargs, "cpu"))
            raise CapturedInput

    model.model.embed_tokens.cuda()
    model.model.norm.cuda()
    model.model.rotary_emb.cuda()
    model.model.layers[0] = Catcher()
    for x in samples:
        try:
            model.model(input_ids=x[None].cuda(), use_cache=False)
        except CapturedInput:
            pass
    model.model.layers[0] = original
    model.model.embed_tokens.cpu()
    model.model.norm.cpu()
    model.model.rotary_emb.cpu()
    context.pop("R1", None)
    return torch.stack(inputs), context


@torch.no_grad()
def compile_path(parent, nodes, k, layers):
    path = NodeBases(parent["path.R0"].cuda(), edges=2 * layers, k=k)
    path.load_state_dict(
        {
            "anchor": path.anchor,
            "initial_s": path.initial_s,
            **{n.removeprefix("path."): p for n, p in nodes.items()},
        }
    )
    bases, factors = path.materialize()
    edges, _ = compile_nodes(factors)
    values = [parent[f"base.model.layers.{i}.self_attn.R2.weight"] for i in range(layers)]
    return (
        [x.cpu() for x in bases],
        [{n: p.cpu() for n, p in edge.items()} for edge in edges],
        values,
    )


GROUPS = (
    ("self_attn.k_proj.module", "self_attn.v_proj.module", "self_attn.q_proj.module"),
    ("self_attn.o_proj.module",),
    ("mlp.up_proj.module", "mlp.gate_proj.module"),
    ("mlp.down_proj.module",),
)


@torch.no_grad()
def solve(layer, inputs, context, bits):
    full = find_qlayers(layer, layers=[nn.Linear])
    packed = {}
    for group in GROUPS:
        solvers = {}
        handles = []
        for name in group:
            solver = GPTQ(full[name])
            solver.quantizer = WeightQuantizer()
            solver.quantizer.configure(bits, perchannel=True, sym=True, mse=True)
            solvers[name] = solver

            def hook(module, inp, out, solver=solver):
                solver.add_batch(inp[0].detach(), out.detach())

            handles.append(full[name].register_forward_hook(hook))
        try:
            for sample in inputs:
                layer(sample[None], **context)
        finally:
            for handle in handles:
                handle.remove()
        for name, solver in solvers.items():
            solver.fasterquant(percdamp=0.01, groupsize=-1, actorder=False, export_to_et=False)
            packed[name] = pack_weight(full[name].weight, solver.quantizer.scale, bits)
            solver.free()
    return packed


@torch.no_grad()
def export(args, samples, parent, nodes):
    from .packing import restore_packed_layer
    from .storage import read

    folder = args.output / "deployment"
    if (folder / "spec.pt").is_file():
        return
    base = load_base(args.model, args.bits).eval()
    count = base.config.num_hidden_layers
    bases, factors, internal = compile_path(parent, nodes, args.k, count)
    fuse_endpoints(base, bases[0], bases[-1])
    model = DeploymentModel(base, factors).eval()
    disabled = temporarily_disable_quantizers(model)
    bypassed = []
    for obj in model.modules():
        if isinstance(obj, QKRotationWrapper):
            bypassed.append((obj, obj.forward))
            obj.forward = types.MethodType(lambda self, *a, **kw: self.func(*a, **kw), obj)
    inputs, context = capture_inputs(model, samples)
    kwargs = tree_to(context, "cuda")
    for i, layer in enumerate(model.model.layers):
        path = folder / "layers" / f"{i:02d}.pt"
        if path.exists():
            restore_packed_layer(layer, read(path))
        else:
            fuse_layer(layer, *bases[2 * i : 2 * i + 3], internal[i])
        layer.cuda()
        model.transforms[2 * i : 2 * i + 2].cuda()
        gpu_inputs = inputs.cuda()
        if not path.exists():
            save(path, solve(layer, gpu_inputs, kwargs, args.bits))
        outputs = torch.empty_like(gpu_inputs)
        for j in range(len(inputs)):
            outputs[j].copy_(layer(gpu_inputs[j : j + 1], **kwargs)[0][0])
        layer.cpu()
        model.transforms[2 * i : 2 * i + 2].cpu()
        inputs = outputs.cpu()
        del gpu_inputs, outputs
        torch.cuda.empty_cache()
        print(f"GPTQ {i + 1}/{count}", flush=True)
    restore_quantizers(disabled)
    for obj, forward in bypassed:
        obj.forward = forward
    save(
        folder / "spec.pt",
        dict(r0=bases[0], rend=bases[-1], factors=factors, bits=args.bits, k=args.k),
    )
