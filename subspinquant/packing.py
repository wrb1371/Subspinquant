import torch


def pack_weight(weight, scale, bits):
    scale = scale.detach().float().reshape(weight.shape[0], -1).cpu()
    assert scale.shape[1] == 1, "Packing requires one scale per output channel"
    weight = weight.detach().cpu()
    codes = torch.round(weight.float() / scale).to(torch.int16)
    assert codes.min() >= -(2 ** (bits - 1)) and codes.max() <= 2 ** (bits - 1) - 1
    unsigned = (codes + 8).to(torch.uint8)
    assert unsigned.shape[1] % 2 == 0
    packed = unsigned[:, 0::2] | (unsigned[:, 1::2] << 4)
    record = dict(
        packed=packed, scale=scale, shape=list(weight.shape), numerical_bits=bits, storage_bits=4
    )
    assert torch.equal(unpack_weight(record, weight.dtype), weight), (
        "Packed weight roundtrip failed"
    )
    return record


def unpack_weight(record, dtype=torch.bfloat16):
    packed = record["packed"]
    codes = (
        torch.stack([packed & 15, packed >> 4], dim=-1).reshape(record["shape"]).to(torch.int16) - 8
    )
    return (codes.float() * record["scale"].float()).to(dtype)


@torch.no_grad()
def restore_packed_layer(layer, record):
    for name, value in record.items():
        module = layer.get_submodule(name)
        module.weight.copy_(unpack_weight(value, module.weight.dtype).to(module.weight.device))
