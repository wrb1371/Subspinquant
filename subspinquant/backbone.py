import sys

import torch
from torch import nn

from .upstream import LlamaForCausalLM, parser_gen, prepare_model


def head_width(config):
    width = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    if width * config.num_attention_heads != config.hidden_size:
        raise ValueError(
            "legacy Llama projection requires hidden size to equal Q heads times head width"
        )
    if config.num_attention_heads % config.num_key_value_heads or width & (width - 1):
        raise ValueError("unsupported KV head mapping or non-power-of-two head width")
    return width


def untie_for_preprocess(model):

    tokens, logits = model.model.embed_tokens.weight, model.lm_head.weight
    was_shared = tokens.untyped_storage().data_ptr() == logits.untyped_storage().data_ptr()
    if bool(model.config.tie_word_embeddings) != was_shared:
        raise ValueError("loaded embedding/head storage disagrees with the official configuration")
    extra = 0
    if was_shared:
        model.lm_head.weight = nn.Parameter(
            logits.detach().clone(), requires_grad=logits.requires_grad
        )
        model.config.tie_word_embeddings = False
        extra = logits.numel() * logits.element_size()
    assert model.lm_head.weight.untyped_storage().data_ptr() != tokens.untyped_storage().data_ptr()
    return dict(source_storage_tied=was_shared, deployment_storage_tied=False, extra_bytes=extra)


def quant_args(bits, width):
    original = sys.argv
    try:
        sys.argv = [original[0]]
        args, _ = parser_gen()
    finally:
        sys.argv = original
    args.w_bits = 16
    args.a_bits = args.k_bits = args.v_bits = bits
    args.w_clip = args.a_asym = args.k_asym = args.v_asym = True
    args.k_groupsize = args.v_groupsize = width
    return args


def load_base(name, bits):
    base = LlamaForCausalLM.from_pretrained(
        str(name), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    if (
        base.config.model_type != "llama"
        or base.config.attention_bias
        or getattr(base.config, "mlp_bias", False)
    ):
        raise ValueError("Expected a Llama checkpoint with bias-free projections")
    untie_for_preprocess(base)
    base = prepare_model(quant_args(bits, head_width(base.config)), base)
    base.requires_grad_(False)
    base.config.use_cache = False
    return base
