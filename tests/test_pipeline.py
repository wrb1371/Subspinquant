import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from subspinquant.pipeline import prepare, restore
from subspinquant.storage import digest


def available():
    root = Path(os.environ.get("SPINQUANT_ROOT", "SpinQuant"))
    return torch.cuda.is_available() and (root / "train_utils/modeling_llama_quant.py").is_file()


@unittest.skipUnless(available(), "Requires CUDA and the SpinQuant checkout")
class PipelineTest(unittest.TestCase):
    def test_prepare_and_decode(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(
                model=root / "base",
                output=root / "run",
                train=root / "train.parquet",
                bits=4,
                k=8,
                steps=2,
                accum=1,
                length=64,
                gptq_samples=4,
                seed=0,
            )
            cfg = LlamaConfig(
                hidden_size=256,
                intermediate_size=512,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=1,
                vocab_size=128,
                tie_word_embeddings=True,
            )
            LlamaForCausalLM(cfg).save_pretrained(args.model)
            vocab = {str(i): i for i in range(128)}
            tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="0"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0").save_pretrained(
                args.model
            )
            pq.write_table(pa.table({"text": [" ".join(vocab)] * 8}), args.train)
            prepare(args)
            code = args.output / "deployment" / "layers" / "00.pt"
            initial = digest(code)
            prepare(args)
            self.assertEqual(digest(code), initial)
            graph = restore(args)
            with torch.no_grad():
                ids = torch.arange(8, device="cuda")[None]
                out = graph(input_ids=ids, use_cache=True)
                before = [(k.clone(), v.clone()) for k, v in out.past_key_values]
                after = graph(
                    input_ids=ids[:, -1:], past_key_values=out.past_key_values, use_cache=True
                )
                self.assertTrue(torch.isfinite(after.logits).all())
                for old, new in zip(before, after.past_key_values, strict=True):
                    for a, b in zip(old, new, strict=True):
                        self.assertTrue(torch.equal(a, b[..., :-1, :]))
            args.bits = 3
            with self.assertRaises(ValueError):
                prepare(args)
