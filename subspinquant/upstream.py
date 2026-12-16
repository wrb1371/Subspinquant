import os
import sys
from importlib import import_module
from pathlib import Path


def spinquant_path():
    root = (
        Path(os.environ.get("SPINQUANT_ROOT", Path(__file__).resolve().parents[1] / "SpinQuant"))
        .expanduser()
        .resolve()
    )
    if not (root / "train_utils/modeling_llama_quant.py").is_file():
        raise FileNotFoundError(
            "Set SPINQUANT_ROOT to the SpinQuant checkout or clone it into ./SpinQuant"
        )
    return root


sys.path[:0] = [str(Path(__file__).resolve().parent / "kernels"), str(spinquant_path())]

ActQuantWrapper = import_module("utils.quant_utils").ActQuantWrapper
ActQuantizer = import_module("utils.quant_utils").ActQuantizer
GPTQ = import_module("eval_utils.gptq_utils").GPTQ
LlamaForCausalLM = import_module("train_utils.modeling_llama_quant").LlamaForCausalLM
QKRotationWrapper = import_module("train_utils.apply_r3_r4").QKRotationWrapper
QuantizeLinear = import_module("train_utils.quant_linear").QuantizeLinear
SGDG = import_module("train_utils.optimizer").SGDG
WeightQuantizer = import_module("utils.quant_utils").WeightQuantizer
find_qlayers = import_module("utils.quant_utils").find_qlayers
parser_gen = import_module("utils.process_args").parser_gen
prepare_model = import_module("train_utils.main").prepare_model
random_hadamard_matrix = import_module("utils.hadamard_utils").random_hadamard_matrix
