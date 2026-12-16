from pathlib import Path

TASKS = {
    "boolq": (
        "super_glue/boolq/default.yaml",
        "aps/super_glue",
        "boolq",
        "validation",
        "acc",
        3270,
    ),
    "piqa": ("piqa/piqa.yaml", "ybisk/piqa", None, "validation", "acc", 1838),
    "social_iqa": ("siqa/siqa.yaml", "allenai/social_i_qa", None, "validation", "acc", 1954),
    "hellaswag": (
        "hellaswag/hellaswag.yaml",
        "Rowan/hellaswag",
        "default",
        "validation",
        "acc_norm",
        10042,
    ),
    "winogrande": (
        "winogrande/default.yaml",
        "allenai/winogrande",
        "winogrande_xl",
        "validation",
        "acc",
        1267,
    ),
    "arc_easy": ("arc/arc_easy.yaml", "allenai/ai2_arc", "ARC-Easy", "test", "acc_norm", 2376),
    "arc_challenge": (
        "arc/arc_challenge.yaml",
        "allenai/ai2_arc",
        "ARC-Challenge",
        "test",
        "acc_norm",
        1172,
    ),
    "openbookqa": (
        "openbookqa/openbookqa.yaml",
        "allenai/openbookqa",
        "main",
        "test",
        "acc_norm",
        500,
    ),
    "lambada_openai": (
        "lambada/lambada_openai.yaml",
        "EleutherAI/lambada_openai",
        "default",
        "test",
        "acc",
        5153,
    ),
}


def local_task(name, folder):
    import lm_eval
    from datasets import Dataset, DatasetDict
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.utils import load_yaml_config

    template, _, _, split, _, count = TASKS[name]
    cfg = load_yaml_config(str(Path(lm_eval.__file__).parent / "tasks" / template))
    cfg["num_fewshot"] = 0

    class OfflineTask(ConfigurableTask):
        def fewshot_docs(self):
            return []

        def download(self, dataset_kwargs=None):
            data = Dataset.from_parquet(str(folder / f"{name}.parquet"))
            if len(data) != count:
                raise ValueError(f"{name} requires the full {split} split")
            self.dataset = DatasetDict({split: data})

    return OfflineTask(config=cfg)


def score_tasks(graph, tokenizer, folder, batch_size):
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(
        pretrained=graph,
        tokenizer=tokenizer,
        backend="causal",
        batch_size=batch_size,
        max_length=2048,
        add_bos_token=False,
        device="cuda",
    )
    lm.get_model_info = lambda: dict(model_dtype=str(graph.dtype))
    scores = []
    for name, entry in TASKS.items():
        result = simple_evaluate(
            model=lm,
            tasks=[local_task(name, folder)],
            num_fewshot=0,
            batch_size=batch_size,
            log_samples=False,
            bootstrap_iters=0,
            apply_chat_template=False,
            random_seed=0,
            numpy_random_seed=1234,
            torch_random_seed=1234,
            fewshot_random_seed=1234,
        )
        score = result["results"][name][entry[4] + ",none"]
        print(name, entry[4], score, flush=True)
        scores.append(score)
    print("Avg9", sum(scores) / len(scores))
