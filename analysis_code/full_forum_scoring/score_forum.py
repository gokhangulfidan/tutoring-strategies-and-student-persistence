from __future__ import annotations
import argparse
import csv
import gzip
from itertools import islice
import os
import random
import re
from pathlib import Path
from typing import Any
import pandas as pd
import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
csv.field_size_limit(16 * 1024 * 1024)
LABELS = [
    "cognitive_scaffolding",
    "affective_support",
    "metacognitive_support",
    "direct_guidance",
    "regarding_tutoring",
]
META = [
    "source_row",
    "thread_id",
    "post_order",
    "ts_created",
    "author_account_id",
    "author_role",
    "status",
]
PROBS = ["prob_" + l for l in LABELS]
LORA_TARGET_PATTERN = r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"


def role(name):
    if name == "Student":
        return name
    match = re.fullmatch(r"(PT|ET)\s*<\s*\d+\s*>", name)
    require(match, "Unexpected row role")
    return "Peer Tutor" if match[1] == "PT" else "Expert Tutor"


def metadata(i, row):
    return [
        str(i),
        row["id"],
        row["id2"],
        row["ts_created"],
        row["useraccount_id"],
        role(row["name"]),
        "scored" if row["content"].strip() else "missing_text",
    ]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def no_vision_inputs(batch: dict[str, Any]) -> None:
    prohibited = {
        "pixel_values",
        "images",
        "aspect_ratio_ids",
        "aspect_ratio_mask",
        "cross_attention_mask",
    }
    require(
        not (prohibited & set(batch)), "vision input detected in text-only experiment"
    )


def language_last_hidden(model: Any, batch: dict[str, Any]) -> Any:
    no_vision_inputs(batch)
    output = model(**batch, use_cache=False, return_dict=True)
    require(
        hasattr(output, "last_hidden_state"),
        "language model did not return last_hidden_state",
    )
    return output.last_hidden_state


def validate_trainable_names(names: list[str]) -> None:
    require(names, "no trainable LoRA parameters")
    allowed_projection = re.compile(
        r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(lora_A|lora_B).*", re.I
    )
    for name in names:
        require("vision" not in name.lower(), f"vision parameter is trainable: {name}")
        require(
            allowed_projection.fullmatch(name) is not None,
            f"unexpected trainable parameter: {name}",
        )


def tokenize_frames(
    tokenizer: Any, frames: dict[str, pd.DataFrame]
) -> dict[str, dict[str, Any]]:
    result = {}
    for split, frame in frames.items():
        encoded = tokenizer(
            frame.response.tolist(),
            truncation=True,
            max_length=256,
            padding=False,
            add_special_tokens=True,
        )
        no_vision_inputs(dict(encoded))
        result[split] = encoded
    return result


def load_lora_language_model(snapshot: Path) -> tuple[Any, Any]:
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, LlamaModel

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    if tokenizer.pad_token_id is None:
        require(
            tokenizer.eos_token_id is not None,
            "tokenizer has neither pad nor EOS token",
        )
        tokenizer.pad_token = tokenizer.eos_token
    base = LlamaModel.from_pretrained(
        str(snapshot),
        torch_dtype=compute_dtype,
        device_map={"": torch.cuda.current_device()},
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    module_names = {name for name, _ in base.named_modules()}
    for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
        require(
            any(name.endswith(f"self_attn.{projection}") for name in module_names),
            f"cached Llama architecture lacks self-attention {projection}",
        )
    base.config.use_cache = False
    base.config.pad_token_id = tokenizer.pad_token_id
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=LORA_TARGET_PATTERN,
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    model = get_peft_model(base, lora)
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    validate_trainable_names(trainable)
    return model, tokenizer


def reset_seeds(seed: int) -> None:
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def masked_mean_pool(last_hidden_state: Any, attention_mask: Any) -> Any:
    if isinstance(last_hidden_state, np.ndarray):
        mask = np.expand_dims(np.asarray(attention_mask), -1).astype(
            last_hidden_state.dtype
        )
        return (last_hidden_state * mask).sum(axis=1) / np.maximum(
            mask.sum(axis=1), 1.0
        )
    mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
    denominator = mask.sum(dim=1).clamp_min(1.0)
    return (last_hidden_state * mask).sum(dim=1) / denominator


class EncodedDataset:
    def __init__(
        self, encodings: dict[str, list[list[int]]], labels: np.ndarray | None = None
    ):
        self.encodings, self.labels = encodings, labels

    def __len__(self) -> int:
        return len(next(iter(self.encodings.values())))

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: value[index] for key, value in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[index]
        return item


def collator(tokenizer: Any):
    import torch

    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        labels = None
        if "labels" in items[0]:
            labels = torch.as_tensor(
                np.stack([item.pop("labels") for item in items]), dtype=torch.float32
            )
        batch = tokenizer.pad(items, padding=True, return_tensors="pt")
        if labels is not None:
            batch["labels"] = labels
        return batch

    return collate


def loader(
    dataset: EncodedDataset,
    tokenizer: Any,
    batch_size: int,
    shuffle: bool,
    seed: int,
    workers: int,
):
    import torch
    from torch.utils.data import DataLoader

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=workers,
        pin_memory=True,
        collate_fn=collator(tokenizer),
    )


def head_probabilities(
    head: Any, matrix: np.ndarray, batch_size: int = 1024
) -> np.ndarray:
    import torch

    head.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(matrix), batch_size):
            values = torch.from_numpy(matrix[start : start + batch_size]).cuda(
                non_blocking=True
            )
            chunks.append(torch.sigmoid(head(values)).cpu().numpy())
    return np.concatenate(chunks)


class Scorer:
    def __init__(self, snapshot, adapter, head):
        import torch
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file

        require(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "A BF16-capable CUDA device is required",
        )
        reset_seeds(42)
        self.encoder, self.tokenizer = load_lora_language_model(
            snapshot.resolve(strict=True)
        )
        weights = load_file(str(adapter / "adapter_model.safetensors"))
        require(
            set(weights) == set(get_peft_model_state_dict(self.encoder)),
            "Adapter keys differ",
        )
        result = set_peft_model_state_dict(self.encoder, weights)
        require(not result.unexpected_keys, "Unexpected adapter weights")
        self.encoder.requires_grad_(False).eval()
        stored = torch.load(head, map_location="cpu", weights_only=True)
        require(
            stored["output_dimension"] == len(LABELS), "Unexpected output dimension"
        )
        self.head = torch.nn.Linear(
            stored["input_dimension"], stored["output_dimension"]
        )
        self.head.load_state_dict(stored["state_dict"], strict=True)
        self.head.cuda().eval()

    def predict(self, texts):
        import torch

        if not texts:
            return np.empty((0, len(LABELS)), dtype=np.float32)
        tok = tokenize_frames(
            self.tokenizer, {"input": pd.DataFrame({"response": texts})}
        )["input"]

        batches = loader(EncodedDataset(tok), self.tokenizer, 8, False, 42, 0)
        matrices = []
        with torch.inference_mode():
            for batch in batches:
                batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    hidden = language_last_hidden(self.encoder, batch)
                    pooled = masked_mean_pool(hidden, batch["attention_mask"])
                matrices.append(pooled.float().cpu().numpy())
        probabilities = head_probabilities(
            self.head, np.concatenate(matrices), batch_size=1024
        )
        require(
            probabilities.shape == (len(texts), len(LABELS))
            and np.isfinite(probabilities).all()
            and ((probabilities >= 0) & (probabilities <= 1)).all(),
            "Invalid classifier outputs",
        )
        return probabilities


def score_forum(scorer, forum, path):
    with forum.open(encoding="utf-8-sig", newline="") as data, gzip.open(
        path, "xt", encoding="utf-8", newline="", compresslevel=2
    ) as out:
        reader = csv.DictReader(data, strict=True)
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(META + PROBS)
        offset = 0
        while block := list(islice(reader, 4096)):
            texts = [r["content"] for r in block if r["content"].strip()]
            probabilities = iter(scorer.predict(texts))
            for i, r in enumerate(block, offset):
                meta = metadata(i, r)
                if meta[-1] == "scored":
                    p = next(probabilities)
                    values = [float(x) for x in p]
                else:
                    values = [""] * len(LABELS)
                writer.writerow(meta + values)
            require(next(probabilities, None) is None, "Extra forecasts")
            offset += len(block)
    return offset


def main():
    parser = argparse.ArgumentParser()
    for key in (
        "forum_csv",
        "llama_snapshot",
        "adapter_directory",
        "linear_head",
        "output_csv_gz",
    ):
        parser.add_argument(key, type=Path)
    parser.add_argument("--validation-csv", type=Path)
    args = parser.parse_args()
    scorer = Scorer(
        args.llama_snapshot,
        args.adapter_directory,
        args.linear_head,
    )
    if args.validation_csv:
        valid = pd.read_csv(args.validation_csv, keep_default_na=False)
        p = scorer.predict(valid.response.tolist())
        with args.output_csv_gz.with_suffix(".validation.npy").open("xb") as f:
            np.save(f, p)
    score_forum(scorer, args.forum_csv, args.output_csv_gz)


if __name__ == "__main__":
    main()
    