"""Tülu-3 SFT trainer for OLMo-2 — one self-contained script for one setup.

This is the per-setup training script for the `(tulu-3-sft-mixture, OLMo-2,
Tülu-3 dev eval)` combo. It deliberately does NOT import the LESS trainer
(`train_text_sft.py`): each setup owns its full recipe in one place. To add a new
setup, copy `train_template.py` (the documented skeleton this follows) instead.

Recipe (Tülu-3-faithful; paper https://arxiv.org/pdf/2411.15124): full
fine-tuning, lr 5e-6, 2 epochs, max_seq_len 4096, linear schedule + 0.03 warmup,
bf16, gradient checkpointing, Tülu chat format with assistant-only `-100`
masking. A `use_lora` toggle (r=128) is provided for resource-limited runs.

Launch contract (config-json-driven — see runner.run_finetune):

    train_tulu3_sft.py --config_json <path> --output_dir <dir>

`config_json` = {method, data_path, model_name_or_path, extra:{...}}. The `extra`
block overrides any default below (e.g. {learning_rate, num_train_epochs,
gradient_accumulation_steps, max_seq_len, use_lora, max_steps}); the smoke task
uses it to shrink the recipe. The output dir is a complete, loadable HF model
(LoRA is merged before saving) with a greedy generation_config persisted.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

# transformers 4.57's @check_model_inputs wraps the forward in a torch.compile
# trace that fails under gradient checkpointing (and peft). Run eager.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch
from datasets import DatasetDict, concatenate_datasets, load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LABEL_IGNORE = -100
DEFAULT_MODEL = "allenai/OLMo-2-0425-1B"

# --- The recipe (this script owns it). Override any key via config_json["extra"]. ---
# TrainingArguments-typed defaults (Tülu-3-faithful). Effective batch defaults to
# per_device 1 x grad_accum 128 ~ the paper's 128 (single-GPU-runnable; raise GPUs
# or lower grad_accum via `extra` for speed). The smoke task shrinks these.
TRAINING_ARGS: dict[str, Any] = dict(
    num_train_epochs=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=128,
    learning_rate=5e-6,
    weight_decay=0.0,
    warmup_ratio=0.03,
    lr_scheduler_type="linear",
    bf16=True,
    optim="adamw_torch_fused",
    gradient_checkpointing=True,
    dataloader_num_workers=2,
    save_strategy="no",
    report_to="none",
    remove_unused_columns=False,
    logging_steps=1,
)
# Script-only (non-TrainingArguments) recipe knobs.
SCRIPT_DEFAULTS: dict[str, Any] = dict(
    max_seq_len=4096,
    use_lora=False,
    lora_r=128,
    lora_alpha=1,
    lora_dropout=0.1,
    lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
SCRIPT_ONLY = set(SCRIPT_DEFAULTS)


def _split_recipe(extra: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge `extra` over defaults, split into (TrainingArguments, script) knobs."""
    targs = dict(TRAINING_ARGS)
    scfg = dict(SCRIPT_DEFAULTS)
    for key, value in (extra or {}).items():
        if key in SCRIPT_ONLY:
            scfg[key] = value
        else:
            targs[key] = value
    return targs, scfg


def _normalize_messages(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, dict):
        value = [value]
    return [{"role": str(t["role"]), "content": str(t["content"])} for t in value]


def encode_with_tulu_format(
    messages: list[dict[str, str]], tokenizer: Any, max_seq_len: int
) -> dict[str, list[int]] | None:
    """Tülu chat format + assistant-only label masking (self-contained).

    Builds ``<|user|>\\n{content}\\n<|assistant|>\\n{content}{eos}\\n`` and masks
    every non-assistant token (incl. each ``<|assistant|>\\n`` header) to -100 by
    re-tokenizing message prefixes. This is exactly the format OLMo-2 SFT expects
    (the base model ships no chat template; role markers are literal text).
    """
    messages = _normalize_messages(messages)
    if not messages:
        return None

    def _fmt(msg: dict[str, str]) -> str:
        role = msg["role"]
        if role == "system":
            return "<|system|>\n" + msg["content"].strip() + "\n"
        if role == "user":
            return "<|user|>\n" + msg["content"].strip() + "\n"
        if role == "assistant":
            return "<|assistant|>\n" + msg["content"].strip() + tokenizer.eos_token + "\n"
        raise ValueError(f"unknown role: {role!r}")

    example_text = "".join(_fmt(m) for m in messages)
    tokenized = tokenizer(
        example_text, return_tensors="pt", max_length=max_seq_len, truncation=True
    )
    input_ids = tokenized.input_ids
    labels = input_ids.clone()

    for idx, message in enumerate(messages):
        if message["role"] == "assistant":
            continue
        if idx == 0:
            start = 0
        else:
            prefix = "".join(_fmt(m) for m in messages[:idx])
            start = tokenizer(
                prefix, return_tensors="pt", max_length=max_seq_len, truncation=True
            ).input_ids.shape[1]
        if idx < len(messages) - 1 and messages[idx + 1]["role"] == "assistant":
            prefix_with_header = (
                "".join(_fmt(m) for m in messages[: idx + 1]) + "<|assistant|>\n"
            )
        else:
            prefix_with_header = "".join(_fmt(m) for m in messages[: idx + 1])
        end = tokenizer(
            prefix_with_header, return_tensors="pt", max_length=max_seq_len, truncation=True
        ).input_ids.shape[1]
        labels[:, start:end] = LABEL_IGNORE

    if (labels != LABEL_IGNORE).sum() == 0:
        return None  # truncated before any assistant answer

    return {
        "input_ids": input_ids.flatten().tolist(),
        "labels": labels.flatten().tolist(),
        "attention_mask": tokenized.attention_mask.flatten().tolist(),
    }


def _load_pool(data_path: str):
    ds = load_from_disk(data_path)
    if isinstance(ds, DatasetDict):
        ds = ds["train"] if "train" in ds else concatenate_datasets(
            [ds[k] for k in sorted(ds.keys())]
        )
    return ds


def _force_greedy_generation_config(model: Any) -> None:
    """Persist greedy decoding so generation-based evals (greedy) don't conflict
    with a sampling generation_config inherited from the base model."""
    gc = getattr(model, "generation_config", None)
    if gc is None:
        return
    gc.do_sample = False
    gc.temperature = None
    gc.top_p = None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config_json", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    config = json.loads(Path(args.config_json).read_text())
    data_path = config["data_path"]
    model_name = config.get("model_name_or_path", DEFAULT_MODEL)
    targs_kw, scfg = _split_recipe(config.get("extra") or {})
    max_seq_len = int(scfg["max_seq_len"])
    use_lora = bool(scfg["use_lora"])

    training_args = TrainingArguments(output_dir=args.output_dir, **targs_kw)

    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    logger.info("Loading model: %s (use_lora=%s, max_seq_len=%d)", model_name, use_lora, max_seq_len)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch_dtype, attn_implementation="sdpa"
    )
    model.config.use_cache = False

    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                r=int(scfg["lora_r"]),
                lora_alpha=int(scfg["lora_alpha"]),
                lora_dropout=float(scfg["lora_dropout"]),
                target_modules=list(scfg["lora_target_modules"]),
            ),
        )
        model.print_trainable_parameters()

    if training_args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    logger.info("Loading pool from: %s", data_path)
    ds = _load_pool(data_path)

    def _encode(example: dict[str, Any]) -> dict[str, Any]:
        enc = encode_with_tulu_format(example["messages"], tokenizer, max_seq_len)
        return enc or {"input_ids": [], "labels": [], "attention_mask": []}

    train_dataset = ds.map(
        _encode, remove_columns=ds.column_names, desc="tokenize+mask"
    ).filter(lambda ex: len(ex["input_ids"]) > 0)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, model=model, label_pad_token_id=LABEL_IGNORE, padding="longest"
        ),
    )
    trainer.train()

    if use_lora:
        logger.info("Merging LoRA adapter into base weights")
        merged = model.merge_and_unload()
        _force_greedy_generation_config(merged)
        merged.save_pretrained(args.output_dir, safe_serialization=True)
    else:
        _force_greedy_generation_config(trainer.model)
        trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info("Training complete. Model saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
