"""OpenCodeInstruct SFT trainer for Qwen2.5-Coder — one self-contained script.

Per-setup training script for the `(nvidia/OpenCodeInstruct, Qwen2.5-Coder-Instruct,
code-benchmark eval)` combo. It does NOT import another setup's trainer; each
setup owns its full recipe in one place (copy `train_template.py` to add a setup).

Recipe (adapted from OpenCodeInstruct, arXiv 2504.04030, for a small curation
budget): lr 5e-6, cosine schedule, max_seq_len 2048, bf16, AdamW, gradient
checkpointing, 3 epochs. The paper's effective batch (2048) exceeds a 1K
curation pool, so the default effective batch here is per_device 1 x grad_accum
16; the paper's "100 warmup steps" would exceed a short run, so warmup_ratio
0.03 is used instead. Full FT by default with a `use_lora` toggle (r=128) for
smoke / low-resource runs.

The target is an **instruct** model (Qwen2.5-Coder-*-Instruct) with a native
ChatML chat template, so encoding uses the model's OWN chat template
(`tokenizer.apply_chat_template`) with assistant-only `-100` masking — matching
the format the code-domain eval prompts the model with.

Launch contract (config-json-driven — see runner.run_finetune):

    train_opencode_sft.py --config_json <path> --output_dir <dir>

`config_json` = {method, data_path, model_name_or_path, extra:{...}}. `extra`
overrides any default below (learning_rate, num_train_epochs,
gradient_accumulation_steps, max_seq_len, use_lora, max_steps, ...); the smoke
task shrinks the recipe through it. The output dir is a complete, loadable HF
model (LoRA merged before saving) with a greedy generation_config persisted.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # eager: avoid 4.57 compile-trace issues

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
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# --- The recipe (this script owns it). Override any key via config_json["extra"]. ---
TRAINING_ARGS: dict[str, Any] = dict(
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=5e-6,
    weight_decay=0.0,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    bf16=True,
    optim="adamw_torch_fused",
    gradient_checkpointing=True,
    dataloader_num_workers=2,
    save_strategy="no",
    report_to="none",
    remove_unused_columns=False,
    logging_steps=1,
)
SCRIPT_DEFAULTS: dict[str, Any] = dict(
    max_seq_len=2048,
    # Bit-identical checkpoints from identical data, for +13% wall-clock. Off by
    # default. Worth it only where the metric is coarse enough that training
    # nondeterminism shows: 442 binary pass@1 problems gave a 0.97pp composite
    # floor here, as large as the effect being measured.
    deterministic=False,
    use_lora=False,
    lora_r=128,
    lora_alpha=16,
    lora_dropout=0.05,
    lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
SCRIPT_ONLY = set(SCRIPT_DEFAULTS)


def _split_recipe(extra: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge `extra` over defaults, split into (TrainingArguments, script) knobs."""
    targs, scfg = dict(TRAINING_ARGS), dict(SCRIPT_DEFAULTS)
    for key, value in (extra or {}).items():
        (scfg if key in SCRIPT_ONLY else targs)[key] = value
    return targs, scfg


def _normalize_messages(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, dict):
        value = [value]
    return [{"role": str(t["role"]), "content": str(t["content"])} for t in value]


def encode_with_chat_template(
    messages: list[dict[str, str]], tokenizer: Any, max_seq_len: int
) -> dict[str, list[int]] | None:
    """Render with the model's native chat template + assistant-only masking.

    Tokens are produced by ``tokenizer.apply_chat_template``; everything outside
    an assistant turn (system/user text and each assistant header) is masked to
    -100 by re-tokenizing the prefix before the assistant content
    (``add_generation_prompt=True``) and the prefix through the assistant turn.
    Robust for Qwen2.5 ChatML (and any HF chat template).
    """
    messages = _normalize_messages(messages)
    if not messages:
        return None

    input_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False,
        max_length=max_seq_len, truncation=True,
    )
    labels = [LABEL_IGNORE] * len(input_ids)

    for idx, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix_ids = tokenizer.apply_chat_template(
            messages[:idx], tokenize=True, add_generation_prompt=True,
            max_length=max_seq_len, truncation=True,
        )
        through_ids = tokenizer.apply_chat_template(
            messages[: idx + 1], tokenize=True, add_generation_prompt=False,
            max_length=max_seq_len, truncation=True,
        )
        start = min(len(prefix_ids), len(input_ids))
        end = min(len(through_ids), len(input_ids))
        for j in range(start, end):
            labels[j] = input_ids[j]

    if all(lab == LABEL_IGNORE for lab in labels):
        return None  # truncated before any assistant answer

    return {
        "input_ids": list(input_ids),
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
    }


def _load_pool(data_path: str):
    ds = load_from_disk(data_path)
    if isinstance(ds, DatasetDict):
        ds = ds["train"] if "train" in ds else concatenate_datasets(
            [ds[k] for k in sorted(ds.keys())]
        )
    return ds


def _force_greedy_generation_config(model: Any, tokenizer: Any = None) -> None:
    """Persist greedy decoding so generation-based code evals don't inherit a
    sampling generation_config from the base instruct model.

    Also make the chat template's turn terminator a stop token. The Qwen2.5-Coder
    BASE model's eos is ``<|endoftext|>`` while its ChatML template ends every turn
    with ``<|im_end|>``, so a base model tuned on that template emits a terminator
    generation would never stop on. No-op for the instruct model, whose eos already
    is ``<|im_end|>``.
    """
    gc = getattr(model, "generation_config", None)
    if gc is None:
        return
    gc.do_sample, gc.temperature, gc.top_p, gc.top_k = False, None, None, None
    if tokenizer is None:
        return
    turn_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if turn_end is None or turn_end == tokenizer.unk_token_id:
        return
    eos = gc.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    if turn_end not in eos:
        gc.eos_token_id = eos + [turn_end]
        logger.info("added <|im_end|> (%d) to generation_config.eos_token_id", turn_end)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config_json", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    config = json.loads(Path(args.config_json).read_text())
    data_path = config["data_path"]
    model_name = config.get("model_name_or_path", DEFAULT_MODEL)
    targs_kw, scfg = _split_recipe(config.get("extra") or {})
    if scfg["deterministic"]:
        # CUBLAS_WORKSPACE_CONFIG must be set before the first cuBLAS handle; the
        # profile sets it too, this is the fallback for a direct invocation.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        logger.info("deterministic training ON (CUBLAS_WORKSPACE_CONFIG=%s)",
                    os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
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
                task_type=TaskType.CAUSAL_LM, inference_mode=False,
                r=int(scfg["lora_r"]), lora_alpha=int(scfg["lora_alpha"]),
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
        enc = encode_with_chat_template(example["messages"], tokenizer, max_seq_len)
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
        _force_greedy_generation_config(merged, tokenizer)
        merged.save_pretrained(args.output_dir, safe_serialization=True)
    else:
        _force_greedy_generation_config(trainer.model, tokenizer)
        trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info("Training complete. Model saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
