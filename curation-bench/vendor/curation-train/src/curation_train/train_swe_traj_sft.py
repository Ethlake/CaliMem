"""SWE agent-trajectory SFT trainer for Qwen2.5-Coder-7B — one self-contained script.

Per-setup training script for the `(SWE-bench/SWE-smith-trajectories `ticks`,
Qwen2.5-Coder-7B-Instruct, SWE-bench-Verified agentic eval)` combo. It does NOT
import another setup's trainer; each setup owns its full recipe in one place
(copy `train_template.py` to add a setup).

The pool rows are full multi-turn agent *rollouts* (the `ticks` split: a
`system`/`user`/`assistant` chat log whose assistant turns embed bash actions as
triple-backtick fenced blocks — the format mini-SWE-agent parses). `messages` is
stored as a JSON string in the Arrow pool; the shared encoder `_normalize_messages`
already `json.loads`-es a string, so the OpenCodeInstruct encoder is reused as-is.

Recipe (adapted for long agentic trajectories + 7B + a small curation budget):
LoRA by default (full-FT of 7B over many long multi-turn sequences is memory-heavy
and the curation budget is small; LoRA keeps a vLLM-servable merged checkpoint),
lr 1e-5, cosine, bf16, AdamW, gradient checkpointing, 1 epoch, per_device 1 x
grad_accum 8, warmup_ratio 0.03. ``max_seq_len`` defaults to 16384 because agent
rollouts are long — a small cap truncates *before any assistant action* and the
encoder then drops the fully-masked row, silently shrinking the effective pool.

The target is an **instruct** model (Qwen2.5-Coder-7B-Instruct) with a native
ChatML chat template, so encoding uses the model's OWN chat template
(`tokenizer.apply_chat_template`) with assistant-only `-100` masking — matching
the ChatML format litellm/vLLM render the rollout prompts in at eval time.

Launch contract (config-json-driven — see runner.run_finetune):

    train_swe_traj_sft.py --config_json <path> --output_dir <dir>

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
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"

# --- The recipe (this script owns it). Override any key via config_json["extra"]. ---
TRAINING_ARGS: dict[str, Any] = dict(
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=1e-5,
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
    # Agent rollouts are long; 16384 keeps most trajectories whole. A too-small
    # cap truncates before any assistant action and the encoder drops the row.
    max_seq_len=16384,
    # LoRA by default — long-seq full-FT of 7B is memory-heavy and the budget is
    # small. Smoke / low-resource can shrink the cap & adapter via `extra`.
    use_lora=True,
    lora_r=64,
    lora_alpha=16,
    lora_dropout=0.05,
    lora_target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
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
    Robust for Qwen2.5 ChatML (and any HF chat template). For the `ticks` split
    the agent's bash actions are plain text inside the assistant content, so the
    whole assistant span (including the triple-backtick action) is supervised —
    no structured tool-call handling is needed.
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


def _force_greedy_generation_config(model: Any) -> None:
    """Persist greedy decoding so generation-based evals don't inherit a
    sampling generation_config from the base instruct model."""
    gc = getattr(model, "generation_config", None)
    if gc is not None:
        gc.do_sample, gc.temperature, gc.top_p, gc.top_k = False, None, None, None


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

    # encode_with_chat_template is quadratic per example: it re-renders and
    # re-tokenizes the whole growing prefix twice per assistant turn, and a SWE
    # trajectory has ~40 of them. Measured 2026-09-05 at 3.4 s/example single
    # process -> 4h40m just to tokenize 5,000 rows, with the GPU idle throughout.
    # Sharding the map is behaviour-identical (pure function of one example) and
    # the box has 255 cores. Capped at 32 so a shared node is not swamped.
    _nproc = min(32, max(1, (os.cpu_count() or 8) - 2), max(1, len(ds) // 64))
    train_dataset = ds.map(
        _encode, remove_columns=ds.column_names, desc="tokenize+mask",
        num_proc=_nproc if _nproc > 1 else None,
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
