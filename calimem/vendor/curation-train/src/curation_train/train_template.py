"""TEMPLATE — copy this to add a new per-setup training script.

Convention: **one self-contained training script per setup** (a setup is a
`(raw dataset, training code, eval benchmarks)` combo). Do not import another
setup's trainer; copy this file, rename it `train_<setup>.py`, and edit the
recipe + encoding for your setup. See
`docs/guides/adding-a-curation-combo.md` for the full checklist.

To wire it up (one line in `runner.py`):
  * add an alias group + `return "<setup>"` in `_resolve_method`, and
  * an `elif method == "<setup>":` branch that sets
    `train_script = str(_PKG_DIR / "train_<setup>.py")` and `fixed_args = None`
    (config-json-driven — this script owns its recipe).

Launch contract (provided by runner.run_finetune):
    train_<setup>.py --config_json <path> --output_dir <dir>
  config_json = {method, data_path, model_name_or_path, extra:{...}}
  `extra` carries per-task overrides (from the task YAML's
  `training_config.extra`, e.g. learning_rate / num_train_epochs / max_seq_len /
  max_steps / use_lora) merged over the defaults below.

Output contract: write a complete, loadable HF model to output_dir (merge LoRA
first if used) — the runner's success check looks for
`model*.safetensors` / `adapter_model.safetensors` / `pytorch_model.bin`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # eager: avoid 4.57 compile trace issues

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
DEFAULT_MODEL = "<org>/<your-base-model>"  # EDIT

# === EDIT: your setup's recipe. TrainingArguments-typed knobs go in TRAINING_ARGS;
# non-TrainingArguments knobs go in SCRIPT_DEFAULTS. Any key is overridable via
# the task YAML's training_config.extra. ===
TRAINING_ARGS: dict[str, Any] = dict(
    num_train_epochs=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=5e-6,
    warmup_ratio=0.03,
    lr_scheduler_type="linear",
    bf16=True,
    optim="adamw_torch_fused",
    gradient_checkpointing=True,
    save_strategy="no",
    report_to="none",
    remove_unused_columns=False,
    logging_steps=1,
)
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
    targs, scfg = dict(TRAINING_ARGS), dict(SCRIPT_DEFAULTS)
    for key, value in (extra or {}).items():
        (scfg if key in SCRIPT_ONLY else targs)[key] = value
    return targs, scfg


def _load_pool(data_path: str):
    ds = load_from_disk(data_path)
    if isinstance(ds, DatasetDict):
        ds = ds["train"] if "train" in ds else concatenate_datasets(
            [ds[k] for k in sorted(ds.keys())]
        )
    return ds


def encode_example(example: dict[str, Any], tokenizer: Any, max_seq_len: int) -> dict[str, list[int]] | None:
    """EDIT: turn one pool row into {input_ids, labels, attention_mask}.

    Mask non-supervised tokens to LABEL_IGNORE (-100). For instruction tuning,
    supervise only assistant spans. (See train_tulu3_sft.encode_with_tulu_format
    for a complete chat-format + assistant-only-masking implementation to copy.)
    """
    raise NotImplementedError("implement encode_example for your setup")


def _force_greedy_generation_config(model: Any) -> None:
    gc = getattr(model, "generation_config", None)
    if gc is not None:
        gc.do_sample, gc.temperature, gc.top_p = False, None, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config_json", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    config = json.loads(Path(args.config_json).read_text())
    model_name = config.get("model_name_or_path", DEFAULT_MODEL)
    targs_kw, scfg = _split_recipe(config.get("extra") or {})
    max_seq_len = int(scfg["max_seq_len"])
    use_lora = bool(scfg["use_lora"])

    training_args = TrainingArguments(output_dir=args.output_dir, **targs_kw)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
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
    if training_args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    ds = _load_pool(config["data_path"])
    train_dataset = ds.map(
        lambda ex: encode_example(ex, tokenizer, max_seq_len) or {"input_ids": [], "labels": [], "attention_mask": []},
        remove_columns=ds.column_names, desc="tokenize+mask",
    ).filter(lambda ex: len(ex["input_ids"]) > 0)

    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, model=model, label_pad_token_id=LABEL_IGNORE, padding="longest"
        ),
    )
    trainer.train()

    if use_lora:
        merged = model.merge_and_unload()
        _force_greedy_generation_config(merged)
        merged.save_pretrained(args.output_dir, safe_serialization=True)
    else:
        _force_greedy_generation_config(trainer.model)
        trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
