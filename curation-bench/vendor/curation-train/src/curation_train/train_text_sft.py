"""Text instruction-tuning SFT trainer (LESS-style), e.g.:

    accelerate launch train_text_sft.py --config_json path/to/config.json \
        --output_dir path/to/out --num_train_epochs 1 ...

Full/LoRA SFT of a decoder LM on a curated instruction pool. The pool is an HF
Arrow dataset with a ``messages`` column (list of ``{role, content}`` turns) —
the text-domain analogue of the VLM ``{images, texts}`` pools. Formatting and
label masking follow the LESS/Tulu recipe (assistant-only supervision):

  <|user|>\n{content}\n<|assistant|>\n{content}</s>\n

Only assistant spans (incl. the trailing EOS) contribute to the loss; every
other token is masked to -100. By default we LoRA-train (paper config: r=128)
and **merge the adapter into the base weights before saving**, so the output
dir is a complete HF model that any downstream eval can load by path — matching
the VLM trainers' "output_dir is a loadable checkpoint" contract.

Config JSON keys (written by the benchmark's session._run_curation_train):
    data_path             : Arrow dataset dir (required)
    model_name_or_path    : base model (default: Llama-2-7B)
    max_seq_len           : truncation length (default: 512)
    use_lora              : bool (default: True)
    lora_r/lora_alpha/lora_dropout/lora_target_modules : LoRA config

TrainingArguments (lr, batch size, max_steps, ...) arrive as CLI flags, exactly
like the VLM trainers, so curation-train's runner dispatch is unchanged.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# transformers 4.57's @check_model_inputs wraps the Llama forward in a
# torch.compile trace that fails ("'float' object has no attribute 'meta'")
# under peft + gradient checkpointing. Run eager — fine for a 7B LoRA SFT.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch
from datasets import DatasetDict, concatenate_datasets, load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_TEXT_MODEL = "meta-llama/Llama-2-7b-hf"
LABEL_IGNORE = -100


@dataclass
class ScriptArguments:
    config_json: str = field(metadata={"help": "Path to JSON config file"})


def _normalize_messages(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, dict):
        value = [value]
    out: list[dict[str, str]] = []
    for turn in value:
        out.append({"role": str(turn["role"]), "content": str(turn["content"])})
    return out


def encode_with_messages_format(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_seq_len: int,
) -> dict[str, list[int]] | None:
    """Tulu-format a conversation and mask everything but assistant spans.

    Reimplements LESS's encode_with_messages_format: build the full prompt, then
    for every non-assistant message zero out (set to -100) its token span,
    computed by re-tokenizing message prefixes. Pure/CPU-testable.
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

    # Mask non-assistant spans by re-tokenizing message prefixes.
    for message_idx, message in enumerate(messages):
        if message["role"] == "assistant":
            continue
        if message_idx == 0:
            start_idx = 0
        else:
            prefix = "".join(_fmt(m) for m in messages[:message_idx])
            start_idx = tokenizer(
                prefix, return_tensors="pt", max_length=max_seq_len, truncation=True
            ).input_ids.shape[1]
        # End of this (non-assistant) message: include its "<|assistant|>\n"
        # header so only the assistant's *answer* tokens stay supervised.
        if message_idx < len(messages) - 1 and messages[message_idx + 1]["role"] == "assistant":
            prefix_with_header = (
                "".join(_fmt(m) for m in messages[: message_idx + 1]) + "<|assistant|>\n"
            )
        else:
            prefix_with_header = "".join(_fmt(m) for m in messages[: message_idx + 1])
        end_idx = tokenizer(
            prefix_with_header, return_tensors="pt", max_length=max_seq_len, truncation=True
        ).input_ids.shape[1]
        labels[:, start_idx:end_idx] = LABEL_IGNORE

    if (labels != LABEL_IGNORE).sum() == 0:
        return None  # nothing supervised (e.g. truncated before any answer)

    return {
        "input_ids": input_ids.flatten().tolist(),
        "labels": labels.flatten().tolist(),
        "attention_mask": tokenized.attention_mask.flatten().tolist(),
    }


def _load_pool(data_path: str):
    ds = load_from_disk(data_path)
    if isinstance(ds, DatasetDict):
        if "train" in ds:
            ds = ds["train"]
        else:
            ds = concatenate_datasets([ds[k] for k in sorted(ds.keys())])
    return ds


def _force_greedy_generation_config(model: Any) -> None:
    """Make the saved checkpoint default to greedy decoding.

    The base model's generation_config ships `do_sample=True, temperature=0.6`
    (Llama-2 defaults). Eval harnesses (open-instruct MMLU/BBH/TydiQA) request
    greedy via `generate(temperature=0)`, which transformers 4.57 rejects when
    `do_sample=True` ("temperature (=0) has to be strictly positive") — making
    every generation throw and return empty. Persisting a greedy config avoids
    that conflict for any downstream generation-based eval.
    """
    gc = getattr(model, "generation_config", None)
    if gc is None:
        return
    gc.do_sample = False
    gc.temperature = None
    gc.top_p = None


def main() -> None:
    parser = HfArgumentParser((ScriptArguments, TrainingArguments))
    script_args, training_args = parser.parse_args_into_dataclasses(
        return_remaining_strings=False
    )

    config = json.loads(Path(script_args.config_json).read_text())
    # runner.py writes {method, data_path, model_name_or_path, extra} and nests every
    # task-declared recipe knob under `extra`, but every lookup below read the TOP
    # level only -- so a task's `extra: {lora_alpha: ..., max_seq_len: ...}` was
    # silently dropped. Same failure as the per_device_train_batch_size bug fixed
    # 2026-09-05, on exactly the keys the runner does NOT promote to CLI flags
    # (_ALLOWED_OVERRIDES). Flatten `extra` over the top level; it is the more
    # specific block, so it wins on a collision.
    config = {**config, **(config.get("extra") or {})}
    data_path = config["data_path"]
    model_name = config.get("model_name_or_path", DEFAULT_TEXT_MODEL)
    max_seq_len = int(config.get("max_seq_len", 512))
    use_lora = bool(config.get("use_lora", True))

    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    logger.info("Loading model: %s", model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch_dtype, attn_implementation="sdpa"
    )
    model.config.use_cache = False

    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=int(config.get("lora_r", 128)),
            # LoRA scales its update by alpha/r. The old default alpha=1 against
            # r=128 gave 1/128 = 0.0078: 512x below the LESS recipe (r=128,
            # alpha=512 -> 4.0) and ~130x below peft's own alpha=r convention.
            # Measured on the 2026-09-05 plain arm (run 20260905T162919): after a
            # full epoch on 13,500 rows the merged attention weights had moved
            # 1.2e-4..1.6e-3 relative to base, 70.6% of BBH generations were
            # byte-identical to the base model's, and MMLU moved 0.015pp -- so no
            # curation choice could register at all, and the seeded-random arm
            # scored 0.3pp BELOW the untuned base. Scores from before this change
            # are not comparable with scores after it.
            lora_alpha=int(config.get("lora_alpha", 512)),
            lora_dropout=float(config.get("lora_dropout", 0.1)),
            target_modules=list(
                config.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
            ),
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    if training_args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    logger.info("Loading pool from: %s", data_path)
    ds = _load_pool(data_path)

    def _encode(example: dict[str, Any]) -> dict[str, Any]:
        enc = encode_with_messages_format(example["messages"], tokenizer, max_seq_len)
        if enc is None:
            return {"input_ids": [], "labels": [], "attention_mask": []}
        return enc

    train_dataset = ds.map(
        _encode, remove_columns=ds.column_names, desc="tokenize+mask"
    ).filter(lambda ex: len(ex["input_ids"]) > 0)

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=model, label_pad_token_id=LABEL_IGNORE, padding="longest"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
    )
    trainer.train()

    output_dir = training_args.output_dir
    if use_lora:
        # Merge LoRA into base weights so the output dir is a complete, loadable
        # HF model (downstream eval loads it by path, like the VLM checkpoints).
        logger.info("Merging LoRA adapter into base weights")
        merged = model.merge_and_unload()
        _force_greedy_generation_config(merged)
        merged.save_pretrained(output_dir, safe_serialization=True)
    else:
        _force_greedy_generation_config(trainer.model)
        trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    logger.info("Training complete. Model saved to %s", output_dir)


if __name__ == "__main__":
    main()
