#!/usr/bin/env python3
"""Precompute fused per-example embeddings for curation-bench.

Each example is embedded by pooling a hidden-state layer from a full LLaVA-1.5
forward pass over ``(image + conversation)``. The representation is
post-projector, post-fusion, and fully contextualized — the closest cheap proxy
to *how this model represents this example*, and a single fused vector (no
image/text separation).

Input construction mirrors the training entrypoint
(``curation_train/train_llava15.py``) exactly: same image square-padding, same
chat template (with EOS), same processor call, same 2048-token cap. The model is
the frozen checkpoint the benchmark finetunes from, so the whole pool + eval sets
land in one stable space.

Two targets:
  --target pool : the curated-arrow candidate pool (images/texts/original_id/...).
  --target eval : VLMEvalKit LMUData TSVs (question + ground-truth answer).

Outputs (per run): ``embeddings.npy`` (N x H, fp16 by default), ``row_meta.parquet``
(row_index + ids), and ``manifest.json`` (checkpoint, layer, pooling, dims, ...).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration


# Chat template matching the training entrypoint (EOS inside the assistant span).
LLAVA_CHAT_TEMPLATE_WITH_EOS = (
    "{% for message in messages %}"
    "{% if message['role'] != 'system' %}{{ message['role'].upper() + ': '}}{% endif %}"
    "{% for content in message['content'] | selectattr('type', 'equalto', 'image') %}"
    "{{ '<image>\n' }}"
    "{% endfor %}"
    "{% if message['role'] != 'assistant' %}"
    "{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}"
    "{{ content['text'] + ' '}}"
    "{% endfor %}"
    "{% else %}"
    "{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}"
    "{% generation %}{{ content['text'] + '</s>' }}{% endgeneration %}"
    "{% endfor %}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% endif %}"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=["pool", "eval"], required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="local LLaVA-1.5 checkpoint dir (the frozen init model)")
    # pool target
    p.add_argument("--dataset-path", type=Path, default=None,
                   help="curated arrow (required for --target pool)")
    # eval target
    p.add_argument("--lmudata-dir", type=Path, default=None,
                   help="LMUData dir with <bench>.tsv (required for --target eval)")
    p.add_argument("--eval-sets", default="HallusionBench,LLaVABench,MMBench,"
                   "MMMU_DEV_VAL,MMStar,MMVet,MathVista_MINI,OCRBench")
    # embedding knobs
    p.add_argument("--layer", type=int, default=22,
                   help="index into hidden_states (0=embeddings, 1..L=after layer i; "
                        "negative allowed). Default 22 (late-middle of 32).")
    p.add_argument("--pool", choices=["last", "mean"], default="last")
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--max-rows", type=int, default=None,
                   help="cap rows for a smoke run")
    p.add_argument("--shard-size", type=int, default=20000,
                   help="flush a shard to disk every N rows (crash-safe + resumable)")
    p.add_argument("--overwrite", action="store_true",
                   help="ignore existing shards and restart from row 0")
    return p.parse_args()


def pad_to_square(image: Image.Image) -> Image.Image:
    w, h = image.size
    if w == h:
        return image
    s = max(w, h)
    bg = (122, 116, 104)  # CLIP image mean * 255
    out = Image.new("RGB", (s, s), bg)
    out.paste(image, ((s - w) // 2, (s - h) // 2))
    return out


def as_pil(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return pad_to_square(value.convert("RGB"))
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return pad_to_square(Image.open(io.BytesIO(value["bytes"])).convert("RGB"))
        if value.get("path"):
            return pad_to_square(Image.open(value["path"]).convert("RGB"))
    if hasattr(value, "convert"):
        return pad_to_square(value.convert("RGB"))
    # text-only / missing image: blank 336 square + an <image> token (matches train).
    return Image.new("RGB", (336, 336), (0, 0, 0))


def normalize_turns(texts: Any) -> list[dict[str, str]]:
    if isinstance(texts, str):
        texts = json.loads(texts)
    if isinstance(texts, dict):
        texts = [texts]
    if not isinstance(texts, list):
        return [{"user": str(texts), "assistant": ""}]
    turns = []
    for t in texts:
        if isinstance(t, dict):
            turns.append({"user": str(t.get("user", t.get("human", ""))),
                          "assistant": str(t.get("assistant", t.get("gpt", "")))})
        else:
            turns.append({"user": str(t), "assistant": ""})
    return turns or [{"user": "", "assistant": ""}]


def turns_to_conversation(turns: list[dict[str, str]]) -> list[dict[str, Any]]:
    conv: list[dict[str, Any]] = []
    for i, turn in enumerate(turns):
        user_content: list[dict[str, Any]] = []
        if i == 0:
            user_content.append({"type": "image"})
        user_content.append({"type": "text", "text": turn["user"]})
        conv.append({"role": "user", "content": user_content})
        conv.append({"role": "assistant",
                     "content": [{"type": "text", "text": turn["assistant"]}]})
    return conv


def build_inputs(processor, image: Image.Image, turns: list[dict[str, str]],
                 max_length: int) -> dict[str, torch.Tensor]:
    conversation = turns_to_conversation(turns)
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=False,
                                           tokenize=False)
    mi = processor(text=prompt, images=image, return_tensors="pt")
    out = {k: (v.squeeze(0) if hasattr(v, "squeeze") else v) for k, v in mi.items()}
    # Truncate after image-token expansion (mirror training cap).
    if out["input_ids"].shape[0] > max_length:
        for k in ("input_ids", "attention_mask"):
            out[k] = out[k][:max_length]
    return out


def collate(batch: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(b["input_ids"].shape[0] for b in batch)
    ids, attn = [], []
    for b in batch:
        n = b["input_ids"].shape[0]
        pad = max_len - n
        ids.append(torch.nn.functional.pad(b["input_ids"], (0, pad), value=pad_id))
        attn.append(torch.nn.functional.pad(b["attention_mask"], (0, pad), value=0))
    out: dict[str, torch.Tensor] = {
        "input_ids": torch.stack(ids),
        "attention_mask": torch.stack(attn),
    }
    extra = sorted({k for b in batch for k in b} - {"input_ids", "attention_mask"})
    for k in extra:
        vals = [b[k] for b in batch if k in b]
        if len(vals) == len(batch) and all(torch.is_tensor(v) for v in vals):
            try:
                out[k] = torch.stack(vals)
            except RuntimeError:
                out[k] = vals
    return out


@torch.no_grad()
def embed_inputs(model, inputs_list, pad_id, layer, pool) -> torch.Tensor:
    """Embed a list of per-example inputs, halving the batch on CUDA OOM."""
    try:
        return embed_batch(model, collate(inputs_list, pad_id), layer, pool)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(inputs_list) == 1:
            raise
        mid = len(inputs_list) // 2
        a = embed_inputs(model, inputs_list[:mid], pad_id, layer, pool)
        b = embed_inputs(model, inputs_list[mid:], pad_id, layer, pool)
        return torch.cat([a, b], dim=0)


@torch.no_grad()
def embed_batch(model, inputs: dict[str, torch.Tensor], layer: int, pool: str) -> torch.Tensor:
    device = model.device
    model_inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    if "pixel_values" in model_inputs:
        model_inputs["pixel_values"] = model_inputs["pixel_values"].to(model.dtype)
    out = model(**model_inputs, output_hidden_states=True, use_cache=False, return_dict=True)
    hs = out.hidden_states[layer].float()                 # [B, T, H] in fp32 for pooling
    attn = model_inputs["attention_mask"].long()          # [B, T] integer counts (exact)
    if pool == "mean":
        attn_f = attn.to(hs.dtype).unsqueeze(-1)
        pooled = (hs * attn_f).sum(dim=1) / attn_f.sum(dim=1).clamp(min=1.0)
    else:  # last non-pad token (right padding); integer index, never bf16-rounded
        last_idx = (attn.sum(dim=1) - 1).clamp(min=0)
        pooled = hs[torch.arange(hs.shape[0], device=hs.device), last_idx]
    return pooled.cpu()


# ----- input iterators per target -----

def iter_pool(dataset_path: Path, max_rows: int | None, start: int = 0):
    from datasets import load_from_disk
    ds = load_from_disk(str(dataset_path))
    n = len(ds) if max_rows is None else min(max_rows, len(ds))
    for i in range(start, n):
        ex = ds[i]
        images = ex.get("images")
        image_value = (images[0] if images else None) if isinstance(images, list) else images
        yield {
            "image": as_pil(image_value),
            "turns": normalize_turns(ex.get("texts")),
            "meta": {"row_index": i, "original_id": str(ex.get("original_id", "")),
                     "source": str(ex.get("source", ""))},
        }


def _eval_user_text(row: dict[str, Any]) -> str:
    q = str(row.get("question", "") or "")
    opts = [f"{k}. {row[k]}" for k in ("A", "B", "C", "D", "E")
            if k in row and row.get(k) not in (None, "") and str(row.get(k)) != "nan"]
    if opts:
        q = q + "\n" + "\n".join(opts)
    return q


def iter_eval(lmudata_dir: Path, eval_sets: list[str], max_rows: int | None):
    import pandas as pd
    for bench in eval_sets:
        tsv = lmudata_dir / f"{bench}.tsv"
        if not tsv.exists():
            print(f"[warn] missing eval TSV: {tsv}", file=sys.stderr)
            continue
        df = pd.read_csv(tsv, sep="\t")
        n = len(df) if max_rows is None else min(max_rows, len(df))
        for i in range(n):
            row = df.iloc[i].to_dict()
            img = None
            b64 = row.get("image")
            if isinstance(b64, str) and b64 and b64 != "nan":
                try:
                    img = Image.open(io.BytesIO(base64.b64decode(b64)))
                except Exception:
                    img = None
            user = _eval_user_text(row)
            ans = str(row.get("answer", "") or "")
            turns = [{"user": user, "assistant": ans}]
            yield {
                "image": as_pil(img),
                "turns": turns,
                "meta": {"bench": bench, "row_index": int(i),
                         "eval_index": str(row.get("index", i))},
            }


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Existing shards => resume (continue from the next row); --overwrite restarts.
    if (out_dir / "manifest.json").exists() and not args.overwrite \
            and not list(out_dir.glob("emb_*.npy")):
        raise SystemExit(f"output has a manifest but no shards; pass --overwrite: {out_dir}")

    if args.target == "pool" and args.dataset_path is None:
        raise SystemExit("--target pool requires --dataset-path")
    if args.target == "eval" and args.lmudata_dir is None:
        raise SystemExit("--target eval requires --lmudata-dir")

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Loading model {args.checkpoint} on {device} ({model_dtype})", flush=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        str(args.checkpoint), torch_dtype=model_dtype, attn_implementation="sdpa")
    model.to(device).eval()
    model.config.use_cache = False

    processor = AutoProcessor.from_pretrained(str(args.checkpoint))
    processor.chat_template = LLAVA_CHAT_TEMPLATE_WITH_EOS
    processor.tokenizer.chat_template = LLAVA_CHAT_TEMPLATE_WITH_EOS
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
        pad_id = processor.tokenizer.pad_token_id

    n_layers = model.config.text_config.num_hidden_layers
    layer = args.layer if args.layer >= 0 else (n_layers + 1 + args.layer)
    print(f"LLM layers={n_layers}; embedding from hidden_states[{layer}], pool={args.pool}",
          flush=True)

    # Resume: shards are written contiguously; count rows already done.
    if args.overwrite:
        for f in list(out_dir.glob("emb_*.npy")) + list(out_dir.glob("meta_*.parquet")):
            f.unlink()
    existing = sorted(out_dir.glob("emb_*.npy"))
    done = sum(int(np.load(f, mmap_mode="r").shape[0]) for f in existing)
    shard_idx = len(existing)
    if done:
        print(f"Resuming: {done} rows in {shard_idx} shard(s) already done", flush=True)

    if args.target == "pool":
        source = iter_pool(args.dataset_path, args.max_rows, start=done)
    else:
        from itertools import islice
        source = islice(
            iter_eval(args.lmudata_dir, [s for s in args.eval_sets.split(",") if s],
                      args.max_rows),
            done, None)

    def write_shard(idx: int, emb_list: list[np.ndarray], meta_list: list[dict[str, Any]]) -> None:
        mat = np.concatenate(emb_list, axis=0)
        if args.dtype == "fp16":
            mat = mat.astype(np.float16)
        # write to a tmp name then rename, so a partial shard is never seen as
        # complete. Use a file handle: np.save(path, ...) would append ".npy".
        tmp = out_dir / f"emb_{idx:05d}.npy.tmp"
        with open(tmp, "wb") as fh:
            np.save(fh, mat)
        tmp.rename(out_dir / f"emb_{idx:05d}.npy")
        pq.write_table(pa.Table.from_pylist(meta_list), out_dir / f"meta_{idx:05d}.parquet")
        print(f"  wrote shard {idx:05d}: {mat.shape}", flush=True)

    emb_buf: list[np.ndarray] = []
    meta_buf: list[dict[str, Any]] = []
    rows_in_shard = 0
    micro: list[dict[str, torch.Tensor]] = []
    micro_meta: list[dict[str, Any]] = []
    processed = done

    def run_micro() -> None:
        nonlocal rows_in_shard, processed, shard_idx, emb_buf, meta_buf
        if not micro:
            return
        pooled = embed_inputs(model, micro, pad_id, layer, args.pool)
        emb_buf.append(pooled.numpy())
        meta_buf.extend(micro_meta)
        rows_in_shard += len(micro_meta)
        processed += len(micro_meta)
        micro.clear()
        micro_meta.clear()
        if rows_in_shard >= args.shard_size:
            write_shard(shard_idx, emb_buf, meta_buf)
            shard_idx += 1
            emb_buf = []
            meta_buf = []
            rows_in_shard = 0

    for item in source:
        micro.append(build_inputs(processor, item["image"], item["turns"], args.max_length))
        micro_meta.append(item["meta"])
        if len(micro) >= args.batch_size:
            run_micro()
            if processed % (args.batch_size * 25) == 0:
                rate = (processed - done) / max(time.time() - t0, 1e-6)
                print(f"  {processed} rows  ({rate:.1f}/s)", flush=True)
    run_micro()                       # trailing partial micro-batch
    if emb_buf:                       # trailing partial shard
        write_shard(shard_idx, emb_buf, meta_buf)
        shard_idx += 1

    hidden = int(model.config.text_config.hidden_size)
    manifest = {
        "target": args.target,
        "checkpoint": str(args.checkpoint),
        "dataset_path": str(args.dataset_path) if args.dataset_path else None,
        "lmudata_dir": str(args.lmudata_dir) if args.lmudata_dir else None,
        "eval_sets": args.eval_sets if args.target == "eval" else None,
        "layer_index": layer,
        "llm_num_layers": n_layers,
        "pool": args.pool,
        "max_length": args.max_length,
        "dtype": args.dtype,
        "rows": int(processed),
        "dim": hidden,
        "num_shards": int(shard_idx),
        "shard_size": args.shard_size,
        "max_rows": args.max_rows,
        "elapsed_sec": round(time.time() - t0, 1),
        "shard_layout": "emb_{NNNNN}.npy + meta_{NNNNN}.parquet, contiguous",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
    print(f"Done: {processed} rows across {shard_idx} shard(s) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
