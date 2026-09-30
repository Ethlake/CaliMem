"""Multimodal finetune execution logic for Qwen and LLaVA methods."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from curation_train.defaults import (
    DEFAULT_LLAVA_MODEL,
    DEFAULT_QWEN_MODEL,
    DEFAULT_QWEN2VL_2B_MODEL,
    DEFAULT_SMOLVLM_MODEL,
    DEFAULT_SMOLVLM_256M_MODEL,
    DEFAULT_SMOLVLM_500M_MODEL,
    DEFAULT_TEXT_MODEL,
    DEFAULT_OLMO2_MODEL,
    DEFAULT_QWEN_CODER_MODEL,
    DEFAULT_QWEN_CODER_7B_MODEL,
    LLAVA_FULL_FT_TRAINING_ARGS,
    QWEN_FIXED_TRAINING_ARGS,
    QWEN2VL_2B_FIXED_TRAINING_ARGS,
    SMOLVLM_FULL_FT_TRAINING_ARGS,
    TEXT_SFT_TRAINING_ARGS,
)

# All SmolVLM Base variants share the same training script + hyperparams; only
# the default model_name_or_path differs. Keeping effective batch identical
# across sizes also keeps autoresearch comparisons size-controlled.
_SMOLVLM_DEFAULT_MODEL: dict[str, str] = {
    "smolvlm": DEFAULT_SMOLVLM_MODEL,
    "smolvlm-256m": DEFAULT_SMOLVLM_256M_MODEL,
    "smolvlm-500m": DEFAULT_SMOLVLM_500M_MODEL,
}

logger = logging.getLogger(__name__)

_PKG_DIR = Path(__file__).parent
_ALLOWED_OVERRIDES = {
    "max_steps",
    "save_steps",
    "logging_steps",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "warmup_ratio",
    # Activation recomputation. Mathematically exact (it only trades memory for a
    # recomputed forward), so toggling it never changes a score - it is purely a
    # speed/memory knob. Measured on LESS (Llama-2-7B LoRA, seq512, effective batch
    # 16): ON 2.30 s/step at 18.9 GB, OFF 1.71 s/step at 41.5 GB, i.e. 1.35x faster
    # with ample headroom on an 80 GB card.
    "gradient_checkpointing",
    # Training RNG seed. Flows through to TrainingArguments.seed (every train_*.py
    # parses CLI flags with HfArgumentParser((ScriptArguments, TrainingArguments))),
    # which the HF Trainer feeds to set_seed() — controlling data-shuffling order and
    # dropout. Used by the multi-seed-per-iteration harness path to sample the
    # finetune/eval noise band for a consensus signal.
    "seed",
}


def _resolve_method(raw: object) -> str:
    method = str(raw or "qwen").lower().strip()
    if method in {"qwen", "qwen2.5", "qwen25"}:
        return "qwen"
    if method in {"qwen2vl_2b", "qwen2-vl-2b", "qwen2vl2b", "qwen2", "qwen2vl", "qwen2-vl"}:
        return "qwen2vl_2b"
    if method in {"llava", "llava1.5", "llava-1.5"}:
        return "llava"
    if method in {"smolvlm", "smolvlm-base", "smolvlm_base", "smol"}:
        return "smolvlm"
    if method in {"smolvlm-256m", "smolvlm-256m-base", "smolvlm_256m", "smol-256m"}:
        return "smolvlm-256m"
    if method in {"smolvlm-500m", "smolvlm-500m-base", "smolvlm_500m", "smol-500m"}:
        return "smolvlm-500m"
    if method in {"text-sft", "text_sft", "text", "llama", "llama2", "less"}:
        return "text-sft"
    if method in {"tulu3-sft", "tulu3_sft", "tulu3", "tulu", "olmo2-tulu3"}:
        return "tulu3-sft"
    if method in {"opencode", "opencode-sft", "opencode_sft", "opencodeinstruct", "qwen-coder"}:
        return "opencode"
    if method in {"swe_traj", "swe-traj", "swe", "swetraj", "swesmith", "swe-smith"}:
        return "swe_traj"
    if method in {"scpert-linear", "scpert_linear", "scpert", "sclinear", "linear-additive"}:
        return "scpert-linear"
    if method in {"scpert-mean", "scpert_mean", "mean-baseline", "mean_baseline"}:
        return "scpert-mean"
    if method in {"scpert-mean-across", "scpert_mean_across", "mean-across-training", "mean_across_training"}:
        return "scpert-mean-across"
    if method in {"scpert-native", "scpert_native", "native", "scpert-nn", "scpert_nn"}:
        return "scpert-native"
    if method in {"scbatch", "sc-batch", "sc_batch", "batch-integration", "batch_integration"}:
        return "scbatch"
    if method in {"sccelltype", "sc-celltype", "sc_celltype", "celltype-annotation", "celltype_annotation"}:
        return "sccelltype"
    if method in {"proteinvar", "protein-var", "protein_var", "protein-variant-effect", "protein_variant_effect"}:
        return "proteinvar"
    if method in {"ncvar", "nc-var", "nc_var", "noncoding-variant-effect", "noncoding_variant_effect"}:
        return "ncvar"
    raise ValueError(
        f"Unsupported training method '{method}'. Use 'qwen', 'qwen2vl_2b', 'llava', "
        "'smolvlm', 'smolvlm-256m', 'smolvlm-500m', 'text-sft', 'tulu3-sft', 'opencode', "
        "'swe_traj', 'scpert-linear', 'scpert-mean', 'scpert-mean-across', 'scpert-native', "
        "'scbatch', 'sccelltype', 'proteinvar', or 'ncvar'."
    )


def run_finetune(config: dict[str, Any]) -> dict[str, Any]:
    """Run multimodal finetune via accelerate launch.

    Config JSON schema:
        method: str                 — qwen (default) or llava
        data_path: str              — path to Arrow dataset on disk
        output_dir: str             — where to write model outputs
        model_name_or_path: str     — base model (method-dependent default)
        num_processes: int           — number of GPUs (default: auto-detect)

    Returns:
        dict with keys: status, metrics, error
    """
    try:
        method = _resolve_method(config.get("method", "qwen"))
        data_path = config["data_path"]
        output_dir = config["output_dir"]

        # Single-cell perturbation: a CPU/NumPy fit, NOT an LLM finetune. Handle
        # it before the accelerate/torchrun wrapper + the *.safetensors success
        # check below (a numpy model writes model.pkl and would fail both).
        if method in ("scpert-linear", "scpert-mean", "scpert-mean-across"):
            return _run_scpert_linear(config, output_dir, method)
        if method == "scpert-native":
            return _run_scpert_torch(config, output_dir, method)
        # Single-cell batch integration / cell-type annotation: the trainer only STAGES the
        # curated pool (fit+score happen in the eval backend). model.pkl is the success signal,
        # so handle before the accelerate/torchrun wrapper + *.safetensors check.
        if method in ("scbatch", "sccelltype", "proteinvar", "ncvar"):
            return _run_biotask(config, output_dir, method)

        if method == "qwen":
            model_name = config.get("model_name_or_path", DEFAULT_QWEN_MODEL)
            train_script = str(_PKG_DIR / "train_qwen2vl.py")
            fixed_args = dict(QWEN_FIXED_TRAINING_ARGS)
        elif method == "qwen2vl_2b":
            model_name = config.get("model_name_or_path", DEFAULT_QWEN2VL_2B_MODEL)
            train_script = str(_PKG_DIR / "train_qwen2vl_2b.py")
            fixed_args = dict(QWEN2VL_2B_FIXED_TRAINING_ARGS)
        elif method in _SMOLVLM_DEFAULT_MODEL:
            # SmolVLM Base variants (2.2B / 500M / 256M) — full finetune,
            # vision tower frozen. Same script + args; only the default model
            # path differs. The user can override via model_name_or_path.
            model_name = config.get("model_name_or_path", _SMOLVLM_DEFAULT_MODEL[method])
            train_script = str(_PKG_DIR / "train_smolvlm.py")
            fixed_args = dict(SMOLVLM_FULL_FT_TRAINING_ARGS)
        elif method == "text-sft":
            # Text instruction tuning (decoder LM, LESS-style LoRA SFT). No
            # images/processor; the curated pool is an Arrow {messages} dataset.
            model_name = config.get("model_name_or_path", DEFAULT_TEXT_MODEL)
            train_script = str(_PKG_DIR / "train_text_sft.py")
            fixed_args = dict(TEXT_SFT_TRAINING_ARGS)
        elif method == "tulu3-sft":
            # Tülu-3 SFT (OLMo-2). Config-json-driven: the script owns its full
            # recipe (fixed_args is None -> no TrainingArguments CLI flags; the
            # per-task overrides + `extra` flow through train_config.json).
            model_name = config.get("model_name_or_path", DEFAULT_OLMO2_MODEL)
            train_script = str(_PKG_DIR / "train_tulu3_sft.py")
            fixed_args = None
        elif method == "opencode":
            # OpenCodeInstruct SFT (Qwen2.5-Coder-Instruct). Config-json-driven:
            # the script owns its full recipe (ChatML + assistant-only masking).
            model_name = config.get("model_name_or_path", DEFAULT_QWEN_CODER_MODEL)
            train_script = str(_PKG_DIR / "train_opencode_sft.py")
            fixed_args = None
        elif method == "swe_traj":
            # SWE agent-trajectory SFT (Qwen2.5-Coder-7B-Instruct). Config-json-
            # driven: the script owns its full recipe (ChatML + assistant-only
            # masking over long multi-turn agent rollouts; long-seq LoRA).
            model_name = config.get("model_name_or_path", DEFAULT_QWEN_CODER_7B_MODEL)
            train_script = str(_PKG_DIR / "train_swe_traj_sft.py")
            fixed_args = None
        else:  # llava — full finetune (vision tower frozen)
            model_name = config.get("model_name_or_path", DEFAULT_LLAVA_MODEL)
            train_script = str(_PKG_DIR / "train_llava15.py")
            fixed_args = dict(LLAVA_FULL_FT_TRAINING_ARGS)

        # Per-task overrides. Legacy (CLI-flag) trainers take them as
        # TrainingArguments flags; config-json-driven trainers (fixed_args is
        # None) take them — plus the free-form `extra` recipe block — via the
        # script's train_config.json instead.
        # An allowed override may arrive either at the top level (the explicit
        # TrainingConfig fields session.py copies out: max_steps, warmup_ratio, seed, ...)
        # or inside the free-form `extra` recipe block a task declares. Config-json-driven
        # trainers read `extra` themselves, but the CLI-flag trainers (text-sft, llava,
        # smolvlm) do not - so before 2026-09-05 anything a task put in `extra` for them
        # was silently dropped. LESS declared per_device_train_batch_size 8 and still
        # trained at the TEXT_SFT default of 2. Read both; `extra` is the more specific
        # block, so it wins on a collision.
        _extra_cfg = config.get("extra") or {}
        overrides = {key: config[key] for key in _ALLOWED_OVERRIDES if key in config}
        overrides.update(
            {key: _extra_cfg[key] for key in _ALLOWED_OVERRIDES if key in _extra_cfg}
        )
        config_json_driven = fixed_args is None
        if not config_json_driven:
            fixed_args.update(overrides)

        # Write the config JSON that the training script reads
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        train_config = {
            "method": method,
            "data_path": data_path,
            "model_name_or_path": model_name,
        }
        # `extra` carries setup-specific recipe knobs (learning_rate, epochs,
        # max_seq_len, use_lora, ...). For config-json-driven trainers the
        # per-task CLI-style overrides are merged in here too; legacy trainers
        # ignore unknown config_json keys, so this is backward-compatible.
        extra = dict(config.get("extra") or {})
        if config_json_driven:
            extra = {**extra, **overrides}
        train_config["extra"] = extra
        train_config_path = str(Path(output_dir) / "train_config.json")
        Path(train_config_path).write_text(json.dumps(train_config, ensure_ascii=False))

        import os as _os
        run_env = _os.environ.copy()
        # Ensure consistent GPU ordering between CUDA runtime and NCCL
        run_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

        num_processes = config.get("num_processes")
        if num_processes is None:
            cuda_devs = run_env.get("CUDA_VISIBLE_DEVICES", "")
            if cuda_devs:
                num_processes = len(cuda_devs.split(","))
            else:
                num_processes = 1

        if num_processes > 1:
            # Use torchrun for reliable multi-GPU DDP
            cmd = [
                sys.executable, "-m", "torch.distributed.run",
                "--nproc_per_node", str(num_processes),
                "--master_port", "29500",
                train_script,
                "--config_json", train_config_path,
                "--output_dir", output_dir,
            ]
        else:
            # Single-GPU: use accelerate launch
            accelerate_bin = shutil.which("accelerate") or f"{sys.executable} -m accelerate"
            cmd = [
                accelerate_bin, "launch",
                "--num_processes", "1",
                # Use the job/container-visible CUDA set. Passing "0" can
                # collide with a user-level accelerate config that defaults to
                # MULTI_GPU before launch validation finishes.
                "--gpu_ids", "all",
                train_script,
                "--config_json", train_config_path,
                "--output_dir", output_dir,
            ]

        for key, value in (fixed_args or {}).items():
            flag = f"--{key}"
            if isinstance(value, bool):
                if value:
                    cmd.append(flag)
            else:
                cmd.extend([flag, str(value)])

        logger.info("Running: %s", " ".join(cmd))

        output_path = Path(output_dir)
        log_path = output_path / "train.log"

        # Tee accelerate's output: it still flows to the parent's stdout in real
        # time (session.py captures it, and the agent watches it), AND it is
        # persisted to train.log. Before 2026-09-07 only the command and the
        # returncode were written, so a failed finetune left a 657-byte log with
        # no traceback -- three dead SWE runs on 2026-09-05 could not be diagnosed
        # at all. stderr is merged into stdout so a single pipe cannot deadlock.
        output_path.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as f:
            f.write(f"=== COMMAND ===\n{' '.join(cmd)}\n\n=== OUTPUT ===\n")
            f.flush()
            proc = subprocess.Popen(
                cmd, text=True, env=run_env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=1,
            )
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                f.write(line)
                f.flush()
            proc.wait()
            f.write(f"\n=== RETURNCODE ===\n{proc.returncode}\n")
        result = subprocess.CompletedProcess(cmd, proc.returncode)

        # Check for saved model as the success signal
        model_saved = (
            (output_path / "model.safetensors").exists()
            or any(output_path.glob("model-*.safetensors"))
            or (output_path / "adapter_model.safetensors").exists()
            or (output_path / "pytorch_model.bin").exists()
        )

        if result.returncode != 0 and not model_saved:
            raise RuntimeError(
                f"accelerate launch exited with code {result.returncode} "
                f"(full log: {log_path})"
            )

        if not model_saved:
            raise RuntimeError(
                f"Training process exited 0 but no model found in {output_dir} "
                f"(full log: {log_path})"
            )

        # Parse metrics from trainer output
        metrics: dict[str, Any] = {
            "method": method,
            "model_name_or_path": model_name,
            "output_dir": output_dir,
        }

        trainer_state = output_path / "trainer_state.json"
        if trainer_state.exists():
            state = json.loads(trainer_state.read_text())
            log_history = state.get("log_history", [])
            if log_history:
                last = log_history[-1]
                if "train_loss" in last:
                    metrics["train_loss"] = last["train_loss"]
                if "train_runtime" in last:
                    metrics["train_runtime"] = last["train_runtime"]

        return {
            "status": "completed",
            "metrics": metrics,
            "error": None,
        }

    except Exception as exc:
        logger.exception("Finetune failed")
        return {
            "status": "failed",
            "metrics": {},
            "error": str(exc),
        }


def _run_scpert_linear(
    config: dict[str, Any], output_dir: str, method: str = "scpert-linear"
) -> dict[str, Any]:
    """Fit a frozen CPU/NumPy scpert model (LinearAdditive / MeanBaseline /
    MeanAcrossTraining, selected by ``method``) on the curated TRAIN AnnData and
    pickle it to ``<output_dir>/model.pkl``. No accelerate, no torch.

    Reuses the config-json contract: writes ``train_config.json`` and invokes
    ``train_scpert_linear.py`` directly via this interpreter (the curation-train
    venv, which carries anndata). The success signal is ``model.pkl`` (the
    accelerate wrapper + the ``*.safetensors`` check in ``run_finetune`` do not
    apply to a numpy model — hence the early return in ``run_finetune``).
    """
    try:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        train_config = {
            "method": method,
            "data_path": config["data_path"],
            "model_name_or_path": config.get("model_name_or_path", ""),
            "extra": dict(config.get("extra") or {}),
        }
        cfg_path = str(Path(output_dir) / "train_config.json")
        Path(cfg_path).write_text(json.dumps(train_config, ensure_ascii=False))

        train_script = str(_PKG_DIR / "train_scpert_linear.py")
        cmd = [sys.executable, train_script, "--config_json", cfg_path, "--output_dir", output_dir]
        logger.info("Running (scpert-linear, no accelerate): %s", " ".join(cmd))
        result = subprocess.run(cmd, text=True)

        (Path(output_dir) / "train.log").write_text(
            f"=== COMMAND ===\n{' '.join(cmd)}\n\n=== RETURNCODE ===\n{result.returncode}\n"
        )

        model_saved = (Path(output_dir) / "model.pkl").exists()
        if result.returncode != 0 or not model_saved:
            return {
                "status": "failed",
                "metrics": {},
                "error": f"scpert-linear fit failed (returncode={result.returncode}, model.pkl={model_saved})",
            }
        return {
            "status": "completed",
            "metrics": {"method": method, "output_dir": output_dir},
            "error": None,
        }
    except Exception as exc:
        logger.exception("scpert-linear finetune failed")
        return {"status": "failed", "metrics": {}, "error": str(exc)}


def _scpert_venv_python() -> str:
    """Interpreter for the GPU scpert trainers (GEARS; CPA later): the model's
    dedicated isolated venv from ``BENCHMARK_SCPERT_VENV`` (torch + the model's
    deps), else this interpreter. Mirrors ``tools.scpert_evaluation._train_python``
    so finetune and eval use the SAME venv to fit and to reload+predict the
    pickled model (the curation-train venv has no torch)."""
    venv = os.environ.get("BENCHMARK_SCPERT_VENV")
    if venv:
        py = Path(venv).expanduser() / "bin" / "python"
        if py.exists():
            return str(py)
    return sys.executable


def _run_scpert_torch(
    config: dict[str, Any], output_dir: str, method: str = "scpert-native"
) -> dict[str, Any]:
    """Fit a GPU/torch scpert model (the native CPA/LatentAdditive/SAMS-VAE/Biolord/
    GEARS baselines) in its isolated venv and pickle it to ``<output_dir>/model.pkl``.
    Same config-json contract as ``_run_scpert_linear``, but the train script runs
    under ``BENCHMARK_SCPERT_VENV`` (torch) rather than this interpreter (the
    curation-train venv has no torch). The matching eval reloads the pickle under the
    same venv. Success signal is ``model.pkl``."""
    script = {"scpert-native": "train_scpert_native.py"}.get(method)
    if script is None:
        return {"status": "failed", "metrics": {}, "error": f"no torch trainer for method {method!r}"}
    try:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        train_config = {
            "method": method,
            "data_path": config["data_path"],
            "model_name_or_path": config.get("model_name_or_path", ""),
            "extra": dict(config.get("extra") or {}),
        }
        cfg_path = str(Path(output_dir) / "train_config.json")
        Path(cfg_path).write_text(json.dumps(train_config, ensure_ascii=False))

        py = _scpert_venv_python()
        train_script = str(_PKG_DIR / script)
        cmd = [py, train_script, "--config_json", cfg_path, "--output_dir", output_dir]
        logger.info("Running (%s, isolated venv %s): %s", method, py, " ".join(cmd))
        result = subprocess.run(cmd, text=True)

        (Path(output_dir) / "train.log").write_text(
            f"=== COMMAND ===\n{' '.join(cmd)}\n\n=== RETURNCODE ===\n{result.returncode}\n"
        )
        model_saved = (Path(output_dir) / "model.pkl").exists()
        if result.returncode != 0 or not model_saved:
            return {
                "status": "failed",
                "metrics": {},
                "error": f"{method} fit failed (returncode={result.returncode}, model.pkl={model_saved})",
            }
        return {
            "status": "completed",
            "metrics": {"method": method, "output_dir": output_dir},
            "error": None,
        }
    except Exception as exc:
        logger.exception("%s finetune failed", method)
        return {"status": "failed", "metrics": {}, "error": str(exc)}


def _run_biotask(
    config: dict[str, Any], output_dir: str, method: str
) -> dict[str, Any]:
    """Stage the curated pool for a biotask domain (scbatch / sccelltype). The trainer does
    no fitting — the package fits AND scores in one call, which needs the canonical file only
    the eval stage is given — so it just validates + pickles a POINTER to ``model.pkl``. Runs
    under ``BENCHMARK_SCPERT_VENV`` (anndata + sklearn + torch), same as the eval entry, so
    the reused venv covers both. Same config-json contract as the scpert trainers; success
    signal is ``model.pkl``."""
    script = {
        "scbatch": "train_scbatch.py",
        "sccelltype": "train_sccelltype.py",
        "proteinvar": "train_proteinvar.py",
        "ncvar": "train_ncvar.py",
    }.get(method)
    if script is None:
        return {"status": "failed", "metrics": {}, "error": f"no biotask trainer for method {method!r}"}
    try:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        train_config = {
            "method": method,
            "data_path": config["data_path"],
            "model_name_or_path": config.get("model_name_or_path", ""),
            "extra": dict(config.get("extra") or {}),
        }
        cfg_path = str(Path(output_dir) / "train_config.json")
        Path(cfg_path).write_text(json.dumps(train_config, ensure_ascii=False))

        py = _scpert_venv_python()
        train_script = str(_PKG_DIR / script)
        cmd = [py, train_script, "--config_json", cfg_path, "--output_dir", output_dir]
        logger.info("Running (%s, isolated venv %s): %s", method, py, " ".join(cmd))
        result = subprocess.run(cmd, text=True)

        (Path(output_dir) / "train.log").write_text(
            f"=== COMMAND ===\n{' '.join(cmd)}\n\n=== RETURNCODE ===\n{result.returncode}\n"
        )
        model_saved = (Path(output_dir) / "model.pkl").exists()
        if result.returncode != 0 or not model_saved:
            return {
                "status": "failed",
                "metrics": {},
                "error": f"{method} staging failed (returncode={result.returncode}, model.pkl={model_saved})",
            }
        return {
            "status": "completed",
            "metrics": {"method": method, "output_dir": output_dir},
            "error": None,
        }
    except Exception as exc:
        logger.exception("%s finetune failed", method)
        return {"status": "failed", "metrics": {}, "error": str(exc)}
