"""Centralized model registry for the benchmark.

Maps model_key (a stable benchmark-side identifier) to downstream tool
names and the curation-train training method.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Registry entry for a concrete model used in the benchmark."""

    training_stage: str  # "finetuning" or "posttraining"
    vlmeval_model_name: str = ""  # VLMEvalKit --model name (vlm domain only)
    vlmeval_model_class: str = ""  # VLMEvalKit model class (documentation)
    finetuning_method: str | None = None  # curation-train method name
    domain: str = "vlm"  # curation domain; must match TaskSpec.domain


MODEL_REGISTRY: dict[str, ModelConfig] = {
    # ── Finetuning (curation-train, method="llava") ──────────────────
    "llava-1.5-7b-hf": ModelConfig(
        vlmeval_model_name="llava-1.5-7b-hf",
        vlmeval_model_class="LLaVA15Eval",
        training_stage="finetuning",
        finetuning_method="llava",
    ),
    # ── Finetuning (curation-train, method="smolvlm-256m") ───────────
    # SmolVLM-256M-Base (Idefics3 architecture). Training script installs
    # a custom chat template at train time (Base has none), so the trained
    # checkpoint ships with the prompt format VLMEvalKit's SmolVLM wrapper
    # expects.
    "smolvlm-256m": ModelConfig(
        vlmeval_model_name="SmolVLM-256M",
        vlmeval_model_class="SmolVLM",
        training_stage="finetuning",
        finetuning_method="smolvlm-256m",
    ),
    "smolvlm-500m": ModelConfig(
        vlmeval_model_name="SmolVLM-500M",
        vlmeval_model_class="SmolVLM",
        training_stage="finetuning",
        finetuning_method="smolvlm-500m",
    ),
    # SmolVLM-Base (2.2B). model_key is "smolvlm" (matches runner.py
    # _resolve_method default for the 2.2B variant).
    "smolvlm": ModelConfig(
        vlmeval_model_name="SmolVLM",
        vlmeval_model_class="SmolVLM",
        training_stage="finetuning",
        finetuning_method="smolvlm",
    ),
    # ── Posttraining (curation-train, method="qwen") ─────────────────
    "qwen2.5-vl-3b-instruct": ModelConfig(
        vlmeval_model_name="Qwen2.5-VL-3B-Instruct",
        vlmeval_model_class="Qwen2VLChat",
        training_stage="posttraining",
        finetuning_method="qwen",
    ),
    # ── Text instruction tuning (curation-train method="text-sft") ───
    # LESS paper base model; evaluated via the vendored open-instruct harness
    # (no VLMEvalKit identity needed).
    "llama-2-7b": ModelConfig(
        training_stage="finetuning",
        finetuning_method="text-sft",
        domain="text",
    ),
    # OLMo-2-1B base — its own per-setup trainer (method="tulu3-sft",
    # train_tulu3_sft.py): Tülu-3-faithful full SFT (lr 5e-6, 2 ep, seq 4096),
    # Tülu chat format + assistant-only masking. (The base ships no chat
    # template; role markers are literal text + <|endoftext|> eos.)
    "olmo2-1b": ModelConfig(
        training_stage="finetuning",
        finetuning_method="tulu3-sft",
        domain="text",
    ),
    # ── Code instruction tuning (curation-train method="opencode") ───
    # Qwen2.5-Coder-1.5B-Instruct — OpenCodeInstruct setup. Its own per-setup
    # trainer (train_opencode_sft.py): SFT on {messages} with the model's NATIVE
    # ChatML chat template + assistant-only masking (it is an instruct model).
    # Evaluated by the code domain's own backend (HumanEval/MBPP/LiveCodeBench/
    # BigCodeBench, pass@1).
    "qwen2.5-coder-1.5b-instruct": ModelConfig(
        training_stage="finetuning",
        finetuning_method="opencode",
        domain="code",
    ),
    # ── SWE agent-trajectory selection (curation-train method="swe_traj") ──
    # Qwen2.5-Coder-7B-Instruct — SWE-smith-trajectories setup. Its own per-setup
    # trainer (train_swe_traj_sft.py): SFT on multi-turn agent-rollout `messages`
    # (the `ticks` split — triple-backtick bash actions) with the model's NATIVE
    # ChatML template + assistant-only masking. Evaluated by the swe domain's own
    # backend: a mini-SWE-agent rollout over SWE-bench Verified instances graded
    # by the Apptainer harness (resolve-rate).
    "qwen2.5-coder-7b-instruct": ModelConfig(
        training_stage="finetuning",
        finetuning_method="swe_traj",
        domain="swe",
    ),
    # ── Single-cell perturbation prediction (curation-train method="scpert-linear") ──
    # LinearAdditiveModel — the frozen scPerturb baseline (CPU/NumPy, no torch).
    # Not a neural checkpoint: "fitting" computes per-perturbation pseudobulk
    # effect deltas. Its own per-setup trainer (train_scpert_linear.py) fits the
    # model on the curated train AnnData and pickles it; the scpert domain's own
    # backend (tools.scpert_evaluation) scores the held-out test split (6
    # perturbation metrics, headline cosine_logfc). `model_name_or_path` is a
    # sentinel — the linear model has no pretrained weights.
    "linear-additive": ModelConfig(
        training_stage="finetuning",
        finetuning_method="scpert-linear",
        domain="scpert",
    ),
    # Reference floors (same scpert backend + curation-train venv, CPU/NumPy):
    # MeanBaseline (Δ̂≡0) and MeanAcrossTraining (constant mean Δ̂).
    "mean-baseline": ModelConfig(
        training_stage="finetuning",
        finetuning_method="scpert-mean",
        domain="scpert",
    ),
    "mean-across-training": ModelConfig(
        training_stage="finetuning",
        finetuning_method="scpert-mean-across",
        domain="scpert",
    ),
    # Native PyTorch perturbation models (CPA / LatentAdditive / SAMS-VAE / Biolord / GEARS) —
    # self-contained reimplementations ported from PerturBench into our PerturbationModel interface,
    # with NO PerturBench / lightning / hydra / torch-geometric / scvi dependency (native GEARS writes
    # SGConv as a dense matmul). ONE trainer (method "scpert-native", train_scpert_native.py) serves
    # every model_key below; the concrete class + its per-dataset tuned hyperparameters are selected by
    # the task's training_config.extra.model_name. Runs in the isolated scpert-native venv (torch +
    # numpy>=2 + anndata) via BENCHMARK_SCPERT_VENV; the fitted model (weights held in-object) is
    # pickled to model.pkl and reloaded by the eval under the same venv. Same scpert backend + 7 metrics
    # as the CPU baselines. (Replaced the retired PerturBench-subprocess family + the old cell-gears
    # wrapper; those now live under _retired_perturbench/.)
    "cpa": ModelConfig(
        training_stage="finetuning", finetuning_method="scpert-native", domain="scpert",
    ),
    "latent": ModelConfig(
        training_stage="finetuning", finetuning_method="scpert-native", domain="scpert",
    ),
    "sams": ModelConfig(
        training_stage="finetuning", finetuning_method="scpert-native", domain="scpert",
    ),
    "biolord": ModelConfig(
        training_stage="finetuning", finetuning_method="scpert-native", domain="scpert",
    ),
    "gears": ModelConfig(
        training_stage="finetuning", finetuning_method="scpert-native", domain="scpert",
    ),
    # ── Single-cell batch integration (curation-train method="scbatch") ──
    # Frozen, label-blind scIB integrators (native reimplementations; NO harmonypy / scvi-tools).
    # ONE trainer (train_scbatch.py) stages the curated train pool; the concrete integrator is
    # picked by the task's training_config.extra.model_name. The real fit+score happens in the
    # eval backend (tools.scbatch_evaluation) because the package fits and scores in one call.
    # pca = the unintegrated negative control. Runs on CPU via the scpert-native venv.
    "pca": ModelConfig(
        training_stage="finetuning", finetuning_method="scbatch", domain="scbatch",
    ),
    "combat": ModelConfig(
        training_stage="finetuning", finetuning_method="scbatch", domain="scbatch",
    ),
    "harmony": ModelConfig(
        training_stage="finetuning", finetuning_method="scbatch", domain="scbatch",
    ),
    "cvae": ModelConfig(
        training_stage="finetuning", finetuning_method="scbatch", domain="scbatch",
    ),
    "mmd": ModelConfig(
        training_stage="finetuning", finetuning_method="scbatch", domain="scbatch",
    ),
    # ── Single-cell cell-type annotation (curation-train method="sccelltype") ──
    # Frozen classifiers (clean-room reimplementations; NO scanpy / scvi-tools). ONE trainer
    # (train_sccelltype.py) stages the curated pool; the concrete model is picked by
    # training_config.extra.model_name; the fit+score runs in tools.sccelltype_evaluation.
    # majority = the class-prior negative control. Runs on CPU via the scpert-native venv.
    "majority": ModelConfig(
        training_stage="finetuning", finetuning_method="sccelltype", domain="sccelltype",
    ),
    "svm": ModelConfig(
        training_stage="finetuning", finetuning_method="sccelltype", domain="sccelltype",
    ),
    "logistic": ModelConfig(
        training_stage="finetuning", finetuning_method="sccelltype", domain="sccelltype",
    ),
    "actinn": ModelConfig(
        training_stage="finetuning", finetuning_method="sccelltype", domain="sccelltype",
    ),
    "ssvae": ModelConfig(
        training_stage="finetuning", finetuning_method="sccelltype", domain="sccelltype",
    ),
    # --- proteinvar: protein variant-effect (DMS score regression) --------------------
    # Both route to the same curation-train method; the concrete class is picked inside the
    # package by training_config.extra.model_name. The package's DIAGNOSTIC control ("mean")
    # is deliberately not registered — it forces benchmark_comparable=false.
    "esm2_ridge": ModelConfig(
        training_stage="finetuning", finetuning_method="proteinvar", domain="proteinvar",
    ),
    "aa_property_ridge": ModelConfig(
        training_stage="finetuning", finetuning_method="proteinvar", domain="proteinvar",
    ),
    "esm2_mlp": ModelConfig(
        training_stage="finetuning", finetuning_method="proteinvar", domain="proteinvar",
    ),
    # --- ncvar: non-coding variant-effect (pathogenic/benign classification) ----------
    # "prior" and "gc_logistic" are the package's DIAGNOSTIC controls and are not registered.
    "dnabert_logistic": ModelConfig(
        training_stage="finetuning", finetuning_method="ncvar", domain="ncvar",
    ),
    "kmer_logistic": ModelConfig(
        training_stage="finetuning", finetuning_method="ncvar", domain="ncvar",
    ),
}


def get_model(model_key: str) -> ModelConfig:
    """Look up a model config by key. Raises ValueError if not found."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_key {model_key!r}. "
            f"Available: {', '.join(sorted(MODEL_REGISTRY))}"
        )
    return MODEL_REGISTRY[model_key]
