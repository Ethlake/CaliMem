"""Domain plugins: the single seam that owns every modality-coupled decision.

A *domain* bundles the dataset schema, the eval backend, the contamination
audit, the training-method family, and the agent asset defaults for one kind of
curation task (e.g. vision-language vs. text instruction tuning). The
orchestration spine (suite, CLI, session loop) stays domain-neutral and
dispatches the coupled operations through ``get_domain(task.domain)``.

Import direction: this module lives in ``core`` but the concrete backends live
in ``tools``. To avoid inverting the ``tools -> core`` dependency, every method
that reaches into ``tools`` does so with a **lazy import inside the method body**
(the same pattern used by ``session.py`` and ``suite.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class Domain:
    """Base class for a curation domain.

    Subclasses set the class attributes and implement the backend-coupled
    methods. The ``validate_submission`` default is shared because it only
    needs ``required_columns``.
    """

    #: Stable domain identifier, matched against ``ModelConfig.domain``.
    name: str = "base"
    #: Columns a curated submission must contain.
    required_columns: frozenset[str] = frozenset()
    #: Protocol stem used when an experiment omits ``scaffold``.
    default_scaffold: str = "plain"
    #: Curation seed staged into the agent ``/workspace``.
    default_curate_seed: str = "curate.py"
    #: Skill-card root bound into the container, or ``None``.
    skills_dir: str | None = None

    def validate_submission(
        self, path: str | Path, *, target_rows: int | None = None
    ) -> dict[str, Any]:
        from ..tools.submission import validate_submission

        return validate_submission(
            path, target_rows=target_rows, required_columns=self.required_columns
        )

    def run_evaluation(
        self,
        model_path: str,
        model_key: str,
        eval_config: Any,
        eval_dir: str | Path,
        *,
        eval_data_dir: str | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def audit_contamination(
        self,
        submission_path: str | Path,
        eval_dir: str | Path,
        benchmarks: list[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        raise NotImplementedError


class VlmDomain(Domain):
    """Vision-language domain — the original (and currently only) backend.

    Every method delegates to the existing ``tools`` implementations so that
    routing through the domain is strictly behavior-preserving.
    """

    name = "vlm"
    required_columns = frozenset({"images", "texts"})
    default_scaffold = "plain"
    default_curate_seed = "curate.py"
    skills_dir = "skills"

    def run_evaluation(
        self,
        model_path: str,
        model_key: str,
        eval_config: Any,
        eval_dir: str | Path,
        *,
        eval_data_dir: str | None = None,
    ) -> dict[str, Any]:
        from ..tools.evaluation import run_evaluation

        return run_evaluation(
            model_path, model_key, eval_config, eval_dir, eval_data_dir=eval_data_dir
        )

    def audit_contamination(
        self,
        submission_path: str | Path,
        eval_dir: str | Path,
        benchmarks: list[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        from ..tools.contamination import audit_contamination

        return audit_contamination(submission_path, eval_dir, benchmarks, **kwargs)


class TextDomain(Domain):
    """Text instruction-tuning domain (LESS-style): decoder-LM SFT + the
    open-instruct MMLU/BBH/TydiQA eval harness.

    The curated pool is an HF Arrow dataset with a ``messages`` column (list of
    ``{role, content}`` turns); training is method ``text-sft`` in
    curation-train; evaluation delegates to ``tools.text_evaluation`` (which
    drives the vendored open-instruct eval against on-disk LESS eval data).
    Benchmark scores arrive on a 0-1 scale (acc / exact_match / f1), so each
    ``max_score`` is 1.0 (vs. VLM's 0-100 / OCRBench 1000).
    """

    name = "text"
    required_columns = frozenset({"messages"})
    default_scaffold = "plain"
    default_curate_seed = "curate.py"
    skills_dir = "skills"

    # open-instruct metrics are fractions in [0, 1] unless noted. (Documentation
    # only — the text eval backend normalizes via its own per-benchmark `scale`.)
    benchmark_max: dict[str, float] = {
        # LESS benchmarks
        "MMLU": 1.0,
        "BBH": 1.0,
        "TydiQA": 1.0,
        # Tülu-3 development suite
        "GSM8K": 1.0,
        "MATH": 1.0,
        "IFEval": 1.0,
        "TruthfulQA": 1.0,
        "HumanEval": 1.0,
        "HumanEvalPlus": 1.0,
        "AlpacaEval2": 100.0,  # length-controlled win rate is a percentage
    }

    def run_evaluation(
        self,
        model_path: str,
        model_key: str,
        eval_config: Any,
        eval_dir: str | Path,
        *,
        eval_data_dir: str | None = None,
    ) -> dict[str, Any]:
        from ..tools.text_evaluation import run_evaluation

        return run_evaluation(
            model_path,
            model_key,
            eval_config,
            eval_dir,
            eval_data_dir=eval_data_dir,
        )

    def audit_contamination(
        self,
        submission_path: str | Path,
        eval_dir: str | Path,
        benchmarks: list[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Advisory tool only (not on the submit/finetune/eval critical path). A
        # text-format contamination check (messages-based QA extraction vs. the
        # open-instruct eval files) is a follow-up; report skipped for now so the
        # agent gets a clear signal rather than a VLM-shaped (TSV) error.
        return {
            "status": "skipped",
            "error": "contamination audit not implemented for the text domain yet",
            "benchmarks": list(benchmarks),
        }


class CodeDomain(Domain):
    """Code instruction-tuning domain: decoder-LM SFT on a `messages` Arrow pool
    (same contract as the text domain) + a dedicated code-execution eval backend.

    Distinct from ``TextDomain`` because the code benchmarks need fundamentally
    different evaluation harnesses than the open-instruct text suite:
    HumanEval/MBPP run in-process functional-correctness execution, while
    LiveCodeBench/BigCodeBench ship their own packages and sandboxes. Evaluation
    therefore routes to ``tools.code_evaluation`` (not ``text_evaluation``). The
    target model (Qwen2.5-Coder-*-Instruct) is an instruct model, so both
    training and eval use the model's own ChatML chat template.

    All code metrics are pass@k fractions in [0, 1] (max 1.0).
    """

    name = "code"
    required_columns = frozenset({"messages"})
    default_scaffold = "plain"
    default_curate_seed = "curate.py"
    skills_dir = "skills"

    # pass@1 fractions in [0, 1]. (Documentation only — the code eval backend
    # normalizes via its own per-benchmark `scale`.)
    benchmark_max: dict[str, float] = {
        "HumanEval": 1.0,
        "HumanEvalPlus": 1.0,
        "MBPP": 1.0,
        "MBPPPlus": 1.0,
        "LiveCodeBench": 1.0,
        "BigCodeBench": 1.0,
    }

    def run_evaluation(
        self,
        model_path: str,
        model_key: str,
        eval_config: Any,
        eval_dir: str | Path,
        *,
        eval_data_dir: str | None = None,
    ) -> dict[str, Any]:
        from ..tools.code_evaluation import run_evaluation

        return run_evaluation(
            model_path,
            model_key,
            eval_config,
            eval_dir,
            eval_data_dir=eval_data_dir,
        )

    def audit_contamination(
        self,
        submission_path: str | Path,
        eval_dir: str | Path,
        benchmarks: list[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Advisory tool only (not on the critical path). A code-format
        # contamination check (prompt/solution vs. the benchmark prompts) is a
        # follow-up; report skipped so the agent gets a clear signal rather than
        # a VLM-shaped (TSV) error.
        return {
            "status": "skipped",
            "error": "contamination audit not implemented for the code domain yet",
            "benchmarks": list(benchmarks),
        }


class SweDomain(Domain):
    """SWE agent-trajectory selection domain: SFT a code LM on multi-turn agent
    *rollout* trajectories (a `messages` Arrow pool, same contract as text/code)
    + an agentic SWE-bench evaluation backend.

    Distinct from ``CodeDomain`` because the eval is not a single
    ``metrics.json`` subprocess. It is a 3-stage host-side pipeline: serve the
    fine-tuned model (vLLM, OpenAI-compatible, loopback) → run a **mini-SWE-agent**
    rollout over SWE-bench Verified instances → grade the produced patches with
    the **SWE-bench Apptainer harness** → resolve-rate. The harness and the
    mini-SWE-agent both issue ``apptainer exec`` themselves, so the eval cannot
    run nested inside the curation SIF; it routes to ``tools.swe_evaluation`` and
    is launched by the dedicated host-side stage ``run_swe_eval_srun.sh``.

    The curated pool rows are agent-rollout chat logs (the `ticks` split: actions
    are triple-backtick bash blocks inside assistant turns). Training uses the
    instruct model's own ChatML template + assistant-only masking.

    Metric: resolve-rate (fraction of instances whose generated patch resolves)
    in [0, 1] (max 1.0).
    """

    name = "swe"
    required_columns = frozenset({"messages"})
    default_scaffold = "plain"
    default_curate_seed = "curate.py"
    skills_dir = "skills"

    # resolve-rate fraction in [0, 1]. (Documentation only — the swe eval backend
    # normalizes via its own per-benchmark `scale`.)
    benchmark_max: dict[str, float] = {
        "SWEBenchVerified": 1.0,
    }

    def run_evaluation(
        self,
        model_path: str,
        model_key: str,
        eval_config: Any,
        eval_dir: str | Path,
        *,
        eval_data_dir: str | None = None,
    ) -> dict[str, Any]:
        from ..tools.swe_evaluation import run_evaluation

        return run_evaluation(
            model_path,
            model_key,
            eval_config,
            eval_dir,
            eval_data_dir=eval_data_dir,
        )

    def audit_contamination(
        self,
        submission_path: str | Path,
        eval_dir: str | Path,
        benchmarks: list[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Advisory tool only (not on the critical path). A trajectory-format
        # contamination check (e.g. submission instance_ids vs. the eval instance
        # set) is a follow-up; report skipped so the agent gets a clear signal
        # rather than a VLM-shaped (TSV) error.
        return {
            "status": "skipped",
            "error": "contamination audit not implemented for the swe domain yet",
            "benchmarks": list(benchmarks),
        }


class ScpertDomain(Domain):
    """Single-cell perturbation-prediction domain: curate the TRAIN cells of a
    genetic perturbation screen (scPerturb-harmonized AnnData) → fit the frozen
    ``LinearAdditiveModel`` → score the held-out TEST split on 6 perturbation
    metrics.

    Distinct from the LLM domains: the curated submission is a curated
    **AnnData** (`.h5ad`, a subset/reprocessing of the TRAIN cells), not an
    Arrow `messages` pool; "training" fits a CPU/NumPy model (curation-train
    method ``scpert-linear``, no torch); evaluation routes to
    ``tools.scpert_evaluation`` (no judge). The contamination boundary is the
    ``split`` column — the agent curates ``train`` only and must never include
    ``test`` cells; ``validate_submission`` enforces this.

    Headline metric: ``cosine_logfc`` (the project's primary), always read with
    the ``rank_rmse`` mode-collapse guard. The eval backend reports all 6
    metrics in ``results`` and sets ``accuracy = cosine_logfc`` — it must NOT
    average the six (they point in opposite directions).
    """

    name = "scpert"
    required_columns = frozenset({"perturbation", "split"})
    default_scaffold = "plain"
    default_curate_seed = "curate.py"
    skills_dir = None

    # Documentation only — the eval backend sets accuracy = cosine_logfc and
    # reports the rest in `results`. Direction varies (cosine / pearson / DES
    # higher is better; rmse / rank_rmse lower is better), so these are NOT
    # averaged into the headline.
    benchmark_max: dict[str, float] = {
        "cosine_logfc": 1.0,
        "pearson_delta": 1.0,
        "pearson_delta_de@20": 1.0,
        "r2_delta": 1.0,
        "deg_recovery_DES@20": 1.0,
        "rmse": 1.0,
        "rank_rmse": 1.0,
    }

    def validate_submission(
        self, path: str | Path, *, target_rows: int | None = None
    ) -> dict[str, Any]:
        from ..tools.scpert_evaluation import validate_submission

        return validate_submission(
            path, target_rows=target_rows, required_columns=self.required_columns
        )

    def run_evaluation(
        self,
        model_path: str,
        model_key: str,
        eval_config: Any,
        eval_dir: str | Path,
        *,
        eval_data_dir: str | None = None,
    ) -> dict[str, Any]:
        from ..tools.scpert_evaluation import run_evaluation

        return run_evaluation(
            model_path, model_key, eval_config, eval_dir, eval_data_dir=eval_data_dir
        )

    def audit_contamination(
        self,
        submission_path: str | Path,
        eval_dir: str | Path,
        benchmarks: list[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Advisory tool only (not on the critical path). The submit-time
        # train/test boundary check lives in `validate_submission`; a deeper
        # perturbation-level contamination audit is a follow-up.
        return {
            "status": "skipped",
            "error": "contamination audit not implemented for the scpert domain yet",
            "benchmarks": list(benchmarks),
        }


class ScBatchDomain(Domain):
    """Single-cell batch-integration domain: curate the TRAIN cells of a multi-batch
    scIB atlas (harmonized AnnData) → fit the frozen, label-blind integrator → score its
    held-out embedding on the scIB bio+batch metric family.

    Sibling of ``ScpertDomain`` but a different task shape. The curated submission is a
    **pure row subset** of the canonical train cells (X / layers / every obs & var column /
    uns are immutable — the agent may only DROP cells, never reprocess); the package's own
    ``data.validate.validate_curated`` enforces this at eval time. "Fitting" runs the frozen
    integrator (combat/harmony/cvae/mmd, or the pca negative control) inductively and scores
    the ``val`` split (``test`` is locked). Evaluation routes to ``tools.scbatch_evaluation``.

    Headline metric: ``overall_score`` (= 0.6·bio + 0.4·batch). The eval backend zeroes the
    reported ``accuracy`` when ``score_valid`` is false (a collapsed or degenerate embedding),
    so the agent cannot game the score by wrecking the embedding.
    """

    name = "scbatch"
    required_columns = frozenset({"batch", "cell_type", "split"})
    default_scaffold = "plain"
    default_curate_seed = "curate.py"
    skills_dir = None

    def validate_submission(
        self, path: str | Path, *, target_rows: int | None = None
    ) -> dict[str, Any]:
        from ..tools.scbatch_evaluation import validate_submission

        return validate_submission(
            path, target_rows=target_rows, required_columns=self.required_columns
        )

    def run_evaluation(
        self,
        model_path: str,
        model_key: str,
        eval_config: Any,
        eval_dir: str | Path,
        *,
        eval_data_dir: str | None = None,
    ) -> dict[str, Any]:
        from ..tools.scbatch_evaluation import run_evaluation

        return run_evaluation(
            model_path, model_key, eval_config, eval_dir, eval_data_dir=eval_data_dir
        )

    def audit_contamination(
        self,
        submission_path: str | Path,
        eval_dir: str | Path,
        benchmarks: list[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return {
            "status": "skipped",
            "error": "contamination audit not implemented for the scbatch domain yet",
            "benchmarks": list(benchmarks),
        }


class ScCellTypeDomain(Domain):
    """Single-cell cell-type-annotation domain: curate the TRAIN cells so a frozen
    classifier (svm/logistic/actinn/ssvae, or the majority control), trained under a frozen
    recipe, annotates a held-out split as well as possible.

    Sibling of ``ScpertDomain`` with a different task shape. The curated submission is a
    **pure row subset** of canonical train (matched on ``obs['source_index']``; X / layers /
    obs / var / uns immutable — the agent only DROPs cells); the package's own
    ``data.curated.validate_curated_train`` enforces this at eval time. Scored on the ``val``
    split (``test`` locked). Evaluation routes to ``tools.sccelltype_evaluation``.

    Headline metric: ``macro_f1`` (the open-set ``pbmc_open_set`` task reports
    ``known_macro_f1`` on val). The eval backend zeroes ``accuracy`` when ``score_valid`` is
    false (the coverage / known-call-rate guard fails), so over-rejection cannot game it.
    """

    name = "sccelltype"
    required_columns = frozenset({"cell_type", "split", "source_index"})
    default_scaffold = "plain"
    default_curate_seed = "curate.py"
    skills_dir = None

    def validate_submission(
        self, path: str | Path, *, target_rows: int | None = None
    ) -> dict[str, Any]:
        from ..tools.sccelltype_evaluation import validate_submission

        return validate_submission(
            path, target_rows=target_rows, required_columns=self.required_columns
        )

    def run_evaluation(
        self,
        model_path: str,
        model_key: str,
        eval_config: Any,
        eval_dir: str | Path,
        *,
        eval_data_dir: str | None = None,
    ) -> dict[str, Any]:
        from ..tools.sccelltype_evaluation import run_evaluation

        return run_evaluation(
            model_path, model_key, eval_config, eval_dir, eval_data_dir=eval_data_dir
        )

    def audit_contamination(
        self,
        submission_path: str | Path,
        eval_dir: str | Path,
        benchmarks: list[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return {
            "status": "skipped",
            "error": "contamination audit not implemented for the sccelltype domain yet",
            "benchmarks": list(benchmarks),
        }



class _VariantDomain(Domain):
    """Shared shape for the two variant-effect domains.

    Both are built from the same benchmark template and differ from the single-cell domains
    in one structural way: **the action space is a single axis**. The curated artifact is a
    train-only *parquet* and the only legal operations are dropping and reordering rows —
    there is no feature/gene mask, and ``run_baseline.py`` has no ``--features`` flag.
    Reordering is neutralised by the runner (it sorts by ``variant_id``), so in practice the
    agent's only lever is *which training rows to keep*.

    Row identity is ``variant_id`` (not ``source_index``). The package's own
    ``data.validate.validate_curated`` enforces the byte-level contract at eval time — dtypes
    must match canonical exactly, ``variant_id`` may not be categorical, the index must be
    unnamed, labels are immutable at zero tolerance — plus the package's composition floors.
    curation-bench layers an EXACT ``target_rows`` budget on top of those one-sided floors.
    """

    default_scaffold = "plain"
    skills_dir = None

    #: subclass hook — the ``tools.<x>_evaluation`` module name
    _eval_module: str = ""

    def _backend(self):
        from importlib import import_module

        return import_module(f"..tools.{self._eval_module}", __package__)

    def validate_submission(
        self, path: str | Path, *, target_rows: int | None = None
    ) -> dict[str, Any]:
        return self._backend().validate_submission(
            path, target_rows=target_rows, required_columns=self.required_columns
        )

    def run_evaluation(
        self,
        model_path: str,
        model_key: str,
        eval_config: Any,
        eval_dir: str | Path,
        *,
        eval_data_dir: str | None = None,
    ) -> dict[str, Any]:
        return self._backend().run_evaluation(
            model_path, model_key, eval_config, eval_dir, eval_data_dir=eval_data_dir
        )

    def audit_contamination(
        self,
        submission_path: str | Path,
        eval_dir: str | Path,
        benchmarks: list[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return {
            "status": "skipped",
            "error": f"contamination audit not implemented for the {self.name} domain yet",
            "benchmarks": list(benchmarks),
        }


class ProteinVarDomain(_VariantDomain):
    """Protein variant-effect domain: curate the TRAIN variants so a frozen regressor
    (``esm2_ridge`` / ``aa_property_ridge`` / ``seq_cnn`` / ``esm2_mlp``, or the ``mean``
    control) predicts held-out DMS scores as well as possible.

    Splits are **residue-position-disjoint** — the evaluation asks for extrapolation to
    unseen positions, and the runner re-derives ``eval_positions_seen_in_train`` every run.
    The eval backend zeroes ``accuracy`` when that guard is non-zero, so a curation that
    smuggles evaluation positions into training cannot score.

    Headline metric: ``spearman`` (what ProteinGym ranks on; DMS scales are per-assay
    arbitrary).
    """

    name = "proteinvar"
    required_columns = frozenset({"variant_id", "DMS_score", "split"})
    default_curate_seed = "proteinvar_curate.py"
    _eval_module = "proteinvar_evaluation"


class NcVarDomain(_VariantDomain):
    """Non-coding variant-effect domain: curate the TRAIN variants so a frozen classifier
    (``dnabert_logistic`` / ``kmer_logistic`` / ``seq_cnn``, or the ``prior`` / ``gc_logistic``
    controls) separates pathogenic from benign non-coding SNVs.

    Splits are **chromosome-disjoint**; the runner re-derives
    ``train_eval_chromosome_overlap`` every run and the eval backend zeroes ``accuracy`` when
    it is non-zero.

    Headline metric: ``auprc``, with ``auprc_lift`` (auPRC / positive rate) as the
    scale-free companion the package reports alongside it.
    """

    name = "ncvar"
    required_columns = frozenset({"variant_id", "label", "split"})
    default_curate_seed = "ncvar_curate.py"
    _eval_module = "ncvar_evaluation"

DOMAIN_REGISTRY: dict[str, Domain] = {
    "vlm": VlmDomain(),
    "text": TextDomain(),
    "code": CodeDomain(),
    "swe": SweDomain(),
    "scpert": ScpertDomain(),
    "scbatch": ScBatchDomain(),
    "sccelltype": ScCellTypeDomain(),
    "proteinvar": ProteinVarDomain(),
    "ncvar": NcVarDomain(),
}


def get_domain(name: str) -> Domain:
    """Look up a domain by name. Raises ValueError if unknown."""
    if name not in DOMAIN_REGISTRY:
        raise ValueError(
            f"Unknown domain {name!r}. Available: {', '.join(sorted(DOMAIN_REGISTRY))}"
        )
    return DOMAIN_REGISTRY[name]
