# LESS: Selecting Influential Data for Targeted Instruction Tuning

## One-line decision
Read this card for its mechanism — select rows by gradient similarity to a handful of examples from the tasks you are scored on — and for the one number that closes every cheap imitation of it: gradients taken before warmup training score at random. Do not run the pipeline itself unless you can afford `N` per-example backward passes over the entire pool.

## Skill metadata
- **Skill type**: targeted selection by Adam-aware gradient influence against a task-specific validation set
- **Paper kind**: operational-method
- **Actionability**: low — the mechanism is the reference definition of influence, but the datastore costs one batch-size-1 backward pass per row per checkpoint
- **Evidence quality**: full_paper

## Goal
Given a pool `D` and a small validation set drawn from the target task, score every pool row by how much training on it would reduce validation loss *under Adam*, and keep the top few percent. LESS is the canonical **targeted** method: the target task is an explicit input, not an emergent property of the selection.

## Problem signature
- Modality: text instruction-response pairs.
- Data state: unlabelled pool plus a few-shot validation set per target subtask.
- Model requirement: a model you can run **backward** passes on, once per pool row per checkpoint, after a warmup LoRA training run.
- Scale regime: pool **270,679** rows (Flan V2 100,000 + CoT 100,000 + Open Assistant 1 55,668 + Dolly 15,011); budget **5%**, about 13.5K rows. **No pool larger than that and no budget ratio below 5% is evaluated.**
- **Pool size is not varied.** One pool, one size; the paper makes no claim about behaviour as the pool grows.
- Models tested: **Llama-2-7B, Llama-2-13B, Mistral-7B** in the main results, three random seeds with standard deviations reported. Appendix D.5 additionally reports Pythia at 14M through 12B, but that table did not render in either HTML source read, so no numbers from it are verified here. Its verbatim claims are that "LESS consistently outperforms random selection across different model scales" and that "models as small as Pythia-14M can still effectively select data for larger Pythia models despite not being able to solve the task themselves" — note that both are about small models as **selectors** for larger targets, not about small targets.
- Benchmarks: **MMLU, TydiQA, BBH.** Nothing else is measured.

## Use when
- The target tasks are known and you hold examples of them. This is the condition the whole method is built around.
- You can afford `N` forward+backward passes over the whole pool at batch size 1.
- You want the reference definition of "influence" that the cheap representation-similarity methods are approximating.

## Do not use when
- Your compute budget is a handful of training runs. The warmup and gradient stages both cost more than the run they would inform.
- You cannot run the warmup step. Gradients from the **base** model score 46.2 against random's 46.0 — the method collapses to random. The warmup is the method, not a detail.
- Your pool is much larger than a few hundred thousand rows. A later large-scale study could not afford LESS at 5.8M and said so explicitly (`## Implementation notes`).

## Required inputs
- **pool** `D`: instruction rows.
- **validation sets** `D_val^(j)`, one per target subtask, formatted **as the benchmark is evaluated**, few-shot prompt included. The paper uses 285 examples over 57 MMLU subtasks (5-shot), 69 over 23 BBH subtasks (3-shot), 9 over 9 TydiQA subtasks (1-shot). Small sets suffice; this part is cheap.
- **base model** with LoRA-trainable attention matrices.
- **`N` checkpoints** from a warmup LoRA run, plus that run's learning-rate schedule `η̄_i`, which weights each checkpoint in the influence sum.

## Optional inputs
- **more warmup data**: the warmup fraction is a measured, monotone knob with diminishing returns (`## Parameters to set`).
- **a per-task quota** in place of the paper's max-aggregation, if you are targeting several benchmarks of unequal difficulty.
- **a foreign gradient store**: the paper's LESS-T variant selects with one model's store and trains another, so the selector need not be the trainee.

## Outputs
- **a gradient datastore**: `N x d` floats per pool row, plus a much smaller validation-side store built the same way.
- **a per-row influence score per target subtask**, and their max — a dense ranking that supports any budget without recomputation.
- **the selected subset** at the chosen ratio.

## Assumptions and prerequisites
- The warmup run is load-bearing. An untrained model's gradients carry no task influence, and the paper measured exactly that.
- Per-example gradients cannot be averaged over a batch. A batched backward returns the mean gradient, which silently destroys the signal.
- The derivation is asymmetric by design: an **Adam** update on a training point, and its effect on validation loss measured through a plain **SGD** gradient.
- The validation examples must be in evaluation format. Similarity between a letter-answer query and a chat-formatted pool row is not obviously meaningful.

## Procedure
1. **Warmup LoRA training**
   Action: Sample a small fraction of `D` uniformly and LoRA-train for `N` = 4 epochs, checkpointing after each to give `{θ_i}`. Published settings: LoRA rank 128, alpha 512, dropout 0.1, on all attention matrices; peak LR 2e-5; batch size 128.
   Why: Gradients of an untrained base model carry no task influence — the ablation is the evidence, not an intuition.
   Note: This is an ordinary training run over a few percent of the pool, and it is the cheapest stage of the pipeline. Do not skip it to save time; skipping it is measured as buying nothing.
2. **Build the training-side gradient datastore**
   Action: For every row `z` and checkpoint `θ_i`, compute the LoRA gradient at **batch size 1**, convert it to the Adam update direction `Γ(z, θ_i) = m/(sqrt(v) + ε)` using the warmup optimizer moments, then project to `d` = 8192 with a Johnson-Lindenstrauss matrix with Rademacher entries `Π_ij ~ U({-1, +1})`, using the memory-efficient online projection of Park et al. (2023).
   Why: The LoRA gradient is "less than 2% the size of θ" but still unstorable per row; `d` floats per row per checkpoint is storable.
   Note: This is the step that blows the budget, and it is the one that does not amortise — per-example gradients resist batching by construction.
3. **Build the validation-side store**
   Action: The same projection, but store the plain **SGD** gradient `∇ℓ(z'; θ_i)` for validation points rather than the Adam update.
   Why: The derivation is asymmetric — an Adam step on a training point, its effect on validation loss.
   Note: Cheap, because the validation sets are tiny. Getting this direction backwards is a silent correctness bug, not a performance one.
4. **Score**
   Action: `Inf_Adam(z, D_val^(j)) = Σ_{i=1..N} η̄_i · cos( ∇ℓ(z'; θ_i), Γ(z, θ_i) )`.
   Why: The learning-rate weights make later checkpoints count in proportion to the step size they would actually be trained at.
   Note: The scores are dense and reusable — once the datastore exists, changing the budget or the target mix costs nothing.
5. **Aggregate by max over subtasks, then take the top fraction**
   Action: Final score is `max_j Inf_Adam(z, D_val^(j))`.
   Why: A row useful for one subtask should not be diluted by the dozens of others.
   Note: `max` has no per-task quota, so one task can absorb the whole budget. The paper ran `max` *within* one benchmark's subtasks; running it across several benchmarks of unequal difficulty is not the tested configuration.
6. **Train on the selection**
   Action: LoRA SFT with the same hyperparameters as the warmup, 4 epochs.
   Why: Keeping the training recipe fixed is what makes the comparison against a random subset a comparison of data.
   Note: Run that random control at the same budget in the same batch; the paper's own margins over random are a few points, and its baselines are seeded three ways for a reason.

## Parameters to set
- **N (checkpoints)** — Role: how many warmup epochs contribute gradients. How to set: more is better, linearly more expensive. Default/range: 4; `N`=1 also measured. Effect: `N`=1 scores 47.8 against `N`=4's 49.3 and random's 46.0 — half the margin at a quarter of the gradient cost. This is the only knob that changes the cost/benefit ratio.
- **warmup fraction** — Role: how much data the warmup run sees. How to set: as much as is cheap; returns diminish fast. Default/range: 5%; also measured at 25% and 100%. Effect: 5% → 49.3, 25% → 49.9, 100% → 50.5. Most of the value is in the first few percent.
- **d (projection dimension)** — Role: datastore width. How to set: as published. Default/range: 8192. Effect: sets storage linearly; no ablation on `d` appears in the text.
- **validation set size per subtask** — Role: how many target examples define each task. How to set: a handful is enough. Default/range: 1–5 examples per subtask. Effect: negligible cost, and it is the part of the method worth keeping even if the gradients are never run.
- **selection ratio** — Role: how much of the pool survives. How to set: inside the tested regime if possible. Default/range: **5%**, the only ratio evaluated. Effect: anything much tighter is untested here.

## Validation checks
- Confirm the warmup moved the model: compare the gradient-score ranking from the final checkpoint against one from the initial checkpoint. Correlation near 1.0 means you reimplemented random selection at full cost.
- Projection sanity: on a couple of hundred rows, compare exact cosines of unprojected LoRA gradients against projected cosines. Below roughly 0.95 correlation the projection is broken.
- Per-benchmark coverage after max-aggregation: count selected rows whose max was attained on each query group. One group dominating means collapse.
- Compare the selected set's provenance histogram against the pool's. Reproducing the pool's proportions means the method is behaving like random.
- Log tokens as well as rows for the selection, for the reason in the adaptation notes.

## Failure modes
- **Skipping warmup to save time.** Base-model gradients score 46.2 against random's 46.0. You pay the whole gradient bill and buy nothing — and an off-the-shelf chat model as the gradient source scores the same 46.2, so substituting one does not rescue it.
- **Batching the per-example gradients.** A batched backward returns the mean gradient, not per-row gradients. Silent, and it destroys the signal entirely.
- **Max-aggregation monoculture.** Running `max_j` across several benchmarks of unequal difficulty routes budget to whichever has the densest high-similarity neighbourhood. That is not the tested configuration.
- **Assuming the 7B ranking holds at smaller scale.** The margin over random already shrinks from about +3.3 average at 7B to about +1.9 at 13B, and nothing below 7B is verified as a *target* — only as a selector.
- **Reading 5% as covering a much tighter ratio.** A budget several times smaller, from a pool several times larger, is a different problem, and the paper reports nothing there.
- **Getting the Adam/SGD asymmetry backwards** between the two stores. It produces a plausible-looking score that is not the quantity the derivation is about.

## Adaptation notes for instruction data selection
- **Query sets are essentially free, and they are the part worth keeping whether or not the gradients ever run.** Standard benchmarks ship prompts, and the paper used only a few hundred examples across all its target subtasks. Building the query set is cheap work with wide reuse — every targeted method in this library consumes the same artifact.
- **Query-format mismatch is a real risk.** A multiple-choice benchmark's scored response is a single letter; an instruction-following benchmark's is a free-form completion checked by a rule. Decide and record the query formatting before spending anything on gradients.
- **Targeting matches what heterogeneous instruction pools actually get wrong.** A large fraction of such a pool — safety, refusal and multilingual data — is measured by no academic benchmark, while the sources shaped like the benchmark you care most about can be a very small slice. A targeted family is the right shape for that problem; paying for this particular member of it is the issue.
- **Rows are not tokens.** The method selects by row. When per-source median lengths span an order of magnitude, a fixed row budget changes the training token count by a large factor, which moves the effective LR schedule and the wall-clock of every later run.
- **The substitute is the cached-embedding method**: position-weighted mean-pooled last-layer hidden states, cosine similarity to query points drawn from the target benchmarks, round-robin instead of max. One forward pass, no backward pass, reusable. It keeps LESS's transferable idea — *targeting a known evaluation with a small query set* — and drops the part that cannot be paid for. Two sourced cautions, neither invented: LESS's own representation baseline, which uses last-token pooling and max aggregation, scored *below* random on all three of its benchmarks; and the variant that wins in the large-scale study differs precisely in the pooling and the aggregation. The substitute buys the targeting only if those details are implemented.
- **The one number to reuse without running anything**: base-model gradients ≈ random (46.2 versus 46.0). Any cheap "gradient-flavoured" shortcut that skips warmup training has already been measured, and it measured as nothing.

## Implementation notes
- **Reported compute** (Table 4; single A100-80GB GPU hours, on the paper's own 270K pool with a 7B model at `N`=4): warmup LoRA training **66 h**, gradient features **48 h**, data selection **under 1 minute**, datastore **17.7 GB**. The selection step is free; the datastore build is the entire cost.
- **The scaling rule for passes over the pool**: one warmup LoRA run of 4 epochs over the warmup fraction, then **`N` forward+backward passes over every row at batch size 1**, each followed by a `d`-dimensional projection. That is `N x |D|` per-example gradients, and per-example gradients do not batch, so this stage does not amortise the way a forward sweep does.
- **The scaling rule for storage**: `|D| x N x d x 2` bytes in fp16, i.e. **`N·d` floats per row**. The paper's reported 17.7 GB checks out exactly against this formula at its own pool size, so scale the formula rather than the figure. Storage is the survivable part of the pipeline; compute is not.
- **`N` = 1 removes three quarters of the gradient stage but none of the warmup**, and recovers roughly half the method's margin over random.
- **A later large-scale study did not run LESS at its largest pool**, stating that it "does not report LESS performance using the 5.8M pool as it requires computing gradients three times over all 5.8M samples in the pool" — beyond the compute it had. At the smaller pool where it did run LESS, a cheap cached-embedding method beat random by more than LESS did.
- **To challenge any cost estimate before committing**, time the per-example gradient on a thousand rows and extrapolate; the batch-size-1 constraint makes throughput hard to guess from forward-pass numbers.

## Evidence from the paper
- Setting: three 7B–13B models, a 270K-row pool, a 5% budget, LoRA training, three random seeds with standard deviations reported, evaluated on MMLU, TydiQA and BBH.
- LESS beat random selection in eight of the nine model-by-benchmark cells and beat training on the full pool in several of them. The margin shrinks as the model grows — roughly +3.3 average at 7B against roughly +1.9 at 13B.
- **The warmup is the method.** Gradients taken from the base model, or from an off-the-shelf chat model, score **46.2** against random's **46.0** — indistinguishable from doing nothing. More warmup helps monotonically with diminishing returns: 5% of the pool gives 49.3, 25% gives 49.9, 100% gives 50.5.
- **The cheap baselines it beats are exactly the ones you would otherwise reach for.** Word-frequency (BM25), n-gram (DSIR) and last-token representation similarity (RDS) "show minimal improvement over random selection", and the representation baseline scored *below* random on all three benchmarks. That baseline differs from the position-weighted, round-robin variant that wins in the large-scale study — the pooling and aggregation details are what separate a losing representation method from a winning one.
- **Fewer checkpoints recover about half the margin.** `N`=1 scores 47.8 against `N`=4's 49.3 and random's 46.0, at a quarter of the gradient cost.
- **Selection transfers across models.** Using one model's gradient store to select data for a different model scored at or above random in all six transfer cells, and above the target model's own store on two of them — so the selector need not be the trainee.
- **Compute is reported explicitly and is part of the finding.** The warmup and gradient-feature stages dominate the pipeline while the selection step itself takes under a minute; the method's cost lives entirely in building the datastore.

## Source paper
- **Title**: LESS: Selecting Influential Data for Targeted Instruction Tuning
- **Year**: 2024. **Venue**: ICML 2024
- **Paper ID**: arxiv-2402.04333
- **URL**: https://arxiv.org/abs/2402.04333
- **arXiv ID**: 2402.04333 (full text read at https://arxiv.org/html/2402.04333v3 and the ar5iv rendering; appendix D.5 did not render in either)
