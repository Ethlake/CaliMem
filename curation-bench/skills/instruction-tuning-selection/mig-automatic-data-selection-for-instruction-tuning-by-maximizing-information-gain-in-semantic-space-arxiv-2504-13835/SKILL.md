# MIG: Automatic Data Selection for Instruction Tuning by Maximizing Information Gain in Semantic Space

## One-line decision
Use this when you need a diversity-aware selector that stays cheap on a large pool: MIG scores a *dataset* rather than a row by depositing quality-weighted information onto a label graph and passing it through a concave function, so the per-candidate score is a sparse dot product against a small aggregate state instead of a distance to every selected row — but its published pipeline depends on three released annotation artifacts (a tagger, a quality scorer, a sentence embedder), and without them the objective degenerates into equal-stratified sampling.

## Skill metadata
- **Skill type**: diversity-and-quality selection by submodular maximisation over a semantic label graph
- **Paper kind**: operational-method
- **Actionability**: medium-high — the objective, the greedy, and the cost profile are fully reimplementable from the paper; the annotations are released artifacts you must either fetch or substitute, and no substitute is tested
- **Evidence quality**: full_paper

## Goal
Score a *dataset*, not a row: model the semantic space as a weighted label graph, let each row deposit information proportional to its quality onto the labels it carries, pass that information through a concave function so that labels already saturated stop paying, and greedily add the row with the largest marginal information gain until the budget is met.

## Problem signature
- Modality: multi-turn-capable instruction data, `d_i = {(q_i^j, r_i^j)_{j=1..M}, L_i, s_i}` — query/response rounds, a **label set** `L_i`, and a scalar **quality score** `s_i`.
- Data state: large open-source mixtures where quality and diversity are both uncontrolled. Three pools were used: Tülu-3, OpenHermes 2.5 (1M rows over 16 origins), and `X_sota` (306K).
- Scale regime: pools from roughly 300K to 1M rows; budgets **6K / 10K / 20K / 50K**, i.e. selection ratios from about 1% up to **5.3%**. The main comparison and the grid-search optimum are both at 5.3%; the smaller budgets are reported only as a blended average.
- Model sizes tested: Llama3.1-8B, Mistral-7B-v0.3, Qwen2.5-7B — all 7–8B, all full-parameter SFT at lr 5e-6, batch 128, max length 4096; no LoRA and nothing below 7B. Evaluation is six knowledge benchmarks (ARC, BBH, GSM, HumanEval, MMLU, IFEval) averaged as `Avg_obj` plus three LLM-judge benchmarks (AlpacaEval-v2, MTBench, WildBench) averaged as `Avg_sub`, with the headline `Avg` the mean of the two.
- Model requirement: a tagger, a quality scorer, and a sentence-embedding model. **No LLM forward pass over the pool is needed by the selection itself.**

## Use when
- The pool is large and you need the selector to be cheap. MIG's state is a K-vector, not an N×N kernel; this is the whole design.
- You already have, or can cheaply manufacture, discrete labels per row. That is the only hard requirement.
- You want quality and diversity balanced by one objective rather than by a two-stage heuristic ("rank by quality, then dedup").

## Do not use when
- You have no labels and no way to make them. Everything downstream of the label graph is undefined.
- The base model is the variable you care about. Base-model dependence is real and lands unevenly: on one of the three bases MIG lost to random on BBH, MMLU and IFEval simultaneously while winning the average through ARC, HumanEval and the preference benchmarks.
- Your headline metric is knowledge benchmarks only. Half of the reported `Avg` is an LLM-judge score, and the paper does not break out `Avg_obj` at the smaller budgets.

## Required inputs
- **pool** `D_P` of rows.
- **label set** `L`, size `K`. Paper: InsTagger tags, normalized by frequency (threshold 2 → 9,471 tags) then semantically aggregated with E5-Mistral-7B-Instruct embeddings + DBSCAN at similarity 0.05 → 6,738 tags, of which 3,059 / 4,531 / 5,166 were used on the three pools.
- **label embeddings** for the edge weights. Paper: E5-Mistral-7B-Instruct, cosine, **threshold T = 0.9** (edges below T are deleted).
- **quality score** `s_i` per row. Paper default: **DEITA scores** (its released quality + complexity scorers).
- **budget** `N`.

## Optional inputs
- **a substitute label source** when the released tagger is unreachable: cluster row embeddings and use cluster ids as labels, with centroids as label embeddings. Untested by the paper, and see Adaptation notes before relying on it.
- **a substitute quality score**: the paper measured its own preference ordering as DEITA > IFD > tag count > constant, and computes IFD "directly using base LLMs for efficiency". A **constant `s_i`** is the paper's own control arm and remains a legal setting of the objective.

## Outputs
- **selected subset** of size `N`, chosen greedily under a submodular objective, so it carries the standard `(1 − 1/e)` approximation guarantee.
- **a per-label information vector** over the selected set, which is the diagnostic for whether the objective actually flattened the label distribution.
- **an implied composition change**: the realized per-source or per-cluster distribution of the selection, which will differ deliberately from the pool's.

## Assumptions and prerequisites
- Rows carry discrete semantic labels and those labels are meaningful — the whole objective is defined over the label graph, not over row embeddings.
- The label set is at the right granularity: both sweeps in the paper were **unimodal**, so too few labels and too many labels are both worse than the tuned value.
- Quality and diversity can be traded off by one concave function; the concavity is what makes the objective submodular and the greedy justified. The label graph must also carry real semantic structure — if propagation across it is worth nothing, the objective has degenerated (see Adaptation notes).

## Procedure
1. **Get labels `L_i` per row**
   Action: Tag each row with an instruction tagger, normalize tags by frequency, then aggregate them semantically with an embedding model plus DBSCAN so that near-duplicate tags collapse.
   Why: The label set *is* the semantic space MIG optimises over; its granularity is a tuned parameter, not an implementation detail.
   Note: The published tagger is a released checkpoint. If it is unavailable, clustering row embeddings and using cluster ids gives *hard, single-label* assignments where the paper has *soft, multi-label* — that difference is what determines whether MIG is doing anything.
2. **Get quality scores `s_i`**
   Action: Score every row with a released quality scorer.
   Why: `s_i` is the amount of information a row deposits; it is how quality enters an otherwise purely diversity-driven objective.
   Note: The paper's measured ordering of scorers is DEITA > IFD > tag count > constant. Any length- or turn-correlated scorer will quietly reallocate away from short single-turn content.
3. **Build the label graph**
   Action: `w_pq = σ[w(l_p,l_q) ≥ T] · w(l_p,l_q)` — cosine similarity between label embeddings, hard-thresholded at `T` to keep the `K×K` adjacency `W_L` sparse.
   Why: Edges are what let information deposited on one label saturate its semantic neighbours too.
   Note: Lower `T` means a denser graph, more compute, and more noise from the embedding model; the sweep was unimodal.
4. **Build the propagation matrix**
   Action: `a_pq = α·w_pq / (w_p + α·Σ_{k≠p} w_pk)` with `w_p = 1`.
   Why: `A` spreads each row's information across neighbouring labels so that coverage is measured semantically rather than by exact label match.
   Note: The off-diagonal is as printed, but the diagonal convention is **not spelled out in the paper**. Taking `a_pp = w_p / (w_p + α·Σ_{k≠p} w_pk)` makes each column sum to exactly 1, which is the only reading under which `A` conserves information — implement it that way and record the assumption.
5. **Deposit information and score the dataset**
   Action: Row `i` becomes a binary label vector `v_i ∈ {0,1}^K` with raw information `e_i = s_i · v_i` and propagated information `ê_i = A e_i`; the dataset score is `E(D) = Φ(A Σ_{i∈D} s_i v_i)`, where `Φ` applies a concave scalar `φ` elementwise then sums.
   Why: Concavity is the mechanism — a label that has already received a lot of information pays less for the next row that lands on it, so saturated regions stop attracting budget. This is what turns a row into a contribution to the *dataset's* score rather than a score of its own.
   Note: `E` is proved **submodular** in Appendix C directly from the concavity of `φ`, which is what licenses greedy. Information is per-row and length-blind, so two selections of equal row count can differ several-fold in training tokens.
6. **Greedy select**
   Action: At each step compute the gain vector once — `G_k = A Φ'(A Σ_{i∈S} e_i)`, a length-`K` vector — then pick `argmax_{d ∈ pool} G_k · e_d`. Repeat until `|S| = N`.
   Why: **This is the trick that makes MIG cheap.** The candidate score is a sparse dot product over that row's few labels, not a distance to every already-selected row.
   Note: The usual submodular accelerations (lazy greedy, stochastic greedy) buy nothing here, because scoring all candidates is already one vectorized pass. If it is still too slow, select in blocks between gain-vector recomputations.
7. **Finetune**
   Action: Full SFT on the selected rows — Llama-Factory, batch 128, lr 5e-6, warmup ratio 0.03, max length 4096, **3 epochs**.
   Why: The epoch count was grid-searched jointly with the budget rather than fixed.
   Note: The epoch optimum moves with budget *and* with selection method, so a comparison at one fixed epoch count can invert the ranking.

## Parameters to set
- **`φ` (information score function)** — Role: the concavity that converts "more rows on this label" into diminishing returns; this single function is what balances quality against diversity. How to set: sweep the exponent. Default/range: `φ(x) = x^0.8` was best on both knowledge and preference benchmarks; `φ(x) = 1 − e^{−αx}` was the other family tested. Effect: faster-decaying `φ` pushes harder toward flat label coverage.
- **`K` (label set size)** — Role: granularity of the semantic space. How to set: sweep; do not assume monotonicity. Default/range: swept 839 → 6,738, with tuned values of 3,059 / 4,531 / 5,166 scaling with pool size. Effect: **unimodal** — both too few and too many labels hurt, because oversized label sets "inevitably include outliers or low-quality labels".
- **`T` (edge threshold)** — Role: sparsity of the label graph. How to set: sweep. Default/range: **0.9**, swept 0.8 → 0.94; also unimodal. Effect: lower `T` = denser graph = more compute and more embedding noise.
- **`α` (propagation weight)** — Role: how strongly information spreads to neighbouring labels. How to set: leave at the paper's value unless ablated. Default/range: **1.0**. Effect: propagation versus none was the single largest ablation delta reported in the paper.
- **`N` (budget) and epochs** — Role: jointly grid-searched, not independent. How to set: search them together against a random baseline at the same settings. Default/range: budgets 6K–50K at 2–4 epochs; the joint optimum was the largest budget at 3 epochs. Effect: the epoch optimum shifts with budget, and it shifts differently for MIG than for random.

## Validation checks
- **Compare against random at the same budget *and* the same epoch count.** The paper's grid shows the epoch optimum moving with both budget and method; a fixed-epoch comparison can reverse the result.
- **Report the objective and judge halves of the metric separately.** The smaller-budget results are published only as the blended average, half of which is an LLM judge.
- **Sweep `K` — the curve is unimodal, not monotone.** With substituted labels there is no reason the published optimum is still the peak.
- **Ablate the propagation.** It was the largest single ablation in the paper. If propagation is worth roughly zero on your label graph, the graph is not carrying semantic structure and MIG has degenerated.
- **Check the realized per-source distribution against pool shares, and report token count alongside row count.** A concave objective over labels will *deliberately* flatten the distribution — verify it flattened in the direction you want — and because the information is length-blind, equal row counts do not mean equal token counts.

## Failure modes
- **The quality metric drives the outcome more than the graph does.** The paper's own baselines show one of its candidate `s_i` signals, used as a standalone ranker, scoring several points *below random* on the knowledge average with a large IFEval collapse. Use such a signal only inside MIG's objective, where concavity bounds its influence, and always run a constant-`s_i` control.
- **Base-model dependence is real and asymmetric.** On one of three bases the method was simultaneously negative on BBH, MMLU and IFEval while still winning the reported average through other benchmarks.
- **Length and turn bias is a documented pool-level trap.** On one pool every baseline degraded knowledge benchmarks because "quality metrics, such as DEITA scores and tag counts, are biased toward multi-round, long samples" while math and code are single-turn.
- **Parameters are static and grid-searched, and both structural sweeps are unimodal.** Too many labels is as bad as too few, and too dense a graph adds "computational inefficiencies and noise from the embedding model". The Limitations section concedes there is no procedure for setting `K`, `T`, `α`, `φ` on a new pool other than sweeping — and every sweep point cost a finetune.
- **The published pipeline is artifact-dependent, and it still does not reach full-pool training.** The tagger, the quality scorers and the label embedder are all released checkpoints, so substituting any of them puts you outside every number in the paper; and even with all three, the selected subset beat every selection baseline without reaching the knowledge score of training on the whole pool.

## Adaptation notes for instruction data selection
- **The reduction you must know before proposing anything.** Take MIG with *one* label per row, no propagation (`A = I`), and constant `s_i`. Then `E(D) = Σ_k φ(n_k)` where `n_k` counts selected rows in cluster `k`, the marginal gain of a row in cluster `k` is `φ(n_k + 1) − φ(n_k)`, and because `φ` is concave that is decreasing in `n_k` — so greedy always picks from the currently-smallest cluster and **round-robins to an exactly equal allocation across labels.** That is plain equal-stratified sampling, computable in one line, with no MIG in it. **MIG's entire content is the three things that reduction throws away: multi-label overlap, the propagation matrix `A`, and the variation in `s_i`.**
- **So do not use a coarse, pre-existing partition as the label set.** A per-source label set is two orders of magnitude coarser than anything tested and destroys the mechanism; it also lands on *equal* allocation, which is a different (and separately well-known) baseline rather than a MIG result.
- **To keep MIG doing real work under substituted annotations**, restore at least two of the three discarded ingredients: (a) make labels **soft/multi-label** by assigning each row its top-`m` nearest centroids rather than only its argmin, the closest analogue of a multi-tag tagger; (b) keep the **propagation matrix**, since it was the largest ablation in the paper; (c) supply a **non-constant `s_i`**, with a constant-`s_i` arm as the control.
- **MIG maximises coverage of the *pool's* semantics, which is not the same as coverage of your *benchmarks'* semantics.** Any pool region that is semantically distinct but unmeasured by your evaluation will be among the *first* things a flattening objective protects. The cheap correction is to **restrict the ground set before selecting** rather than to reweight afterwards — but note the paper never tested restricting the ground set.
- **Where the mechanism and instruction-following exposure line up best.** Subsetting a pool at random cost several points of instruction-following relative to full-pool training, and MIG recovered most of that — its largest per-benchmark gain over random. A concave, flattening objective is precisely the thing that up-weights a small distinctive cluster, which makes this the most transferable and most testable prediction on the card: MIG should protect instruction-following where random does not.
- **Decide the multi-turn convention once, and note that the cost profile transfers even when the selection quality does not.** `d_i` is defined over `M` rounds, so you must fix whether the row representation covers the first user turn or the whole conversation — a full-conversation embedding makes long multi-turn sources cluster on *length* rather than topic. Separately, scoring candidates against a small aggregate state instead of against the selected set is what makes any diversity objective affordable at scale, so reformulating a DPP or facility-location idea in MIG's label-space form is the general way to make it fit a budget.

## Implementation notes
- **The selection is cheap by construction and that is the paper's own selling point.** Unlike facility-location or DPP selection, MIG's per-candidate score never touches another *row* — only the K-vector of accumulated label information.
- **Scaling rule.** State is one length-`K` vector plus the sparse membership matrix `V ∈ {0,1}^{N×K}` whose non-zeros are `N × |L_i|`, plus the `K×K` propagation matrix (sparse after thresholding at `T`). Each greedy step costs one length-`K` elementwise `Φ'`, one `K×K` matvec, one sparse `V @ (Aᵀ G)` matvec that scores **all** candidates at once, and one argmax — so the whole run is `O(budget × (K² + nnz(V)))` and never scales with the size of the selected set. In practice that is minutes on CPU, single-threaded, with no GPU.
- **The paper measured sampling time on a single GPU** and reports MIG roughly two orders of magnitude cheaper than the most expensive quality-scoring baselines, which is the basis for the abstract's "over 100-fold" claim. MIG, DEITA, QDIT and CaR are marked as using a GPU; ZIP, IFD, #InsTag and Random are not.
- **The cost actually lands upstream, in annotation.** Tagging, quality scoring and label embedding are each one pass over the pool and are all cacheable forever; the greedy afterwards is a rounding error against them. Memory scales with `K²` and `nnz(V)`, never with `N²`, which is the structural reason no similarity matrix is ever materialised.

## Evidence from the paper
- The method was validated as a *dataset*-level objective: greedy maximisation of a concave function over a propagated label graph beat every quality-based, diversity-based and hybrid selection baseline tested, on the blended average, across three pools and three base models.
- Its most-scrutinised setting is a selection ratio of **5.3%**, which the joint budget × epoch grid chose as optimal; smaller ratios down to about 1% were also run and kept the ordering, but are reported only as the blended average.
- The concave-saturation idea is the load-bearing part: `E` is proved submodular directly from the concavity of `φ`, which is what makes greedy principled rather than heuristic, and `φ(x) = x^0.8` was the best of the two families tested.
- **Propagation across the label graph was the single largest ablation delta in the paper** — turning it off cost more than any other change — which is the paper's own evidence that the graph, not just the label counts, is doing work. Both structural sweeps are **unimodal**: label-set size and edge threshold each have an interior optimum, and the tuned label-set size grows with pool size.
- The gains are not evenly distributed over benchmarks or base models. On one of three bases the method was negative on three knowledge benchmarks at once, and across pools its margin over the best baseline was non-monotone in pool size — so pool size does not predict the margin.
- Selection remained below full-pool training on the knowledge average while beating it on the preference half, so the headline gains the abstract leads with are preference-side. Sampling cost is the other headline: roughly two orders of magnitude cheaper than the most expensive baselines, achieved by replacing pairwise repulsion with concavity over labels.

## Source paper
- **Title**: MIG: Automatic Data Selection for Instruction Tuning by Maximizing Information Gain in Semantic Space
- **Authors**: Yicheng Chen, Yining Li, Kai Hu, Zerun Ma, Haochen Ye, Kai Chen (Shanghai AI Laboratory / Fudan / CMU)
- **Year**: 2025 (v1, 2025-04-18)
- **Venue**: not stated on the arXiv abs page
- **Paper ID**: arxiv-2504.13835v1
- **URL**: https://arxiv.org/abs/2504.13835
- **Full text read**: https://arxiv.org/html/2504.13835v1
- **Project page**: https://yichengchen24.github.io/projects/mig
- **Eval harness used**: OpenCompass, greedy decoding; judge CompassJudger-1-32B
