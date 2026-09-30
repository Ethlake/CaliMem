# D2 Pruning: Message Passing for Balancing Diversity and Difficulty in Data Pruning

## One-line decision
Use this skill when you already have a per-row difficulty score and embeddings and want to keep the hard rows without letting one crowded neighbourhood eat the budget; avoid it at very aggressive pruning, where simple stratified sampling over the difficulty range was the stronger baseline.

## Skill metadata
- **Skill type**: graph message passing that folds neighbourhood density into a difficulty score, then greedy selection with neighbour suppression
- **Paper kind**: operational-method
- **Actionability**: high — two hyperparameters, an O(n) selection loop, and released code; the difficulty score and embeddings are assumed to exist already
- **Evidence quality**: full_paper

## Goal
Combine example difficulty and data diversity in one selection rule, instead of choosing between a difficulty ranking that collapses onto a few dense regions and a geometric method that fills the budget with easy rows.

## Problem signature
- Modality: modality-agnostic. Evaluated on image classification, on text classification and natural language inference, and on an image-text web corpus.
- Data state: every row carries an embedding and a scalar difficulty score. Both normally come from a model already trained on the full pool.
- Scale regime: from 2K rows up to 12.8M; pruning rates swept from 30% to 90% removed.
- Model requirement: a model trained or fine-tuned on the full dataset, or a self-supervised encoder if you accept the weaker unsupervised variant.

## Use when
- Your difficulty signal is real but your hardest rows are near-duplicates of each other.
- You are keeping a large fraction of the pool — this is where the method beat every baseline tested.
- You want one algorithm that degrades gracefully into a pure-density selector when no difficulty score exists.

## Do not use when
- You are pruning very hard. At 90% removed, coverage-based stratified sampling was ahead on two of the three vision datasets.
- Your pool is already low-redundancy. On an adversarially constructed dataset, every method including this one converged to random at the highest pruning rate.
- You have no model trained on the pool. The authors name this dependency as their core limitation: it rules out using the method to build a dataset from scratch.

## Required inputs
- **embeddings**: one vector per row, used only for Euclidean distances. The paper used penultimate features from the trained model, the RoBERTa `[CLS]` representation for text, and CLIP embeddings for the web corpus.
- **difficulty scores**: one scalar per row. Forgetting counts, area-under-the-margin, prediction variance, self-supervised prototypicality, and raw CLIP score were all used interchangeably.
- **budget**: how many rows to keep.

## Optional inputs
- **nothing at all for difficulty**: initialising every node to a constant turns the method into pure neighbourhood-density ranking, which is how the self-supervised variant runs.
- **an outlier cutoff on the difficulty score**, as the compared stratified baseline uses to drop mislabelled extremes before selecting.

## Outputs
- **selected subset** at the requested budget.
- **updated difficulty scores** per row, difficulty blended with neighbourhood density; useful on their own for inspecting which regions the pool over-covers.
- **the k-nearest-neighbour graph**, which the paper reuses to extract semantic sub-populations for qualitative inspection.

## Assumptions and prerequisites
- Distance in the embedding space stands in for semantic similarity, so close rows are treated as substitutes for each other.
- Hard rows concentrate in sparse regions and easy rows in dense ones — the empirical regularity the whole design leans on.
- The difficulty distribution is heavily skewed toward easy rows, which is why a plain top-k on difficulty both misses dense regions and over-samples one part of the space.

## Procedure
1. **Score and embed every row**
   Action: Train on the full pool, then read off a difficulty score and an embedding per row.
   Why: Both node features and edge weights are derived from this one model.
   Note: The score function is a free choice. The paper used forgetting counts on small image sets, area-under-the-margin on the large one, and prediction variance for text because the text models trained for too few epochs for forgetting to be meaningful.
2. **Build a sparse k-nearest-neighbour graph**
   Action: For each row, connect it to its k nearest neighbours by Euclidean distance in embedding space; leave every other edge at zero.
   Why: A dense graph is unnecessary and quadratic; only the local neighbourhood matters for the density correction.
   Note: One graph is built over the whole pool. On the 12.8M-row corpus the neighbour lookup was done with faiss on CPU; on smaller sets a GPU brute-force pass took under two minutes.
3. **Weight edges by an RBF kernel of the distance**
   Action: Set the edge weight to exp(-gamma_f times the squared distance).
   Why: It converts distance into a similarity that decays smoothly, so a slightly-farther neighbour still contributes.
   Note: The forward kernel width was fixed at 1.0 in every experiment and never tuned; only the reverse one was swept.
4. **Run one step of forward message passing**
   Action: Each node adds to its own difficulty the edge-weighted difficulties of its k neighbours.
   Why: This is where difficulty and density fuse. A node that is far from its neighbours but hard scores like a node that is close to its neighbours but easy, so both sparse-hard and dense-easy regions surface.
   Note: One step only. Repeating it would smear scores across the graph and erase the local contrast the selection step depends on.
5. **Select greedily by updated score**
   Action: Take the highest-scoring node, add it to the subset, and repeat.
   Why: The updated scores already encode both factors, so a plain argmax is all the selection rule needs.
   Note: Selection is O(n) in the paper's implementation and its runtime is proportional to the subset size, not the pool size.
6. **Reverse-message-pass after every pick**
   Action: Subtract from each neighbour of the selected node the selected node's score scaled by exp(-gamma_r times their squared distance).
   Why: Without this the greedy loop walks straight down one hard, tightly-clustered neighbourhood and never leaves it.
   Note: The suppression is distance-graded on purpose — a near neighbour is penalised more than a far one — and gamma_r is the knob that decides how much diversity you buy. A smaller gamma_r means a wider, harder penalty.
7. **Set gamma_r from your pruning rate, not from a default**
   Action: Sweep gamma_r over [0, 1] and pick per budget.
   Why: Across all six datasets in the paper's hyperparameter tables the best value falls as the pruning rate rises — 0.8 to 1.0 when keeping most of the pool, exactly 0.0 at the most aggressive rate.
   Note: The best k did not move monotonically and is worth a separate small sweep. The paper's prose describes the k direction inconsistently between two sections; trust the sweep, not a remembered rule.

## Parameters to set
- **k** — Role: neighbourhood size for both message-passing directions. How to set: sweep; it interacts with gamma_r rather than acting alone. Default/range: swept over {1, 5, 10, 15} on the small sets, with best values up to 100 on the largest. Effect: larger k widens both the density correction and the suppression, so it amplifies whatever gamma_r is already doing.
- **gamma_r** — Role: width of the reverse suppression kernel; the diversity-versus-difficulty dial. How to set: high when keeping most of the pool, driving to zero as the budget tightens. Default/range: 0.0 to 1.0. Effect: at 1.0 suppression is negligible and the subset tracks the difficulty ranking; at 0.0 every neighbour of a pick is heavily discounted and the subset spreads over the whole space at an even difficulty level.
- **gamma_f** — Role: width of the forward kernel that mixes neighbour difficulty into a node. How to set: leave alone. Default/range: 1.0 throughout. Effect: never varied in the paper, so any other setting is unvalidated.
- **difficulty score function** — Role: the node feature. How to set: choose one your training loop can already produce. Default/range: forgetting, area-under-the-margin, variance, prototypicality, or an external quality score. Effect: swapping it changes the method's behaviour more than either kernel does; setting it to a constant reduces the method to density-only selection.
- **pruning rate** — Role: fraction removed. How to set: this is usually given, but it determines the two settings above. Default/range: 30% to 90% removed, tested. Effect: it is the regime variable — the method's advantage is largest in the middle of this range and disappears at the top of it.

## Validation checks
- Always run random selection at the same budget. On the largest image dataset random was within a point of the method at low pruning rates and beat several difficulty-only baselines outright.
- Also run stratified sampling across difficulty bins as the second control; it is the baseline that wins at high pruning rates, so omitting it can make a weak configuration look good.
- Plot the difficulty histogram of your selected subset. The paper's diagnosis is directly readable there: skewed hard for low pruning rates, flat across the range for high ones.
- Set node features to a constant and rerun. If the constant-feature subset performs about as well as the scored one, your difficulty signal is contributing nothing — that is exactly the control the paper runs.
- Traverse the graph to pull out a few neighbourhoods and look at what was kept versus dropped inside each; this is how the authors found both the near-duplicate removals and the embedding-driven mistakes.

## Failure modes
- Errors in the embedding space propagate. The paper shows a cluster where images of dolphins were dropped because the encoder placed them next to a picture of open water.
- Difficulty-only scores collapse below random at high pruning rates — dramatically so, several of the compared scores falling to near-chance — because the hardest rows are also the most mutually redundant and, often, the most mislabelled.
- Coverage-based stratified sampling overtakes this method at the most aggressive pruning rate, so a single configuration carried across a whole budget sweep will be wrong at one end of it.
- The unsupervised variant, with density but no difficulty, improved on the prototypicality baseline yet still lost to random pruning on the large image benchmark. Density alone is not enough.
- On a deliberately non-redundant pool there is nothing for the diversity half to remove, and every method converges toward random.
- Because scores and embeddings both come from a model trained on the pool, the subset inherits that model's biases, and the method cannot be used to build a dataset before such a model exists.

## Adaptation notes for code data selection
- This is the exact failure a code pool induces: competitive-programming problems, one library's API surface, and one repository's idioms each form a tight hard cluster, so a difficulty-only selector spends its budget inside one of them. The reverse pass is what stops that.
- Any per-row code signal can serve as the node feature — instruction-following difficulty, loss or perplexity under the model being trained, an inverted unit-test pass rate, an inverted judge score — since the algorithm only requires a scalar where higher means keep.
- The corpus-filtering application is the closest analogue for an unlabelled code pool: an external per-row quality score was used as the difficulty and encoder embeddings supplied the distances, over a single global graph with no class partition.
- Embedding choice decides what counts as a duplicate. In that same application, using both available embedding spaces together was best, one alone helped less, and the other alone did not help and hurt one benchmark — so test combinations rather than assuming.
- The published operating rule transfers cleanly: keeping a large slice of the pool favours a hard-skewed subset, keeping a small slice favours an even spread over the difficulty range.

## Implementation notes
- Cost splits into graph construction, which includes the neighbour search and the single forward pass, and iterative selection. On a 32-core CPU with 8 workers the largest image dataset took about 23 minutes end to end for full ranking, and the 12.8M-row web corpus about an hour, most of it neighbour indexing and graph construction.
- Iterative selection cost is proportional to the subset, not the pool, so tighter budgets are cheaper.
- Only the selection step depends on the budget; the graph and the forward pass are computed once and reused across a budget sweep.
- Reference implementation: https://github.com/adymaharana/d2pruning

## Evidence from the paper
- The method's stated advantage is bounded by pruning rate: it improved on prior methods up to roughly 70% removed, and at 90% the coverage-based stratified baseline was ahead on the two harder image datasets.
- Difficulty-only selection fails in a specific and severe way at high pruning rates. Several score-based baselines fell far below random on the image benchmarks, and on the text-classification set some dropped to roughly chance accuracy, while this method stayed within about one and a half points of full-data performance at 90% removed.
- Random pruning is a strong baseline that the paper does not hide: on the largest image dataset it was described as surprisingly good at low pruning rates and hard to beat.
- On an adversarially built inference dataset — deliberately low-redundancy — this method gained about 1.7 points over random at 80% removed while stratified sampling gained almost nothing, but at 90% removed all three were equal.
- Setting node features to a constant instead of difficulty scores produced a subset barely different from random sampling, which is the paper's own evidence that the difficulty signal, not the graph, carries the gain.
- Applied to filtering a large image-text web corpus, using an external quality score as difficulty, it improved average zero-shot transfer by about a point over the score-only baseline at the same budget, with a roughly four-point gain on the most heterogeneous evaluation group — the paper's argument that the diversity half buys generalisation specifically.
- Qualitatively, the selected subsets avoid perceptual near-duplicates and prefer a composite example over the several examples whose content it subsumes.

## Source paper
- **Title**: D2 Pruning: Message Passing for Balancing Diversity and Difficulty in Data Pruning
- **Year**: 2023
- **Venue**: arXiv preprint
- **Paper ID**: arxiv-2310.07931
- **URL**: https://arxiv.org/abs/2310.07931
- **arXiv ID**: 2310.07931v1
