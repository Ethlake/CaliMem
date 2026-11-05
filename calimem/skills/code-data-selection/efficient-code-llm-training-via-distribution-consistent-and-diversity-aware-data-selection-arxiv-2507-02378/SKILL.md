# Efficient Code LLM Training via Distribution-Consistent and Diversity-Aware Data Selection

## One-line decision
Use this skill when you need a subset of a code-instruction pool that preserves the pool's instruction distribution while staying internally dispersed, and you cannot afford per-row LLM scoring; avoid it when selection must also certify that the code is correct, because nothing in the method reads the response.

## Skill metadata
- **Skill type**: gradient optimisation of continuous prototypes in embedding space, then nearest-neighbour retrieval of real rows
- **Paper kind**: operational-method
- **Actionability**: high — one sentence-encoder pass over the pool plus a 300-step optimisation, with all hyperparameters published and code released
- **Evidence quality**: full_paper

## Goal
Select m rows from n so that the selected features cover the full pool's feature distribution and remain mutually dispersed, replacing discrete greedy search with gradient descent over m free vectors.

## Problem signature
- Modality: single-turn natural-language instruction paired with code; only the instruction is read.
- Data state: unscored. No execution results, no judge scores, no difficulty metric, no labels.
- Scale regime: validated on 92K rows; the sweep covers 5K–25K selected (roughly 5–27% kept), best at 10K.
- Model requirement: a sentence encoder for selection. A code LLM is needed only for the downstream fine-tune.

## Use when
- The pool is a merge of several instruction sources and you want the merge's shape preserved rather than one source swallowing the budget.
- Selection has to be rerun often, or the pool is large enough that a forward pass per row through a scoring LLM is the bottleneck.
- Difficulty-first selectors have already disappointed you on code: in this paper both perplexity and IFD landed below random on several benchmarks.

## Do not use when
- Rows must pass a correctness gate. The authors name the absence of any functional-correctness check as their principal limitation.
- The pool is already deduplicated and close to uniform in embedding space; distribution matching then has little to correct and a diversity-only method costs less.
- You want an aggressive prune. Nothing outside the 5K-of-92K to 25K-of-92K band was measured.

## Required inputs
- **instruction pool**: rows of the form (instruction, code). Only the instruction string enters the method.
- **feature encoder**: a sentence embedding model. The paper used `all-mpnet-base-v2` from sentence-transformers, giving 768-dimensional vectors.
- **budget m**: the number of rows to keep; it is also the number of parameters optimised.

## Optional inputs
- **language filter**: every source was reduced to Python before merging, so the pool is single-language.
- **parameter initialisation**: defaults to m features drawn at random from the pool itself.

## Outputs
- **selected subset** of m rows, one retrieved per optimised parameter.
- **m optimised unit vectors** that act as a compact sketch of the pool and can be reused if the budget is unchanged.

## Assumptions and prerequisites
- The instruction text alone defines the task semantics. That is the paper's stated reason for encoding the instruction and discarding the code.
- Features are L2-normalised, which is what makes cosine similarity and the unit-norm constraint on the parameters consistent with each other.
- A general-purpose sentence encoder separates programming tasks usefully; no code-specific encoder was tried.

## Procedure
1. **Encode the instruction of every row**
   Action: Run the encoder over each instruction only, then L2-normalise, producing the pool feature set.
   Why: Selection happens in continuous feature space, not over the discrete rows, which is what lets gradients replace greedy search.
   Note: Encoding the concatenated instruction and code would change what distance means here; the paper's whole argument is that the instruction carries the task identity.
2. **Initialise m parameters by random sampling from the pool**
   Action: Draw m features at random and copy them into the trainable parameters.
   Why: Starting on the data manifold avoids the first iterations being spent travelling to it.
   Note: This is the only stochastic element; different seeds give different subsets, so fix the seed if you need reproducibility.
3. **Assign every pool feature to its nearest parameter, each iteration**
   Action: Compute cosine similarity between all features and all parameters, divided by the temperature, and take the top-1 parameter per feature.
   Why: The distribution-matching term is the negative mean of those top-1 similarities, so minimising it drags parameters toward whatever region of the pool is currently uncovered.
   Note: The assignment is recomputed inside the loop, not fixed once. Compute the n-by-m similarity matrix in batches; the paper flags memory overflow as the reason.
4. **Add the diversity repulsion between parameters**
   Action: Add the mean over parameters of the log-sum-exp of each parameter's similarity to all *other* parameters, at the same temperature.
   Why: Without it the parameters collapse onto dense regions of the pool, which is what pure distribution matching rewards.
   Note: The two terms are combined with a scaling factor set to 1 and never ablated, so the balance point is untested.
5. **Take a gradient step and renormalise**
   Action: Update the parameters with Adam, then rescale each one back to unit norm.
   Why: The objective is defined on the unit sphere; skipping the renormalisation lets a parameter shrink its way out of the repulsion term.
   Note: 300 iterations, learning rate 1e-3, temperature 0.07, matching the ActiveFT settings the method is adapted from.
6. **Retrieve one real row per parameter**
   Action: For each optimised parameter take the pool feature with the highest similarity to it, and keep the row behind that feature.
   Why: The parameters are continuous points with no corresponding data; the subset must be actual rows.
   Note: Retrieval is independent per parameter, so two parameters that stayed close will retrieve the same row and you will end with fewer than m distinct rows. The paper does not address collisions; check the count and top up if it matters.
7. **Fine-tune on the retrieved subset**
   Action: Train the base code model on the subset alone.
   Why: The claim under test is that the subset beats the whole pool, not that it supplements it.
   Note: The paper fine-tuned DeepSeek-Coder-Base-6.7B for 3 epochs at 4096 sequence length.

## Parameters to set
- **budget m** — Role: subset size and parameter count. How to set: sweep it; the response is an inverted U, not monotone. Default/range: 10K of 92K was the peak; 5K–25K was the tested band. Effect: past roughly 25K every method in the comparison started losing ground, which the authors read as noise re-entering.
- **temperature** — Role: divides both similarity terms. How to set: leave at the inherited value unless you change encoders. Default/range: 0.07. Effect: a small value sharpens the log-sum-exp so repulsion is dominated by each parameter's single nearest neighbour among the parameters; raising it spreads the repulsion over all of them.
- **lambda** — Role: weight on the diversity term against the distribution-matching term. How to set: no guidance is offered. Default/range: 1. Effect: this is the knob the method's whole framing rests on and the paper never varies it; treat any value other than 1 as unvalidated.
- **iterations** — Role: optimisation steps. How to set: fixed, not tuned to convergence. Default/range: 300. Effect: sampling took 13.5 minutes at 92K, so raising this is cheap relative to any scoring-model alternative.
- **encoder** — Role: defines the space the whole method operates in. How to set: any sentence encoder producing normalised vectors. Default/range: `all-mpnet-base-v2`, 768-d. Effect: every notion of distribution and diversity here is inherited from the encoder, so a swap changes the method's behaviour more than any numeric parameter does.

## Validation checks
- Count distinct rows after retrieval and compare against m; parameter collisions silently shrink the subset.
- Always train a random subset of the same size. In this paper random was already within a point of two diversity-only baselines on HumanEval, so a weak method looks fine without this control.
- Sweep the budget rather than trusting a single point. The performance-versus-quantity curve rises then falls for every method compared, so a single budget can rank methods backwards.
- Confirm your pool is genuinely mixed. The gain here comes from reconciling several sources; on a single-source pool there is less distribution to match.

## Failure modes
- Nothing verifies that the selected code runs or is correct, so plausible-but-wrong rows survive selection intact.
- Selecting on the instruction alone means two rows with identical instructions and different-quality responses are indistinguishable to the method.
- The subset inherits the encoder's blind spots. A sentence encoder trained on general text may place two very different algorithms with similar prose descriptions on top of each other.
- Diversity-only selection was unstable across benchmarks in the same comparison — K-Center held up on MBPP but swung on HumanEval — so a mis-set diversity weight can produce a subset that looks fine on one evaluation and not another.
- The whole result rests on one base model, one language, and one evaluation family; the authors state they could not afford to test other languages or larger models.

## Adaptation notes for code data selection
- Encode the natural-language instruction, not the code, and not the two concatenated. This is a deliberate choice, not an implementation shortcut.
- The method needs no metadata columns at all, which makes it the fallback when a pool arrives with no pass rates, no judge scores, and no provenance.
- It is a complement to, not a substitute for, a correctness filter: apply an execution or judge gate first if you have one, then run this over the survivors to fix distribution and diversity.
- Sampling cost is one encoder pass plus a short optimisation, so it scales with pool size far better than any method that runs the model being trained, or a separate scorer, over every row.
- The pool was built by merging Evol-Instruct-Python-26K, CodeExercise-Python-27K, and the Python part of OSS-Instruct-75K into a 92K set; that merge is the kind of heterogeneous pool the method targets.

## Implementation notes
- Selection cost at 92K rows was 13.5 minutes, against 42.5 minutes for K-Center, 3.6 hours for perplexity and IFD, 7.2 hours for DEITA, and 19.9 hours for DQ. The gap widens with pool size because the alternatives all require a forward pass per row.
- Features are computed once and reused across every budget you sweep; only the optimisation is repeated.
- The similarity matrix is the memory bottleneck, not the parameters; batch over pool features and keep the parameter block resident.
- Reference implementation: https://github.com/Kyle-Lyu/efficode-finetune

## Evidence from the paper
- Training on 10K selected rows beat training on the full 92K pool by 2.4 points on HumanEval and 2.3 points on MBPP with the same 6.7B base model, which is the paper's central claim: the pool contains rows that actively hurt.
- Against six selection baselines at a fixed 10K budget, the method was ahead on all four benchmarks reported, and it was also the cheapest to run.
- Difficulty-first selection failed on this pool. Perplexity and IFD both fell below random on several benchmarks, with IFD losing heavily on MBPP; the authors attribute this to complexity-seeking selection drifting away from the pool's distribution.
- Diversity-first selection was merely adequate. K-Center and DQ both matched random on HumanEval, which the authors read as evidence that dispersion without distribution matching leaves the pool's structure unused.
- The improvement from complexity-based methods as the budget grew from 5K to 20K is offered as direct evidence that easy-but-necessary rows carry real signal and are what difficulty ranking throws away.
- The paper explicitly does not verify functional correctness of the selected code, and lists sandboxed execution, other languages, and larger models as future work.

## Source paper
- **Title**: Efficient Code LLM Training via Distribution-Consistent and Diversity-Aware Data Selection
- **Year**: 2025
- **Venue**: arXiv preprint
- **Paper ID**: arxiv-2507.02378
- **URL**: https://arxiv.org/abs/2507.02378
- **arXiv ID**: 2507.02378v1
