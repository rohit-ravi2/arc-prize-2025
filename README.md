# ARC Prize 2025

My entry for [ARC Prize 2025](https://arcprize.org/), built as a program-synthesis system for ARC-AGI: infer the
transformation behind a task from two or three input/output grid pairs, express it as a program in a small grid DSL,
and run that program on the test input. The repo holds eleven pipeline iterations written between October and
November 2025, from a 100-line enumerative prototype to hybrid solvers that combine symbolic rule induction, learned
program priors and search.

Status: work in progress.

## Competition standing

- **Final leaderboard rank and score:** not recorded in this repository or in my notes, so I am not stating one. The repo
  documents approaches, not an established benchmark result.
- **What worked:** a reusable backbone (D4 symmetry canonicalisation, a small grid DSL, exact-match ranking of candidate
  programs) that each of the eleven iterations improved one stage of.
- **What didn't:** tasks needing a new primitive or a composition of three or more primitives were outside the DSL and search
  depth, the symmetry detector was never wired cleanly into the proposer, and I never built a validation split that tracked
  the Kaggle leaderboard reliably.
- **Lesson:** without a validation split that tracks the leaderboard, iteration is guesswork.

## The problem

Each ARC task gives a handful of example grids (up to 30x30, ten colours) and asks for the output on a new input. The
rule is different for every task and the evaluation tasks are deliberately unlike the training ones, so a model
that only interpolates its training set does poorly. I treated it as a search problem: find the shortest program that
reproduces every training pair exactly, then trust it on the test grid.

## Architecture

Every iteration shares the same backbone, and each one changed one stage of it.

1. **Canonicalisation and symmetry inference.** Grids are normalised before anything else: the eight D4
   symmetries (rotations, flips, transposes) and colour permutations are applied and a canonical form is picked by a
   description-length proxy (`pipeline2.ipynb`, cell 1.2). Later versions build a shared palette across all pairs of a
   task so colour roles line up between examples, and detect reflection, tiling period and repetition factors directly
   (`arcpipeline11.ipynb`, phase 5).
2. **Perception.** Connected components per colour (4- and 8-connected) become object tokens with position, size,
   bounding box and colour features. Objects in the input are matched to objects in the output with a Hungarian
   assignment that allows for created and deleted objects (`pipeline2.ipynb`, section 3).
3. **Candidate generation.** Three proposers run side by side:
   - symbolic rule induction: per-pair atomic rules (translate, recolor, reflect, fill, crop, tile) and relational
     rules between matched objects, intersected across all training pairs so only rules that explain every example
     survive (`pipeline8.ipynb`, `arcpipelinev2.ipynb`, `arcpipeline11.ipynb`);
   - program search: enumerative and beam search over DSL programs up to depth 2 to 6, with a two-level beam (global
     ops, then object-local ops) in `pipeline2.ipynb`, and grammar-constrained Monte Carlo decoding in
     `pipeline4.ipynb` / `pipeline5.ipynb`;
   - learned priors: a GNN over the object graph that scores which ops are likely, a transformer program policy
     conditioned on a relational scene encoding, and a neural cellular automaton for local, iterative rewrites such
     as hole filling.
4. **Scoring and selection.** Every candidate is executed on all training inputs and ranked by exact match first, then
   IoU, colour-aware pixel accuracy and object similarity. A program is only accepted for a task if it is consistent
   across all of that task's training pairs (`pipeline5.ipynb`, cell 18).
5. **Self-improvement.** Programs that score well go into a replay buffer, and the policy is fine-tuned on its own best
   programs (self-imitation) under a curriculum with temperature scheduling and tiered replay.

## The iterations

| notebook | what changed |
| --- | --- |
| `pipeline.ipynb` | Prototype. Per-colour connected components, a tiny DSL (translate, recolor, reflect), executor with exact/IoU scoring, enumerative search to depth 2. |
| `pipeline2.ipynb` | First full hybrid: D4 + colour canonicalisation, object graph, Hungarian object matching, vectorised DSL executor, NCA, GNN op priors, a controller that proposes op sequences, two-level beam search, synthetic task generator and pretraining stages for each learned part. |
| `pipeline3.ipynb` | Grounded synthetic tasks with op arguments and selection masks, node-level GNN supervision, controller trained on ops plus arguments, self-imitation fine-tuning and best-of-K evaluation. |
| `pipeline4.ipynb` | Autoregressive transformer program policy with a relational scene encoder, grammar-constrained decoding and Monte Carlo search, self-imitation on ARC training tasks. |
| `pipeline5.ipynb` | Multi-step programs (`STEP_BREAK` tokens), task-consistent search, weighted and tiered replay, curriculum trainer. Then phases 7 to 15: curiosity-driven exploration with a mixed curiosity/IoU reward and a TD value head, meta-policy scheduling with surprise-weighted replay, episodic memory and skill consolidation, distillation of the policy into discrete rules, a rule-composition GNN, and a conditioned neural field that renders the output grid. |
| `pipeline6.ipynb` | Revised symbolic plus neural-field pipeline: unified loader, canonical symbolic policy, colour-aware IoU, a rule/task composer, symbolic beam search that fills the replay buffer with high-IoU programs, and a neural field conditioned on a learned rule bank. |
| `pipeline8.ipynb` | Back to deterministic induction: relational rules from object diffs, canonicalised and intersected across examples, shared palettes, episodic recall of rules from earlier tasks, and a full introspection trace. |
| `pipeline9.ipynb` | A 15-stage neuro-symbolic solver organised loosely after the visual pathway (canonicalisation, segmentation, rule induction, neural rule prior, guided enumeration, execution, multi-metric selection, residual correction gate, episodic memory, multi-example unifier). |
| `pipeline10.ipynb` | The pipeline9 solver consolidated into a single pass, plus the ARC-AGI 2025 loader, a batch runner with per-task CSV logs, and `submission.json` generation and validation. |
| `arcpipelinev2.ipynb` | Clean deterministic rule-program solver: AST-based DSL, atomic and conditional rules, task-type routing, composite rule inference and chaining, a persistent rule bank, and a regression suite that checks each component. |
| `arcpipeline11.ipynb` | Latest. Atomic, relational and conditional rule induction with two-step composition and ranking, step-by-step execution traces, robust loaders and submission writer, exact-match and pixel-accuracy evaluation. Part 2 adds object relation induction, a parametric relation solver with shape alignment, tile-period and repetition detection, and a meta-transformation classifier that routes each task to a specialised solver. |

`pipeline7` was an empty placeholder and is not included.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Put the competition data in `arc-prize-2025/` next to the notebooks (see Data). The notebooks read paths relative to
the repo root, e.g. `./arc-prize-2025/arc-agi_training_challenges.json`; `arcpipelinev2.ipynb` also accepts an
`ARC_DATA_DIR` environment variable. Run cells top to bottom. These are research notebooks, so later cells often
redefine or patch functions from earlier ones, and the last definition is the one in use.

The learned components (GNN priors, NCA, program policy, curiosity model, neural field) are trained inside the
notebooks on synthetic tasks generated in code, so no pretrained weights are needed. Checkpoints are written to
`checkpoints*/` and are not tracked. The deterministic solvers (`pipeline8`, `arcpipelinev2`, `arcpipeline11`) need
only NumPy and run on CPU.

`torch-geometric` is only imported by `pipeline2`, `pipeline3` and `pipeline6`.

## Data

Not included. Download the ARC Prize 2025 files from the
[Kaggle competition page](https://www.kaggle.com/competitions/arc-prize-2025/data) into `arc-prize-2025/`:

```
arc-prize-2025/
  arc-agi_training_challenges.json
  arc-agi_training_solutions.json
  arc-agi_evaluation_challenges.json
  arc-agi_evaluation_solutions.json
  arc-agi_test_challenges.json
  sample_submission.json
```

The public ARC-AGI-2 tasks are also on GitHub at [arcprize/ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2).

## Open problems

- Wiring the symmetry detector cleanly into the full candidate proposer.
- Tasks that need a new primitive, or a composition of three or more primitives, are outside what the DSL and
  search depth cover.
- I don't yet have a validation split built from the training tasks that tracks Kaggle leaderboard behaviour
  reliably.

## License

MIT for the code. The ARC-AGI data is distributed by the ARC Prize Foundation under its own terms.
