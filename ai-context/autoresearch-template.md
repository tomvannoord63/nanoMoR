# Autonomous Research Loop — Setup Template

*Distilled from the UseLeSs hierarchical RL project (17+ experiments, 6 sessions).*

This document describes how to set up an autonomous research loop where a coding agent
(Claude Code or similar) runs hypothesis-driven experiments, logs findings, and iterates
without constant human supervision.

---

## 1. Repository Structure

```
your-project/
├── CLAUDE.md              # Agent instructions (checked in)
├── hypothesis_log.md      # Persistent experiment log (gitignored!)
├── ai-context/            # Background docs the agent reads for context
│   └── research-plan.md   # Goals, prior art, open questions
├── train.py               # Training pipeline
├── evaluate.py            # Evaluation pipeline
├── models.py              # Model definitions
├── configs/               # Experiment configs (optional)
├── pyproject.toml         # Dependencies
└── Makefile               # Convenience targets for running experiments
```

### Key principle: separate what changes from what persists

| File | Git tracked? | Purpose |
|------|-------------|---------|
| Code, configs | Yes | Reproducible experiments |
| `hypothesis_log.md` | **No** | Survives `git reset`, accumulates across all experiments |
| `CLAUDE.md` | Yes | Agent instructions, updated as project evolves |
| `/tmp/` logs | No | Ephemeral experiment output |

---

## 2. CLAUDE.md — The Agent's Instruction Manual

This is the most important file. It tells the agent how to operate in your repo. Key sections:

### 2.1 Project Overview
- What is the project? (1-2 paragraphs)
- What is the core research question?
- What has been established so far?

### 2.2 Commands
```markdown
### Training
\`\`\`bash
python train.py --model <name> --config <path> --seed 42
\`\`\`

### Evaluation
\`\`\`bash
python evaluate.py --checkpoint <path> --n-samples 100
\`\`\`

### Quick test (verify nothing is broken)
\`\`\`bash
python train.py --model <name> --max-steps 100 --seed 42
\`\`\`
```

### 2.3 Architecture Overview
Describe each component, link to specific file:line locations. The agent reads code but
benefits enormously from knowing *why* things are structured the way they are.

### 2.4 Key Hyperparameters
List what each one does, what the default is, and what range is reasonable.

### 2.5 Expected Performance
Document known baselines so the agent can tell if an experiment worked:
```markdown
| Model | Metric | Expected | Notes |
|-------|--------|----------|-------|
| Baseline | FID | ~25 | 50k training steps |
| Current best | FID | ~18 | After Exp 4 |
```

### 2.6 Running Experiments (Agent Best Practice)
```markdown
When running experiments from within a Claude Code session, always use
`run_in_background: true` on the Bash tool call. This lets the process run
without blocking the context window and notifies you automatically when it
completes.

For multi-seed runs, use a shell script that runs seeds sequentially within
each chain, then launch chains in parallel:

\`\`\`bash
bash /tmp/run_chain.sh 42 &
bash /tmp/run_chain.sh 1  &
bash /tmp/run_chain.sh 7  &
wait
echo "ALL_DONE"
\`\`\`
```

### 2.7 Autonomous Research Loop
```markdown
See hypothesis_log.md for accumulated findings (gitignored).

**Before every experiment**: read hypothesis_log.md
**After every experiment**: update hypothesis_log.md with results

Experiment format:
  1. State hypothesis clearly
  2. Make minimal code change
  3. Run experiment
  4. Record result with KEEP/DISCARD verdict
  5. Interpret — why did it work or fail?
  6. Propose next experiment
```

---

## 3. hypothesis_log.md — The Persistent Memory

This file is the agent's long-term memory across sessions. **It must be gitignored** so
it survives `git reset` operations when the agent reverts failed experiments.

### Template

```markdown
# Hypothesis Log — [Project Name]

This file is NOT tracked by git. It accumulates across all experiments and git resets.
Read this before every experiment. Update it after every experiment.

---

## Current Best

> **Not yet established.** Run a control experiment first.

\`\`\`
Control baseline: [metric] = [value]
Current best: [metric] = [value] (Exp N)
\`\`\`

---

## Session N — [Theme] (YYYY-MM-DD)

### Experiment N — YYYY-MM-DD
**Hypothesis**: [What you expect and why]
**Change**: [Specific code/config change]
**Result**: [Metric value(s)]
**Verdict**: KEEP / DISCARD
**Interpretation**: [Why did this happen? What does it mean?]
**Next**: [What to try based on this result]

---

## Ruled Out

[Ideas that were tested and conclusively don't work, with reasons]

---

## Open Questions

[Things worth investigating but not yet tested]
```

### What makes a good hypothesis log entry

- **Be specific**: "Increased hidden_dim from 128 to 256" not "made model bigger"
- **Record failures**: A failed experiment is as valuable as a success — it narrows the search
- **Explain the WHY**: The interpretation is more valuable than the number
- **Link to context**: Reference prior experiments ("Exp 3 showed X, so we try Y")
- **Track surprises**: Unexpected results are the most informative

---

## 4. Makefile Targets

```makefile
# Convenience targets for the research loop

.PHONY: experiment result status

# Default experiment configuration
MODEL ?= baseline
SEED ?= 42
STEPS ?= 50000
ACCEL ?= --mps

experiment:
	python -u train.py \
		--model $(MODEL) --seed $(SEED) --max-steps $(STEPS) $(ACCEL) \
		2>&1 | tee /tmp/experiment.log

result:
	@grep "FINAL_RESULT:" /tmp/experiment.log | tail -1

status:
	@tail -20 /tmp/experiment.log
```

The `FINAL_RESULT:` convention lets the agent extract metrics programmatically:
```python
# At the end of train.py
print(f"FINAL_RESULT: {best_metric:.4f}")
```

---

## 5. Experiment Execution Pattern

The agent follows this loop:

```
1. Read hypothesis_log.md
2. Formulate hypothesis based on prior results
3. Implement minimal change (edit 1-2 files)
4. Smoke test (5-10 iterations, verify no crash)
5. Run full experiment (background process)
6. While waiting: plan next experiment or analyze prior results
7. Collect results when notified
8. Update hypothesis_log.md
9. KEEP (commit) or DISCARD (git restore) the change
10. Repeat
```

### Multi-seed protocol

Single-seed results are noisy. For any experiment that looks promising:
```bash
# Run 3 seeds, collect best and mean
for SEED in 42 1 7; do
  python -u train.py --model X --seed $SEED 2>&1 | tee /tmp/exp-seed${SEED}.log
done
```

Report: `mean ± std` across seeds. A result is only "real" if it holds across seeds.

---

## 6. Initial Questions for the Coding Agent

When starting a new generative AI research project, have the agent answer these questions
before writing any code. This builds the shared understanding needed for productive research.

### Project Foundations

1. **What is the generative task?** (image generation, text generation, audio synthesis, etc.)
2. **What is the input → output mapping?** (noise → image, text → text, conditioning → output)
3. **What is the core architecture?** (diffusion model, transformer, VAE, GAN, flow-based, hybrid)
4. **What existing codebase are we building on?** (from scratch, fork of X, using library Y)

### Evaluation & Baselines

5. **What metrics define success?** (FID, CLIP score, perplexity, human eval, task-specific)
6. **What is the current baseline performance?** (published numbers, our own measurements)
7. **What is the target performance?** (state-of-art, "good enough for application X", etc.)
8. **How long does one evaluation take?** (seconds, minutes, hours — determines iteration speed)
9. **How long does one training run take?** (determines experiment budget)

### Research Questions

10. **What is the primary hypothesis?** (the one thing we're trying to prove/disprove)
11. **What are the ablation axes?** (what knobs can we turn to test the hypothesis?)
12. **What are the known failure modes?** (mode collapse, training instability, overfitting, etc.)
13. **What prior work is most relevant?** (papers, repos, blog posts — helps avoid reinventing)

### Infrastructure

14. **What hardware is available?** (GPU type/count, memory, training budget)
15. **What is the data pipeline?** (dataset, preprocessing, loading, augmentation)
16. **What logging/tracking is set up?** (WandB, TensorBoard, CSV, none)
17. **What is the checkpoint strategy?** (save frequency, best-model tracking, storage constraints)

### Agent-Specific

18. **What is the "quick test" command?** (verify code works in <60 seconds)
19. **What is the "agent-mode" budget?** (short run for hypothesis testing — minutes, not hours)
20. **What files should the agent NOT modify?** (data loading, eval scripts, established baselines)
21. **What is the git workflow?** (branch per experiment? commit on KEEP, restore on DISCARD?)

---

## 7. Lessons Learned (from UseLeSs project)

### What worked well

- **Background processes**: Running experiments with `run_in_background: true` and getting
  notified on completion. Never block the context window with long-running processes.

- **Machine-parseable output**: `AGENT_RESULT: 123.45` at the end of every run. The agent
  can grep for this without parsing logs.

- **Structured hypothesis log**: The KEEP/DISCARD/interpretation format forces rigorous
  thinking. Without it, experiments blur together.

- **Control experiments first**: Always establish the baseline before testing changes.
  We wasted time on MiniGrid Memory because we didn't calibrate the MLP baseline first.

- **Multi-seed validation**: Single-seed results were misleading multiple times (20-episode
  evals reversed ordering when expanded to 100 episodes).

- **Minimal changes**: One variable per experiment. When we tested curvature regularization
  AND history_len changes simultaneously, we couldn't attribute the result.

### What didn't work

- **Blocking sleep commands**: `sleep 600 && check results` wastes the agent's context
  window. Always use background processes.

- **Wrong environment selection**: Spent 4 sessions on environments that didn't actually
  require the capability we were testing. Calibrate environments *before* running experiments.

- **Over-tuning hyperparameters**: Changing lr, batch size, etc. when the real problem was
  architectural (history_len too short, missing observation wrapper).

- **Skipping smoke tests**: Running 500-iteration experiments that crash at iteration 200
  due to a trivial bug. Always run 5-10 iterations first.

### Patterns for generative AI specifically

- **FID/metrics are expensive**: Don't compute FID every iteration. Use a proxy metric
  (training loss, LPIPS on a fixed batch) for quick experiments, full FID for validation.

- **Visual inspection matters**: Save sample grids periodically. Sometimes metrics improve
  but outputs look wrong (mode collapse with low FID).

- **Checkpoint everything**: Generative models are expensive to train. Save frequently and
  never delete checkpoints until you're sure the experiment is DISCARD.

- **Seed sensitivity**: Generative models can be very seed-sensitive early in training.
  Don't read too much into differences before 10k+ steps.
