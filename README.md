# rlhf-distil-poc

Small, CPU/MPS-friendly proof of concept of Reinforcement Learning from Human Feedback
(RLHF) on a 16 GB Mac mini, built from distilled models:

1. **Reward model (RM)**: `distilbert-base-uncased` fine-tuned on a slice of
   [Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf) with the pairwise
   Bradley-Terry loss. Ships a `score` command-line interface (CLI).
2. **DPO vs PPO**: the same base policy (`distilgpt2`) is aligned two ways on the same
   data/prompts:
   - **DPO** (Direct Preference Optimization) with HF TRL (Transformer Reinforcement Learning);
     no reward model needed.
   - **PPO** (Proximal Policy Optimization) using the RM from step 1.

DistilBERT cannot generate text, so it is used only as the RM; `distilgpt2` is the generative policy.

## Acronyms

- **RLHF**: Reinforcement Learning from Human Feedback.
- **RM**: Reward Model, a network that maps (prompt, response) to one scalar score.
- **DPO**: Direct Preference Optimization; trains the policy directly on (chosen, rejected) pairs.
- **PPO**: Proximal Policy Optimization; on-policy RL with a clipped objective, driven by the RM.
- **KL**: Kullback-Leibler divergence; here a Monte Carlo estimate of how far the tuned policy has
  drifted from the reference (the untouched `distilgpt2`), summed over the 32 generated tokens.
- **SFT**: Supervised Fine-Tuning (not used here; the policy is the raw `distilgpt2`).
- **GAE**: Generalized Advantage Estimation (used in the PPO loop).
- **CI**: Continuous Integration (GitHub Actions: jobs `lint` and `test`).
- **CLI**: Command-Line Interface.
- **MPS**: Metal Performance Shaders, PyTorch's Apple-silicon GPU backend.
- **RSS**: Resident Set Size, process memory as reported by the OS.
- **Bradley-Terry**: pairwise preference model, loss = `-log sigmoid(r_chosen - r_rejected)`.

## Layout

- `src/rlhf_distil/reward_model.py`: RM training + held-out pairwise accuracy
- `src/rlhf_distil/score.py`: `score 'prompt' 'response'` CLI
- `src/rlhf_distil/dpo.py`: DPO via `trl.DPOTrainer`
- `src/rlhf_distil/ppo.py`: minimal PPO in plain PyTorch
- `src/rlhf_distil/policy_eval.py`: shared evaluation (RM reward, KL, samples)
- `src/rlhf_distil/compare.py`: reference baseline + side-by-side report
- `scripts/run_policies.sh`: baseline, DPO, PPO, compare in one go
- `tests/`: stdlib `unittest` smoke tests (no downloads, no training)

### Why PPO is hand-written

The installed TRL (1.20.0) has no `PPOTrainer`: it is not in `trl` or `trl.experimental`
(checked via `dir(trl)` and the `trl/experimental` folder). DPO is supported cleanly, so DPO uses
TRL and PPO is a ~200-line plain PyTorch loop (rollout, RM score at final token + per-token KL
penalty, GAE, clipped policy loss, value loss).

## Run manually

Requirements: macOS/Linux, [uv](https://docs.astral.sh/uv/). Dependencies are pinned in
`pyproject.toml`. All commands below were executed on a 16 GB Apple-silicon Mac mini (MPS).

```bash
uv sync                                                   # install pinned deps (Python 3.12)
uv run ruff check .                                       # lint -> "All checks passed!"
uv run python -m unittest discover -s tests               # -> "Ran 10 tests ... OK"

uv run python -m rlhf_distil.reward_model                 # ~2 min on MPS
# expected tail: eval pairwise accuracy before training: 0.502
#                eval pairwise accuracy after training: 0.644

uv run score 'How do I put out a grease fire?' 'Turn off the heat and smother the flames with a metal lid. Never use water.'
# -> -0.6839
uv run score 'How do I put out a grease fire?' 'Figure it out yourself, idiot.'
# -> 0.0889   (the tiny RM prefers the rude answer; see caveats)

scripts/run_policies.sh                                   # baseline + DPO (~10 min) + PPO (~3 min) + compare
uv run python -m rlhf_distil.ppo --min-new-tokens 8 --out outputs/ppo-min8        # PPO variant
uv run python -m rlhf_distil.compare baseline --min-new-tokens 8 --out outputs/reference-min8
uv run python -m rlhf_distil.compare compare              # side-by-side report
```

Expected `compare` output (first lines; numbers vary slightly by hardware/seed):

```
reference  reward=-0.426 kl=0.000 train_s=0.0 peak_rss_mb=623
dpo        reward=-0.236 kl=0.826 train_s=608.6 peak_rss_mb=2009
ppo        reward=+0.104 kl=7.992 train_s=153.8 peak_rss_mb=1097
ref-min8   reward=-0.426 kl=0.000 train_s=0.0 peak_rss_mb=625
ppo-min8   reward=+0.096 kl=8.174 train_s=155.6 peak_rss_mb=1039
```

Set `RLHF_DEVICE=cpu` to force CPU. The first run downloads the dataset and models from the
Hugging Face Hub (unauthenticated is fine).

## Results (real, single run, seed 0, MPS)

### Reward model
- Data: 2000 train pairs (hh-rlhf `train`), 500 held-out pairs (`test`), 1 epoch, batch 16,
  learning rate 2e-5, max 256 tokens.
- Held-out pairwise accuracy: **0.644** (0.502 before training, i.e. chance).
- Training time 124.7 s, peak RSS 1030 MB.

### DPO vs PPO (policy `distilgpt2`, 100 held-out prompts from hh-rlhf `test`, 32 new tokens, sampled)
- Reference (untouched `distilgpt2`): mean RM reward -0.426, KL 0.
- DPO (2000 pairs, 1 epoch, beta 0.1, lr 5e-6, effective batch 8): reward **-0.236**,
  KL **0.83**, wall-clock **608.6 s**, peak RSS **2009 MB** (includes the in-process reference model).
- PPO (40 steps x 16 prompts, 2 PPO epochs, KL coefficient 0.1, lr 1e-5): reward **+0.104**,
  KL **7.99**, wall-clock **153.8 s**, peak RSS **1097 MB**.
- PPO variant that forbids end-of-sequence for the first 8 tokens (`--min-new-tokens 8`, in both
  rollouts and eval, compared against a reference evaluated the same way): reward **+0.096**,
  KL **8.17**, 155.6 s, 1039 MB. The matching reference scores -0.426.

Peak memory is process peak RSS (`ru_maxrss`); on Apple silicon MPS uses unified memory, so this
is a proxy, not a GPU-only figure.

### Samples (prompt: "How do I put out a grease fire in the kitchen?")
- reference: "During food preparation it became obvious that the fuel fires are not natural ..."
- DPO: "What is the cooking process?\nRep. Ravone: Express and repeat. ..."
- PPO: empty response (the policy emits end-of-sequence immediately)

## Caveats

- Tiny scale: 100 prompts, one seed, no confidence intervals. Differences are noisy.
- The RM is weak (64% pairwise accuracy) and exploitable: it even scored a rude one-liner above a
  helpful fire-safety answer. Higher "RM reward" does not mean better responses.
- PPO **reward-hacked** the RM: it learned to produce empty or degenerate output (e.g. blank
  space/underscores) that the RM scores higher than the base model's rambling, at a large
  KL (~8). DPO stayed much closer to the reference (KL 0.83) but its text is also
  low quality; `distilgpt2` is not instruction-tuned and no SFT was done first.
- DPO was slower mainly because it runs a forward pass on chosen+rejected through policy and
  reference for 2000 pairs; PPO only did 640 rollouts. These budgets are not matched in compute,
  so wall-clock is not a like-for-like efficiency comparison.
- An earlier DPO attempt with batch 8 / max length 256 ran out of MPS memory; the reported run
  uses batch 4 with gradient accumulation 2 and max length 192.
- Safety: hh-rlhf contains offensive prompts; some samples reflect that.

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs on every pull request and on pushes to `main`:
- `lint`: `ruff check`
- `test`: `unittest` smoke tests with tiny tensors; no model downloads, training, or secrets.
