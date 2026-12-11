"""Minimal PPO (Proximal Policy Optimization) in plain PyTorch for distilgpt2.

TRL 1.20 no longer ships PPOTrainer, so this is a small self-contained implementation:
rollout -> reward model score at the final token + per-token KL penalty -> GAE advantages
-> clipped PPO policy loss + value loss.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from .common import join_text, load_pairs, peak_rss_mb, pick_device
from .policy_eval import (
    POLICY_BASE,
    decode_responses,
    evaluate_policy,
    generate,
    load_policy_tokenizer,
    position_ids,
    token_logprobs,
)
from .reward_model import load_reward_model, score_texts


class ValueHead(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.linear = nn.Linear(hidden, 1)

    def forward(self, h):
        return self.linear(h).squeeze(-1)


def policy_and_values(model, vhead, p_ids, p_attn, resp, mask):
    """Return (logprobs [B,T], values [B,T]) for response tokens."""
    ids = torch.cat([p_ids, resp], dim=1)
    attn = torch.cat([p_attn, mask], dim=1)
    out = model(
        input_ids=ids,
        attention_mask=attn,
        position_ids=position_ids(attn),
        output_hidden_states=True,
    )
    s = p_ids.shape[1] - 1
    logits = out.logits[:, s:-1].float()
    lp = torch.log_softmax(logits, -1).gather(-1, resp.unsqueeze(-1)).squeeze(-1)
    values = vhead(out.hidden_states[-1][:, s:-1].float())
    return lp, values


def gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
):
    """Generalised Advantage Estimation over response tokens. Returns (advantages, returns)."""
    T = rewards.shape[1]
    adv = torch.zeros_like(rewards)
    last = torch.zeros(rewards.shape[0], device=rewards.device)
    for t in reversed(range(T)):
        nxt = values[:, t + 1] * mask[:, t + 1] if t + 1 < T else torch.zeros_like(last)
        delta = rewards[:, t] + gamma * nxt - values[:, t]
        last = (delta + gamma * lam * last) * mask[:, t]
        adv[:, t] = last
    return adv, adv + values


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kl-coef", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--train-n", type=int, default=2000)
    ap.add_argument("--eval-prompts", type=int, default=100)
    ap.add_argument("--rm", default="outputs/reward_model")
    ap.add_argument("--out", default="outputs/ppo")
    ap.add_argument(
        "--min-new-tokens",
        type=int,
        default=0,
        help="forbid EOS for the first N response tokens (rollouts and eval)",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = pick_device()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = load_policy_tokenizer()
    prompts = [p["prompt"] for p in load_pairs("train", args.train_n)]
    eval_prompts = [p["prompt"] for p in load_pairs("test", args.eval_prompts, offset=500)]
    rm, rm_tok = load_reward_model(args.rm, device)

    policy = AutoModelForCausalLM.from_pretrained(POLICY_BASE).to(device).eval()
    ref = AutoModelForCausalLM.from_pretrained(POLICY_BASE).to(device).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    vhead = ValueHead(policy.config.n_embd).to(device)
    opt = torch.optim.AdamW(
        [{"params": policy.parameters(), "lr": args.lr}, {"params": vhead.parameters(), "lr": 1e-4}]
    )

    t0 = time.time()
    for step in range(args.steps):
        batch = random.sample(prompts, args.batch_size)
        p_ids, p_attn, resp, mask = generate(
            policy, tok, batch, device, min_new_tokens=args.min_new_tokens
        )
        texts = decode_responses(tok, resp, mask)
        score = score_texts(
            rm, rm_tok, [join_text(p, t) for p, t in zip(batch, texts, strict=False)], device
        ).to(device)
        with torch.no_grad():
            old_lp, values = policy_and_values(policy, vhead, p_ids, p_attn, resp, mask)
            ref_lp = token_logprobs(ref, p_ids, p_attn, resp, mask)
            maskf = mask.float()
            rewards = -args.kl_coef * (old_lp - ref_lp) * maskf
            last_idx = mask.sum(-1) - 1
            rewards[torch.arange(len(batch)), last_idx] += score
            adv, ret = gae(rewards, values * maskf, maskf)
            mean = masked_mean(adv, maskf)
            var = (masked_mean(adv**2, maskf) - mean**2).clamp(min=1e-8)
            adv = (adv - mean) / var.sqrt()

        for _ in range(args.ppo_epochs):
            lp, v = policy_and_values(policy, vhead, p_ids, p_attn, resp, mask)
            ratio = torch.exp(lp - old_lp)
            pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - args.clip, 1 + args.clip))
            loss = masked_mean(pg, maskf) + 0.1 * masked_mean((v - ret) ** 2, maskf)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        if step % 5 == 0 or step == args.steps - 1:
            kl = (((old_lp - ref_lp) * maskf).sum(-1)).mean().item()
            print(
                f"step {step} mean_rm_score {score.mean().item():.3f} seq_kl {kl:.3f} "
                f"loss {loss.item():.4f}",
                flush=True,
            )
    train_s = time.time() - t0

    Path(args.out).mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(args.out)
    res = evaluate_policy(
        policy, ref, tok, rm, rm_tok, eval_prompts, device, min_new_tokens=args.min_new_tokens
    )
    method = "ppo" if args.min_new_tokens == 0 else f"ppo-min{args.min_new_tokens}"
    res.update(
        {
            "method": method,
            "train_seconds": train_s,
            "peak_rss_mb": peak_rss_mb(),
            "device": device,
            "steps": args.steps,
            "batch_size": args.batch_size,
        }
    )
    Path(args.out, "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
