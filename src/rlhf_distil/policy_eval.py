"""Shared policy evaluation: sample responses, score with the reward model, estimate KL.

KL estimate: for each sampled response, sum over generated tokens of
log pi(token) - log pi_ref(token); the mean over samples is a Monte Carlo estimate of
KL(pi || pi_ref) (Kullback-Leibler divergence) for sequences sampled from the policy.
"""

from __future__ import annotations

import torch

from .common import join_text
from .reward_model import score_texts

POLICY_BASE = "distilgpt2"
MAX_NEW_TOKENS = 32
MAX_PROMPT_TOKENS = 128


def load_policy_tokenizer(name: str = POLICY_BASE):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    tok.truncation_side = "left"
    return tok


def position_ids(attn: torch.Tensor) -> torch.Tensor:
    return (attn.cumsum(-1) - 1).clamp(min=0)


def response_mask(resp: torch.Tensor, eos_id: int) -> torch.Tensor:
    """1 for response tokens up to and including the first EOS, 0 afterwards."""
    is_eos = (resp == eos_id).long()
    before = is_eos.cumsum(-1) - is_eos  # number of EOS strictly before this position
    return (before == 0).long()


@torch.no_grad()
def generate(
    model, tok, prompts: list[str], device: str, do_sample: bool = True, min_new_tokens: int = 0
):
    """Returns (prompt_ids, prompt_attn, response_ids, response_mask)."""
    enc = tok(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_PROMPT_TOKENS
    ).to(device)
    out = model.generate(
        **enc,
        max_new_tokens=MAX_NEW_TOKENS,
        min_new_tokens=min_new_tokens,
        do_sample=do_sample,
        top_k=0,
        top_p=1.0,
        temperature=1.0,
        pad_token_id=tok.eos_token_id,
    )
    resp = out[:, enc["input_ids"].shape[1] :]
    return enc["input_ids"], enc["attention_mask"], resp, response_mask(resp, tok.eos_token_id)


def token_logprobs(model, prompt_ids, prompt_attn, resp, resp_mask) -> torch.Tensor:
    """Per-token log-probs of the response tokens under `model` (shape [B, T])."""
    ids = torch.cat([prompt_ids, resp], dim=1)
    attn = torch.cat([prompt_attn, resp_mask], dim=1)
    logits = model(input_ids=ids, attention_mask=attn, position_ids=position_ids(attn)).logits
    logits = logits[:, prompt_ids.shape[1] - 1 : -1].float()
    return torch.log_softmax(logits, -1).gather(-1, resp.unsqueeze(-1)).squeeze(-1)


def decode_responses(tok, resp, mask) -> list[str]:
    return [
        tok.decode(r[m.bool()], skip_special_tokens=True).strip()
        for r, m in zip(resp, mask, strict=False)
    ]


@torch.no_grad()
def evaluate_policy(
    policy,
    ref,
    tok,
    rm,
    rm_tok,
    prompts: list[str],
    device: str,
    batch_size: int = 16,
    seed: int = 123,
    min_new_tokens: int = 0,
) -> dict:
    """Mean RM reward and mean sequence KL vs reference over held-out prompts."""
    policy.eval()
    ref.eval()
    torch.manual_seed(seed)
    rewards, kls, samples = [], [], []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        p_ids, p_attn, resp, mask = generate(
            policy, tok, batch, device, min_new_tokens=min_new_tokens
        )
        texts = decode_responses(tok, resp, mask)
        r = score_texts(
            rm, rm_tok, [join_text(p, t) for p, t in zip(batch, texts, strict=False)], device
        )
        lp = token_logprobs(policy, p_ids, p_attn, resp, mask)
        lr = token_logprobs(ref, p_ids, p_attn, resp, mask)
        kls.extend(((lp - lr) * mask).sum(-1).cpu().tolist())
        rewards.extend(r.tolist())
        samples.extend({"prompt": p, "response": t} for p, t in zip(batch, texts, strict=False))
    n = len(rewards)
    return {
        "mean_reward": sum(rewards) / n,
        "mean_kl": sum(kls) / n,
        "n_prompts": n,
        "samples": samples[:5],
    }
