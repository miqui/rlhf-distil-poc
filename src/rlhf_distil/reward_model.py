"""Train a DistilBERT reward model with the pairwise Bradley-Terry loss.

Loss: -log sigmoid(r(prompt, chosen) - r(prompt, rejected)).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .common import join_text, load_pairs, peak_rss_mb, pick_device

BASE = "distilbert-base-uncased"
MAX_LEN = 256


def bradley_terry_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    """Pairwise Bradley-Terry loss averaged over the batch."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def load_reward_model(path: str, device: str):
    tok = AutoTokenizer.from_pretrained(path)
    tok.truncation_side = "left"  # keep the response end if too long
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1)
    return model.to(device).eval(), tok


@torch.no_grad()
def score_texts(model, tok, texts: list[str], device: str, batch_size: int = 32) -> torch.Tensor:
    """Scalar reward for each text."""
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(
            texts[i : i + batch_size],
            truncation=True,
            max_length=MAX_LEN,
            padding=True,
            return_tensors="pt",
        ).to(device)
        outs.append(model(**enc).logits.squeeze(-1).float().cpu())
    return torch.cat(outs)


def pairwise_accuracy(model, tok, pairs: list[dict], device: str) -> float:
    rc = score_texts(model, tok, [join_text(p["prompt"], p["chosen"]) for p in pairs], device)
    rr = score_texts(model, tok, [join_text(p["prompt"], p["rejected"]) for p in pairs], device)
    return (rc > rr).float().mean().item()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-n", type=int, default=2000)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default="outputs/reward_model")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"device={device}")
    train = load_pairs("train", args.train_n)
    evals = load_pairs("test", args.eval_n)
    print(f"train pairs={len(train)} eval pairs={len(evals)}")

    tok = AutoTokenizer.from_pretrained(BASE)
    tok.truncation_side = "left"
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).to(device)

    acc0 = pairwise_accuracy(model.eval(), tok, evals, device)
    print(f"eval pairwise accuracy before training: {acc0:.3f}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(train)
        for step, i in enumerate(range(0, len(train), args.batch_size)):
            b = train[i : i + args.batch_size]
            enc_c = tok(
                [join_text(p["prompt"], p["chosen"]) for p in b],
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            ).to(device)
            enc_r = tok(
                [join_text(p["prompt"], p["rejected"]) for p in b],
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            ).to(device)
            loss = bradley_terry_loss(
                model(**enc_c).logits.squeeze(-1), model(**enc_r).logits.squeeze(-1)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            if step % 20 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f}")
    train_s = time.time() - t0

    acc = pairwise_accuracy(model.eval(), tok, evals, device)
    print(f"eval pairwise accuracy after training: {acc:.3f}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    metrics = {
        "train_pairs": len(train),
        "eval_pairs": len(evals),
        "epochs": args.epochs,
        "acc_before": acc0,
        "acc_after": acc,
        "train_seconds": train_s,
        "peak_rss_mb": peak_rss_mb(),
        "device": device,
    }
    Path(args.out, "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
