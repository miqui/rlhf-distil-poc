"""Align distilgpt2 with DPO (Direct Preference Optimization) via HF TRL. No reward model."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM
from trl import DPOConfig, DPOTrainer

from .common import load_pairs, peak_rss_mb, pick_device
from .policy_eval import POLICY_BASE, evaluate_policy, load_policy_tokenizer
from .reward_model import load_reward_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-n", type=int, default=2000)
    ap.add_argument("--eval-prompts", type=int, default=100)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--rm", default="outputs/reward_model")
    ap.add_argument("--out", default="outputs/dpo")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = pick_device()
    torch.manual_seed(args.seed)
    tok = load_policy_tokenizer()
    pairs = load_pairs("train", args.train_n)
    # Held-out prompts come from the test split (never used for training).
    eval_prompts = [p["prompt"] for p in load_pairs("test", args.eval_prompts, offset=500)]
    ds = Dataset.from_list(
        [
            {"prompt": p["prompt"], "chosen": " " + p["chosen"], "rejected": " " + p["rejected"]}
            for p in pairs
        ]
    )

    policy = AutoModelForCausalLM.from_pretrained(POLICY_BASE)
    cfg = DPOConfig(
        output_dir=str(Path(args.out) / "trainer"),
        beta=args.beta,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=2,
        num_train_epochs=1,
        max_length=192,
        report_to="none",
        save_strategy="no",
        use_cpu=(device == "cpu"),
        seed=args.seed,
        logging_steps=20,
        dataset_num_proc=None,
    )
    trainer = DPOTrainer(model=policy, args=cfg, train_dataset=ds, processing_class=tok)
    t0 = time.time()
    trainer.train()
    train_s = time.time() - t0
    trained = trainer.model.eval()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    trained.save_pretrained(args.out)

    ref = AutoModelForCausalLM.from_pretrained(POLICY_BASE).to(device).eval()
    rm, rm_tok = load_reward_model(args.rm, device)
    res = evaluate_policy(trained.to(device), ref, tok, rm, rm_tok, eval_prompts, device)
    res.update(
        {
            "method": "dpo",
            "train_seconds": train_s,
            "peak_rss_mb": peak_rss_mb(),
            "device": device,
            "train_pairs": len(pairs),
        }
    )
    Path(args.out, "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
