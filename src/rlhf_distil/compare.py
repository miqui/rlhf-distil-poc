"""Evaluate the untouched reference policy (distilgpt2) and print a side-by-side comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoModelForCausalLM

from .common import load_pairs, peak_rss_mb, pick_device
from .policy_eval import POLICY_BASE, evaluate_policy, load_policy_tokenizer
from .reward_model import load_reward_model


def baseline(args) -> None:
    device = pick_device()
    tok = load_policy_tokenizer()
    eval_prompts = [p["prompt"] for p in load_pairs("test", args.eval_prompts, offset=500)]
    ref = AutoModelForCausalLM.from_pretrained(POLICY_BASE).to(device).eval()
    rm, rm_tok = load_reward_model(args.rm, device)
    res = evaluate_policy(
        ref, ref, tok, rm, rm_tok, eval_prompts, device, min_new_tokens=args.min_new_tokens
    )
    res.update(
        {
            "method": "reference" if args.min_new_tokens == 0 else f"ref-min{args.min_new_tokens}",
            "train_seconds": 0.0,
            "peak_rss_mb": peak_rss_mb(),
            "device": device,
        }
    )
    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path(args.out, "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=2))


def format_comparison(results: list[dict]) -> str:
    """Plain-text side-by-side report. Each dict needs method, mean_reward, mean_kl, ..."""
    lines = []
    for r in results:
        lines.append(
            f"{r['method']:<10} reward={r['mean_reward']:+.3f} kl={r['mean_kl']:.3f} "
            f"train_s={r['train_seconds']:.1f} peak_rss_mb={r['peak_rss_mb']:.0f}"
        )
    lines.append("")
    n = max(len(r["samples"]) for r in results)
    for i in range(min(n, 3)):
        lines.append(f"--- prompt {i}: {results[0]['samples'][i]['prompt'].strip()[-200:]!r}")
        for r in results:
            lines.append(f"  [{r['method']}] {r['samples'][i]['response']!r}")
    return "\n".join(lines)


def compare(args) -> None:
    results = [
        json.loads(Path(d, "metrics.json").read_text())
        for d in (
            "outputs/reference",
            "outputs/dpo",
            "outputs/ppo",
            "outputs/reference-min8",
            "outputs/ppo-min8",
        )
        if Path(d, "metrics.json").exists()
    ]
    print(format_comparison(results))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline")
    b.add_argument("--eval-prompts", type=int, default=100)
    b.add_argument("--rm", default="outputs/reward_model")
    b.add_argument("--out", default="outputs/reference")
    b.add_argument("--min-new-tokens", type=int, default=0)
    sub.add_parser("compare")
    args = ap.parse_args()
    baseline(args) if args.cmd == "baseline" else compare(args)


if __name__ == "__main__":
    main()
