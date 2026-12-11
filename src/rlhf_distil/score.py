"""CLI: score 'prompt' 'response' -> scalar reward from the trained reward model."""

from __future__ import annotations

import argparse
import os

from .common import join_text, pick_device


def format_prompt(prompt: str) -> str:
    """Wrap plain text in the hh-rlhf dialogue format unless already formatted."""
    if "Human:" in prompt:
        return prompt
    return f"\n\nHuman: {prompt.strip()}\n\nAssistant:"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompt")
    ap.add_argument("response")
    ap.add_argument("--model", default=os.environ.get("RM_PATH", "outputs/reward_model"))
    args = ap.parse_args()

    from .reward_model import load_reward_model, score_texts

    device = pick_device()
    model, tok = load_reward_model(args.model, device)
    text = join_text(format_prompt(args.prompt), args.response)
    print(f"{score_texts(model, tok, [text], device).item():.4f}")


if __name__ == "__main__":
    main()
