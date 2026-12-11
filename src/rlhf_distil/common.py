"""Shared helpers: device choice, hh-rlhf parsing, pair splitting, memory."""

from __future__ import annotations

import os
import resource
import sys

SPLIT_MARKER = "\n\nAssistant:"


def pick_device() -> str:
    """Return 'mps' if available, else 'cpu'. Override with RLHF_DEVICE=cpu."""
    import torch

    forced = os.environ.get("RLHF_DEVICE")
    if forced:
        return forced
    return "mps" if torch.backends.mps.is_available() else "cpu"


def split_prompt_response(transcript: str) -> tuple[str, str]:
    """Split an hh-rlhf transcript at the LAST assistant turn.

    Returns (prompt, response). The prompt keeps the trailing 'Assistant:' marker so the
    policy continues the dialogue; the response is stripped.
    """
    idx = transcript.rfind(SPLIT_MARKER)
    if idx < 0:
        return transcript, ""
    cut = idx + len(SPLIT_MARKER)
    return transcript[:cut], transcript[cut:].strip()


def join_text(prompt: str, response: str) -> str:
    """Canonical text fed to the reward model: prompt followed by a response."""
    return f"{prompt} {response.strip()}"


def load_pairs(split: str, n: int, offset: int = 0, max_chars: int = 600) -> list[dict]:
    """Load n (prompt, chosen, rejected) records from Anthropic/hh-rlhf.

    Keeps only pairs sharing the same prompt, with a non-empty final response on both sides
    and a short prompt (<= max_chars) so training stays small.
    """
    from datasets import load_dataset

    ds = load_dataset("Anthropic/hh-rlhf", split=split)
    out: list[dict] = []
    for row in ds:
        p_c, r_c = split_prompt_response(row["chosen"])
        p_r, r_r = split_prompt_response(row["rejected"])
        if p_c != p_r or not r_c or not r_r or len(p_c) > max_chars:
            continue
        out.append({"prompt": p_c, "chosen": r_c, "rejected": r_r})
        if len(out) >= offset + n:
            break
    return out[offset : offset + n]


def peak_rss_mb() -> float:
    """Peak resident set size of this process in MB (ru_maxrss is bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
