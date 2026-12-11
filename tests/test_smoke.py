"""Smoke tests: stdlib unittest only, tiny tensors, no model downloads, no training."""

import unittest

import torch

from rlhf_distil.common import join_text, split_prompt_response
from rlhf_distil.compare import format_comparison
from rlhf_distil.policy_eval import position_ids, response_mask
from rlhf_distil.ppo import gae, masked_mean
from rlhf_distil.reward_model import bradley_terry_loss
from rlhf_distil.score import format_prompt


class CommonTests(unittest.TestCase):
    def test_split_uses_last_assistant_turn(self):
        t = "\n\nHuman: hi\n\nAssistant: hello\n\nHuman: bye\n\nAssistant: see you"
        prompt, resp = split_prompt_response(t)
        self.assertTrue(prompt.endswith("Assistant:"))
        self.assertIn("bye", prompt)
        self.assertEqual(resp, "see you")

    def test_join_text(self):
        self.assertEqual(join_text("A:", " b "), "A: b")

    def test_format_prompt(self):
        self.assertIn("Human: hello", format_prompt("hello"))
        raw = "\n\nHuman: x\n\nAssistant:"
        self.assertEqual(format_prompt(raw), raw)


class LossTests(unittest.TestCase):
    def test_bradley_terry_zero_margin_is_log2(self):
        z = torch.zeros(4)
        self.assertAlmostEqual(bradley_terry_loss(z, z).item(), 0.6931, places=3)

    def test_bradley_terry_prefers_correct_order(self):
        good = bradley_terry_loss(torch.tensor([3.0]), torch.tensor([-3.0]))
        bad = bradley_terry_loss(torch.tensor([-3.0]), torch.tensor([3.0]))
        self.assertLess(good.item(), bad.item())


class PolicyHelperTests(unittest.TestCase):
    def test_response_mask_includes_first_eos_only(self):
        resp = torch.tensor([[5, 6, 9, 9, 9], [1, 2, 3, 4, 5]])
        m = response_mask(resp, eos_id=9)
        self.assertEqual(m[0].tolist(), [1, 1, 1, 0, 0])
        self.assertEqual(m[1].tolist(), [1, 1, 1, 1, 1])

    def test_position_ids_skip_left_padding(self):
        attn = torch.tensor([[0, 0, 1, 1, 1]])
        self.assertEqual(position_ids(attn).tolist(), [[0, 0, 0, 1, 2]])

    def test_gae_single_step_terminal_reward(self):
        rewards = torch.tensor([[0.0, 1.0]])
        values = torch.zeros(1, 2)
        mask = torch.ones(1, 2)
        adv, ret = gae(rewards, values, mask, gamma=1.0, lam=1.0)
        self.assertEqual(adv.tolist(), [[1.0, 1.0]])
        self.assertEqual(ret.tolist(), [[1.0, 1.0]])

    def test_masked_mean(self):
        x = torch.tensor([[1.0, 100.0]])
        self.assertEqual(masked_mean(x, torch.tensor([[1.0, 0.0]])).item(), 1.0)


class CompareTests(unittest.TestCase):
    def test_format_comparison(self):
        def row(name):
            return {
                "method": name,
                "mean_reward": 0.5,
                "mean_kl": 1.0,
                "train_seconds": 2.0,
                "peak_rss_mb": 300.0,
                "samples": [{"prompt": "p", "response": "r"}],
            }

        out = format_comparison([row("dpo"), row("ppo")])
        self.assertIn("dpo", out)
        self.assertIn("ppo", out)


if __name__ == "__main__":
    unittest.main()
