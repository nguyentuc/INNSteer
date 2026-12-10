"""CPU checks for supervised INNSteer with a tiny random Llama (no download)."""
import os
import sys

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from innsteer import innsteer_hooks, train_supervised_innsteer  # noqa: E402

YES, NO, PAD = 1, 2, 0


class TinyLM:
    """Stands in for SteerableLM: a 2-layer random Llama and a one-token-per-character prompt."""

    def __init__(self):
        torch.manual_seed(0)
        cfg = LlamaConfig(vocab_size=40, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
        self.model = LlamaForCausalLM(cfg).eval()
        self.device, self.yes_id, self.no_id = "cpu", YES, NO

    @property
    def layers(self):
        return self.model.model.layers

    def prompt(self, question):
        return question

    def encode(self, texts):
        n = max(len(t) for t in texts)
        ids = [[PAD] * (n - len(t)) + [3 + ord(c) % 30 for c in t] for t in texts]
        mask = [[0] * (n - len(t)) + [1] * len(t) for t in texts]
        return {
            "input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}


def rows(n, seed, matching=" Yes"):
    g = torch.Generator().manual_seed(seed)
    return [{"question": "".join(chr(97 + int(i)) for i in torch.randint(0, 26, (6,), generator=g)),
             "matching": matching} for _ in range(n)]


def test_supervised_training_improves_and_hooks_match():
    lm = TinyLM()
    train, val = rows(64, 0), rows(32, 1)
    mu, sigma = torch.zeros(32), torch.ones(32)
    steer = train_supervised_innsteer(
        lm, 1, train, val, mu, sigma, cfg=dict(num_layers=2, hidden_dim=16, epochs=4, lr=1e-2,
                                               lr_shift=5e-2, batch_size=16, v_init="zero"),
        seed=0, verbose=False)
    h = steer["history"]
    assert h[0]["epoch"] == 0 and len(h) == 5
    assert steer["best_val_prob"] > h[0]["val_prob"] + 0.1  # the answer loss is learned

    # The trained steerer runs through the standard inference hook and gives the same answers.
    enc = lm.encode([r["question"] for r in val])
    with torch.no_grad(), innsteer_hooks(lm, {1: steer}):
        logits = lm.model(**enc).logits[:, -1, [YES, NO]]
    probs = torch.softmax(logits, -1)
    target = torch.tensor([0 if r["matching"] == " Yes" else 1 for r in val])
    prob = probs.gather(1, target.unsqueeze(1)).mean().item()
    assert abs(prob - steer["best_val_prob"]) < 1e-4


def test_supervised_alpha_zero_is_identity():
    lm = TinyLM()
    mu, sigma = torch.zeros(32), torch.ones(32)
    steer = train_supervised_innsteer(lm, 0, rows(16, 0), rows(8, 1), mu, sigma,
                                      cfg=dict(num_layers=2, hidden_dim=16, epochs=1, batch_size=8,
                                               v_init="zero"), seed=0, verbose=False)
    enc = lm.encode([r["question"] for r in rows(8, 2)])
    with torch.no_grad():
        base = lm.model(**enc).logits
        with innsteer_hooks(lm, {0: dict(steer, alpha=0.0)}):
            steered = lm.model(**enc).logits
    assert torch.allclose(base, steered, atol=1e-4)
