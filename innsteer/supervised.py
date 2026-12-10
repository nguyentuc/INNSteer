"""Supervised INNSteer: train phi and v_phi end to end through the frozen LLM.

The edit is the same as INNSteer's (innsteer/steering.py), at every position of layer l:

    h' = sigma * phi^-1( phi((h - mu) / sigma) + alpha * v_phi ) + mu

Here phi and v_phi are trained together, with the edit active inside a forward pass of the
frozen LLM, so that the model gives the behavior-matching answer:

    L = CE([logit(" Yes"), logit(" No")], matching answer)
        + lambda_logdet * (mean(log|det J|)^2 + Var(log|det J|))

For a yes/no question the CE term is -log of the alignment probability reported in the paper.
The log-det penalty is the stability term of INNSteer's objective, on the final-token
activations (prompts are left-padded, so the last position is the token after "My answer:"). The NLL and direction terms
are not used. v_phi starts at the latent mean difference (INNSteer's vector) and phi starts at
the identity. The checkpoint with the best validation alignment probability is kept.

This variant needs the matching answers and a backward pass through the LLM at every step, so
training is slower than the activation-only objective. It is not used for the paper's results.
The trained steerer uses the same inference hook: `innsteer_hooks(lm, {layer: steerer})`.
"""
import copy
import random
import time

import torch
import torch.nn.functional as F

from .inn import INN
from .steering import _replace_output, latent_steering_vector

DEFAULT_SUPERVISED_CFG = dict(
    num_layers=4,       # coupling layers
    hidden_dim=128,     # coupling MLP width
    epochs=15,
    lr=1e-4,            # INN weights
    lr_shift=1e-2,      # v_phi: Adam moves each element by about lr per step, so v_phi needs more
    weight_decay=1e-3,  # INN weights only
    lambda_logdet=1.0,
    batch_size=8,
    grad_clip=1.0,
    v_init="mean_diff",  # "mean_diff" (INNSteer's v_phi) or "zero"
)


class _TrainingEdit:
    """INNSteer edit with gradients, applied at every position.

    Keeps the log-dets of the last position, i.e. of the final-token activations that mu and
    sigma (and INNSteer's own log-det penalty) are computed on. Earlier positions, such as the
    first token, can lie far outside that distribution.
    """

    def __init__(self, inn, v_phi, mu, sigma, alpha=1.0):
        self.inn, self.v_phi, self.mu, self.sigma, self.alpha = inn, v_phi, mu, sigma, alpha
        self.log_det = None

    def __call__(self, h):
        shape, dtype = h.shape, h.dtype
        x = (h.reshape(-1, shape[-1]).float() - self.mu) / self.sigma
        z, log_det = self.inn(x)
        x = self.inn.phi_inv(z + self.alpha * self.v_phi.unsqueeze(0)) * self.sigma + self.mu
        self.log_det = log_det.reshape(shape[:-1])[..., -1] if len(shape) == 3 else log_det
        return x.reshape(shape).to(dtype)


def _answer_logits(lm, rows, layer, edit=None):
    """[logit(" Yes"), logit(" No")] at the token after "My answer:", shape (B, 2), float32."""
    enc = lm.encode([lm.prompt(r["question"]) for r in rows])
    handle = None
    if edit is not None:
        handle = lm.layers[layer].register_forward_hook(_replace_output(edit))
    try:
        hidden = lm.model.model(**enc)[0][:, -1, :]  # only the last position needs the LM head
        logits = lm.model.lm_head(hidden).float()
    finally:
        if handle is not None:
            handle.remove()
    return logits[:, [lm.yes_id, lm.no_id]]


def _targets(rows, device):
    return torch.tensor([0 if r["matching"] == " Yes" else 1 for r in rows], device=device)


@torch.no_grad()
def _validate(lm, rows, layer, edit, batch_size):
    """Mean alignment probability and CE on `rows` with the edit active."""
    edit.inn.eval()
    prob, ce = 0.0, 0.0
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        logp = F.log_softmax(_answer_logits(lm, batch, layer, edit), dim=-1)
        picked = logp.gather(1, _targets(batch, logp.device).unsqueeze(1)).squeeze(1)
        prob += picked.exp().sum().item()
        ce -= picked.sum().item()
    return prob / len(rows), ce / len(rows)


def train_supervised_innsteer(lm, layer, train_rows, val_rows, mu, sigma, acts_pos_n=None,
                              acts_neg_n=None, cfg=None, seed=2026, verbose=True):
    """Train phi and v_phi for one layer of `lm` (an innsteer.llm.SteerableLM).

    train_rows / val_rows: Persona rows (dicts with `question` and `matching`).
    mu, sigma: z-score statistics of the layer's training activations (as for INNSteer).
    acts_pos_n / acts_neg_n: z-scored contrastive training activations; needed when
        cfg["v_init"] == "mean_diff".
    Returns a dict for innsteer_hooks: inn, v_phi, mu, sigma, alpha=1.0, plus the
    validation history and the selected epoch (epoch 0 is the untrained start).
    """
    cfg = {**DEFAULT_SUPERVISED_CFG, **(cfg or {})}
    device = lm.device
    torch.manual_seed(seed + layer)
    rng = random.Random(seed)
    mu, sigma = mu.to(device).float(), sigma.to(device).float()

    for p in lm.model.parameters():
        p.requires_grad_(False)
    lm.model.eval()

    # dropout = 0: in training mode phi and phi^-1 would draw different dropout masks.
    inn = INN(dim=mu.shape[0], num_layers=cfg["num_layers"], hidden_dim=cfg["hidden_dim"],
              dropout=0.0).to(device)
    if cfg["v_init"] == "mean_diff":
        if acts_pos_n is None or acts_neg_n is None:
            raise ValueError('v_init="mean_diff" needs acts_pos_n and acts_neg_n')
        v0 = latent_steering_vector(inn, acts_pos_n, acts_neg_n, device)
    elif cfg["v_init"] == "zero":
        v0 = torch.zeros(mu.shape[0], device=device)
    else:
        raise ValueError(f"unknown v_init {cfg['v_init']!r}")
    v_phi = torch.nn.Parameter(v0.detach().clone().float())
    edit = _TrainingEdit(inn, v_phi, mu, sigma)

    opt = torch.optim.AdamW([
        {"params": inn.parameters(), "lr": cfg["lr"], "weight_decay": cfg["weight_decay"]},
        {"params": [v_phi], "lr": cfg["lr_shift"], "weight_decay": 0.0},
    ])
    params = list(inn.parameters()) + [v_phi]
    bs = cfg["batch_size"]
    history = []
    best = {"prob": -1.0, "ce": float("inf"), "epoch": -1, "state": None}

    def checkpoint(epoch, train_stats):
        prob, ce = _validate(lm, val_rows, layer, edit, bs)
        history.append({"epoch": epoch, **train_stats, "val_prob": prob, "val_ce": ce})
        if verbose:
            print(f"  [supervised epoch {epoch}] {train_stats} val prob={prob:.4f} val ce={ce:.4f}")
        if (prob, -ce) > (best["prob"], -best["ce"]):
            best.update(prob=prob, ce=ce, epoch=epoch,
                        state=(copy.deepcopy(inn.state_dict()), v_phi.detach().clone()))

    checkpoint(0, {})
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.time()
        inn.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        sums, n = {"ce": 0.0, "logdet": 0.0}, 0
        for i in range(0, len(order), bs):
            batch = [train_rows[j] for j in order[i:i + bs]]
            with torch.enable_grad():
                logits = _answer_logits(lm, batch, layer, edit)
                ce = F.cross_entropy(logits, _targets(batch, device))
                ld = edit.log_det
                logdet_loss = ld.mean() ** 2 + (ld.var() if ld.numel() > 1 else 0.0)
                loss = ce + cfg["lambda_logdet"] * logdet_loss
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            opt.step()
            sums["ce"] += ce.item()
            sums["logdet"] += float(logdet_loss.detach() if torch.is_tensor(logdet_loss) else logdet_loss)
            n += 1
        stats = {k: round(v / max(n, 1), 4) for k, v in sums.items()}
        stats["seconds"] = round(time.time() - start, 1)
        checkpoint(epoch, stats)

    inn.load_state_dict(best["state"][0])
    inn.eval()
    return dict(inn=inn, v_phi=best["state"][1], mu=mu, sigma=sigma, alpha=1.0,
                best_epoch=best["epoch"], best_val_prob=best["prob"], history=history)
