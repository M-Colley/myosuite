# Copyright (c) MyoSuite Authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0. Adapted from NDM Gym
# (github.com/Frank-ZY-Dou/ndm-gym, MIT; see LICENSE-ndm-gym.txt in training/supermimic/)
# and SuperTrack (Fussell, Bergamin, Holden, ACM TOG 2021).
"""SuperTrack world-model and critic-free policy losses for musculoskeletal tracking."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from supermimic.heads import StepCtx, TrackingHeads
from supermimic.kinematics import SkeletonKinematics
from supermimic.rotations import mat_to_6d, mm3, mv3, so3_log

WM_TERMS = ("pos", "vel", "rot", "ang")
LOCAL_TERMS = ("lpos", "lvel", "lrot", "lang", "hei", "up")
TRACK_TERMS = LOCAL_TERMS + ("rpos", "rrot")


class LossBalancer(nn.Module):
    """Self-calibrating term weights set on the first update so each term starts at 1.0."""

    def __init__(self, n_terms: int) -> None:
        super().__init__()
        self.register_buffer("w", torch.ones(n_terms))
        self.register_buffer("scale", torch.ones(n_terms))
        self.register_buffer("ready", torch.zeros((), dtype=torch.bool))
        self._calibrated = False

    @property
    def calibrated(self) -> bool:
        if not self._calibrated:
            self._calibrated = bool(self.ready)
        return self._calibrated

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        self._calibrated = False

    @torch.no_grad()
    def calibrate(self, terms: torch.Tensor, n_elements: torch.Tensor) -> None:
        safe = terms.detach().float().clamp(min=1e-6)
        ok = torch.isfinite(safe).all()
        w = torch.where(ok, 1.0 / safe, self.w)
        sc = torch.where(
            ok, safe / n_elements.to(safe.dtype).clamp(min=1.0), self.scale
        )
        self.w.copy_(w)
        self.scale.copy_(sc)
        self.ready.fill_(True)
        self._calibrated = True


def local_body_features(
    bp: torch.Tensor,
    bR: torch.Tensor,
    bv: torch.Tensor,
    bw: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """SuperTrack root-local body features ``(lpos, lvel, lrot, lang, hei, up)``."""
    Rt = bR[..., :1, :, :].transpose(-1, -2)
    lp = mv3(Rt, bp - bp[..., :1, :])
    lv = mv3(Rt, bv)
    lr = mat_to_6d(mm3(Rt, bR))
    lw = mv3(Rt, bw)
    return lp, lv, lr, lw, bp[..., 2], bR[..., 0, 2, :]


def wm_window_l1_terms(
    kin: SkeletonKinematics,
    S_hat: tuple,
    S_true: tuple,
    *,
    mask: torch.Tensor,
    squared: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """World-space body ``(pos, vel, rot, ang)`` window errors ``(4,)``, element counts ``(4,)``, and last-step error."""
    bsz, win = S_true[0].shape[:2]
    flat_hat = tuple(x.reshape(bsz * win, *x.shape[2:]) for x in S_hat[:6])
    flat_true = tuple(x.reshape(bsz * win, *x.shape[2:]) for x in S_true[:6])
    ph, Rh, vh, wh = kin.forward(*flat_hat, all_bodies=True)
    with torch.no_grad():
        pt, Rt, vt, wt = kin.forward(*flat_true, all_bodies=True)
    norm = (lambda z: z.square()) if squared else (lambda z: z.abs())
    per_step = torch.stack(
        (
            norm(ph - pt).sum(dim=(-1, -2)),
            norm(vh - vt).sum(dim=(-1, -2)),
            norm(so3_log(mm3(Rt.transpose(-1, -2), Rh))).sum(dim=(-1, -2)),
            norm(wh - wt).sum(dim=(-1, -2)),
        ),
        dim=-1,
    ).view(bsz, win, 4)
    m = mask.unsqueeze(-1).float()
    denom = mask.sum().clamp(min=1.0)
    mean_terms = (per_step * m).sum(dim=(0, 1)) / denom
    nb = kin.num_bodies
    counts = torch.tensor(
        [3 * nb, 3 * nb, 3 * nb, 3 * nb], device=ph.device, dtype=torch.float32
    )
    return mean_terms, counts, per_step[:, -1, 0] / max(3 * nb, 1)


def supertrack_tracking_terms(
    heads: TrackingHeads,
    S: tuple,
    f: torch.Tensor,
    *,
    include_root: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-rollout SuperTrack L1 tracking terms ``(N, n_terms)`` and element counts ``(n_terms,)``."""
    ctx = StepCtx(S, f)
    bp, bR, bv, bw = heads.fk(ctx)
    with torch.no_grad():
        r_p = heads.root_p[f]
        r_R = heads.root_R[f]
        r_v = heads.motion.frames["root_qvel"][f, :3]
        r_w_body = heads.motion.frames["root_qvel"][f, 3:6]
        r_Rb = mm3(r_R, heads.kin.R_off.T)
        r_w = mv3(r_Rb, r_w_body)
        r_q = heads.q[f]
        cols = torch.as_tensor(heads.kin.info.indep_cols, device=f.device)
        r_qd = heads.ref_qd[f][:, cols]
        ref_fk = heads.kin.forward(r_p, r_R, r_v, r_w, r_q, r_qd)

    pred_local = local_body_features(bp, bR, bv, bw)
    ref_local = local_body_features(*ref_fk)
    errs = [
        (x - r).abs().flatten(1) for x, r in zip(pred_local, ref_local, strict=True)
    ]
    if include_root:
        errs.append((S[0] - r_p).abs())
        errs.append(so3_log(mm3(r_R.transpose(-1, -2), S[1])).abs())
    counts = torch.tensor(
        [e.shape[1] for e in errs], device=f.device, dtype=torch.float32
    )
    summed = torch.stack([e.sum(dim=-1) for e in errs], dim=-1)
    return summed, counts


def target_rate_penalty(
    a: torch.Tensor,
    a_prev: torch.Tensor,
    *,
    action_unit: float = 0.5,
) -> torch.Tensor:
    """Smooth-target penalty ``((a - a_prev) / action_unit)^2`` averaged over actuators ``(N,)``."""
    return ((a - a_prev) / action_unit).square().mean(dim=-1)


class _ScaleGrad(torch.autograd.Function):
    """Forward identity that multiplies backward gradients by a constant scalar."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad * ctx.scale, None


def decay_rollout_grads(
    state: torch.Tensor | tuple[torch.Tensor, ...],
    lam: float,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Scale imagined-state backward gradients by ``lam`` per rollout step (forward identity).

    Losses ``d`` steps after an action reach it with weight ``lam ** d``.
    """
    if lam == 1.0:
        return state
    if torch.is_tensor(state):
        return _ScaleGrad.apply(state, lam) if state.requires_grad else state
    return tuple(
        _ScaleGrad.apply(t, lam) if (torch.is_tensor(t) and t.requires_grad) else t
        for t in state
    )


def smoothness_penalty(
    net: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    eps: float = 1e-2,
    n_dirs: int = 1,
    keep: torch.Tensor | None = None,
) -> torch.Tensor:
    """Finite-difference Jacobian smoothness penalty ``||net(x + eps u) - net(x)||^2 / eps^2``.

    Estimates sensitivity along ``n_dirs`` random unit input perturbations ``u`` to keep
    learned world-model BPTT gradients well-conditioned.
    """
    if n_dirs < 1 or eps <= 0.0:
        return x.new_zeros(())
    base = net(x)
    total = x.new_zeros(())
    for _ in range(n_dirs):
        u = torch.randn_like(x)
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        diff = (net(x + eps * u) - base).square().mean(dim=-1) / (eps * eps)
        if keep is not None:
            mask = keep.to(diff.dtype)
            diff = torch.where(mask > 0, diff, torch.zeros_like(diff))
            total = total + diff.sum() / mask.sum().clamp(min=1.0)
        else:
            total = total + diff.mean()
    return total / n_dirs


def high_freq_energy_share(
    q: torch.Tensor,
    dt: float,
    cutoff_hz: float = 5.0,
) -> torch.Tensor:
    """Fraction of joint-velocity spectral energy above ``cutoff_hz`` (one-sided Parseval ``rfft``).

    Doubles interior ``rfft`` bins ``[1 : (n + 1) // 2]`` while leaving DC (bin 0) and the
    even-length Nyquist bin undoubled, preserving exact Parseval energy across even and odd
    trajectory lengths.
    """
    if q.shape[0] < 3:
        raise ValueError(
            f"high_freq_energy_share requires T >= 3 frames, got {q.shape[0]}"
        )
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    v = torch.diff(q.float(), dim=0) / dt
    v = v - v.mean(dim=0, keepdim=True)
    n = v.shape[0]
    power = torch.fft.rfft(v, dim=0).abs().square()
    one_sided = power.clone()
    one_sided[1 : (n + 1) // 2] = one_sided[1 : (n + 1) // 2] * 2.0
    freqs = torch.fft.rfftfreq(n, d=dt, device=q.device)
    high = one_sided[freqs > cutoff_hz].sum(dim=0)
    total = one_sided[freqs > 0.0].sum(dim=0).clamp(min=1e-12)
    return high / total
