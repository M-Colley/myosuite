# Copyright 2026 The muscle-supermimic Authors. Modified for MyoSuite by the MyoSuite Authors.
#
# Licensed under the Apache License, Version 2.0. See NOTICE-muscle-supermimic.txt in
# training/supermimic/ for the notices of the code it includes.
"""Fixed-size GPU replay buffer of simulator transitions, laid out as (time, env).

Port of supermimic_vibed's ``buffer.py``. Muscle-sized fields (700 activations, 700 excitations) are
stored in fp16, and the action before a transition is read from the previous row instead of stored.

Ported from muscle-supermimic (github.com/kaibohex/muscle-supermimic, Apache-2.0) at commit
8a6244b, ``src/muscle_supermimic/rl/supermimic/buffer.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class StartFilter:
    """A fixed horizon and the read-only clip tables used by a policy graph."""

    clip_id: torch.Tensor
    clip_end: torch.Tensor
    horizon: int

    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        return f + self.horizon <= self.clip_end[self.clip_id[f]]


class ReplayBuffer:
    def __init__(
        self,
        T: int,
        N: int,
        body_dim: int,
        num_muscles: int,
        num_touch: int,
        device: str,
    ):
        self.T, self.N, self.device = T, N, device
        f16 = torch.float16
        self.fields = {
            "s": ((body_dim,), torch.float32),  # body state before the step
            "act": ((num_muscles,), f16),  # muscle activations before the step
            "touch": ((num_touch,), torch.float32),  # foot touch before the step
            "a": ((num_muscles,), f16),  # excitation applied during the step
            "s1": (
                (body_dim,),
                torch.float32,
            ),  # body state after the step (activations follow analytically)
            "touch1": ((num_touch,), torch.float32),  # foot touch after the step
            "r": ((), torch.float32),
            "f": ((), torch.long),
            "ep_step": ((), torch.int32),
            "done": ((), torch.bool),
        }
        self.data = {
            k: torch.zeros((T, N) + shape, dtype=dt, device=device)
            for k, (shape, dt) in self.fields.items()
        }
        self.ptr, self.size = 0, 0
        # cuda_graph (BlinkMimic): device copies of ptr and size, so that sampling captured in a CUDA graph follows the
        # write head and the fill level (uniform draws scaled by them instead of randint with host bounds: the same
        # distribution, another random stream); use_device_ptr() switches them on
        self.ptr_t = self.size_t = None
        # overlap_collect: sampling reads a snapshot of the write head and fill level (taken by snapshot() while no
        # collection runs), so that updates running concurrently with a collection never see its writes; the fill
        # level is capped at T - reserve, keeping the next `reserve` rows (the ones being overwritten) out of reach
        self.sample_ptr_t = self.sample_size_t = None
        self.writes, self.sample_writes = 0, None
        self._checked, self._expires = None, 0
        self.reserve = 0

    def use_device_ptr(self):
        self.ptr_t = torch.full((), self.ptr, dtype=torch.long, device=self.device)
        self.size_t = torch.full((), self.size, dtype=torch.long, device=self.device)

    def use_sample_snapshot(self, reserve: int):
        """Sample from snapshot() instead of the live write head (needs use_device_ptr). `reserve`: the most steps a
        collection writes between two snapshots."""
        assert self.ptr_t is not None and 0 < reserve < self.T
        self.sample_ptr_t, self.sample_size_t = self.ptr_t.clone(), self.size_t.clone()
        self.reserve = reserve
        self._expires = 0  # The smaller capacity can evict a checked start.
        self.snapshot()

    def snapshot(self):
        """The write head and fill level that sampling reads until the next snapshot (on the current stream)."""
        self.sample_writes = self.writes
        self.sample_ptr_t.copy_(self.ptr_t)
        self.sample_size_t.copy_(torch.clamp(self.size_t, max=self.T - self.reserve))

    def add(self, tr: dict):
        for k in self.fields:
            self.data[k][self.ptr] = tr[k]
        self.advance_host()
        if self.ptr_t is not None:
            self.ptr_t.fill_(self.ptr)
            self.size_t.fill_(self.size)

    def add_device(self, tr: dict):
        """Advance both heads eagerly. A graph caller advances the host after replay."""
        row = self.ptr_t.view(1)
        for k in self.fields:
            self.data[k].index_copy_(0, row, tr[k].unsqueeze(0).to(self.data[k].dtype))
        self.ptr_t.copy_((self.ptr_t + 1) % self.T)
        self.size_t.copy_(torch.clamp(self.size_t + 1, max=self.T))
        if not row.is_cuda or not torch.cuda.is_current_stream_capturing():
            self.advance_host()

    def advance_host(self):
        self.writes += 1
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _size(self):
        if self.sample_size_t is not None:
            return self.sample_size_t
        return self.size_t if self.size_t is not None else self.size

    def _randint(self, lo: int, hi, B: int) -> torch.Tensor:
        """Uniform integers in [lo, hi), hi a host int or (device-side bounds) a 0-dim tensor."""
        if isinstance(hi, int):
            return torch.randint(lo, hi, (B,), device=self.device)
        n = hi - lo
        # A float32 draw has too few distinct values for large replay tables.
        u = torch.rand(B, dtype=torch.float64, device=self.device)
        return lo + torch.minimum((u * n).long(), n - 1)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time index (0 = oldest) to the storage row."""
        ptr = (
            self.sample_ptr_t
            if self.sample_ptr_t is not None
            else self.ptr_t
            if self.ptr_t is not None
            else self.ptr
        )
        return (ptr - self._size() + age) % self.T

    def _get(self, age: torch.Tensor, env: torch.Tensor, keys) -> dict:
        rows = self._row(age)
        out = {k: self.data[k][rows, env] for k in keys}
        for k in ("act", "a"):
            if k in out:
                out[k] = out[k].float()
        return out

    def _last_action(self, age: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
        """The action that led into the state at ``age`` (zero at an episode start); needs age >= 1."""
        first = self.data["ep_step"][self._row(age), env] == 0
        prev = self.data["a"][self._row(age - 1), env].float()
        return torch.where(first.unsqueeze(-1), 0.0, prev)

    def _snapshot_writes(self) -> int:
        if self.sample_writes is None:
            return self.writes
        if self.writes - self.sample_writes > self.reserve:
            raise RuntimeError("collection exceeded the replay snapshot reserve")
        return self.sample_writes

    def check_windows(self, k: int) -> None:
        if not 0 < k <= min(self._snapshot_writes(), self.T - self.reserve):
            raise ValueError("replay needs a complete world-model window")

    def sample_windows(self, B: int, k: int) -> dict:
        """k-step windows; returns dict of (B, k, ...) tensors and a validity mask (B, k)."""
        self.check_windows(k)
        t0 = self._randint(0, self._size() - k + 1, B)
        env = torch.randint(0, self.N, (B,), device=self.device)
        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        out = self._get(
            ages,
            env.unsqueeze(-1).expand_as(ages),
            ("s", "act", "a", "s1", "touch1", "done"),
        )
        # transition j is valid if no episode ended at transitions 0..j-1
        d = out["done"].float()
        out["mask"] = torch.cumprod(
            torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1
        )
        return out

    def _eligible_slots(
        self, hist: int, valid: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        lo = max(hist, 1)  # row 0 has no previous action
        ages = torch.arange(lo, self.T - self.reserve, device=self.device)
        size = self._size()
        # Keep a fixed shape while filling. Clamp before indexing to avoid
        # even reading rows that the concurrent collector may overwrite.
        rows = self._row(ages.clamp_max(size - 1))
        return valid(self.data["f"][rows]) & (ages < size)[:, None]

    def check_starts(
        self, hist: int, valid: Callable[[torch.Tensor], torch.Tensor] | None
    ) -> torch.Tensor | None:
        """Check before capture or replay. Return the mask if one was evaluated."""
        writes = self._snapshot_writes()
        if (
            isinstance(valid, StartFilter)
            and writes < self._expires
            and self._checked == (hist, valid)
        ):
            return None
        capacity = self.T - self.reserve
        size = min(writes, capacity)
        if size <= max(hist, 1):
            raise ValueError("replay needs room for history and a previous action")
        if valid is None:
            return None
        slots = self._eligible_slots(hist, valid)
        eligible = slots.any(dim=1)
        offsets = torch.arange(1, len(eligible) + 1, device=self.device)
        remaining = int((offsets * eligible).max())
        if not remaining:
            raise RuntimeError("no valid start for the imagination horizon in replay")
        # The newest eligible row still has its history until these writes
        # fill the unused space and evict its earliest required action.
        # Arbitrary callbacks can depend on mutable state. Only the fixed
        # rule used for capture can retain a proof across calls.
        if isinstance(valid, StartFilter):
            self._expires = writes + (capacity - size) + remaining
            self._checked = (hist, valid)
        return slots

    def sample_starts(
        self,
        B: int,
        hist: int,
        *,
        valid: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[dict, dict]:
        """Draw uniformly with replacement, then gather each state and its history."""
        lo = max(hist, 1)
        eligible = self.check_starts(hist, valid)
        if valid is None:
            age = self._randint(lo, self._size(), B)
            env = torch.randint(0, self.N, (B,), device=self.device)
        else:
            if eligible is None:
                eligible = self._eligible_slots(hist, valid)
            # Invert the cumulative counts without building a variable-size
            # list of indices. Zero-based ranks skip gaps via right=True.
            counts = eligible.flatten().cumsum(0, dtype=torch.int64)
            ranks = self._randint(0, counts[-1], B)
            slots = torch.searchsorted(counts, ranks, right=True)
            age, env = lo + slots // self.N, slots % self.N
        return self._starts_at(age, env, hist)

    def _starts_at(
        self, age: torch.Tensor, env: torch.Tensor, hist: int
    ) -> tuple[dict, dict]:
        """Gather each start and its history, oldest first, clamped to the episode."""
        keys = ("s", "act", "touch", "f", "ep_step")
        start = self._get(age, env, keys)
        start["last_a"] = self._last_action(age, env)
        back = torch.arange(hist - 1, -1, -1, device=self.device)  # hist-1 ... 0
        back = torch.minimum(
            back.unsqueeze(0), start["ep_step"].long().unsqueeze(-1)
        )  # stay inside the episode
        hage = age.unsqueeze(-1) - back
        henv = env.unsqueeze(-1).expand_as(hage)
        hist_d = self._get(hage, henv, keys)
        hist_d["last_a"] = self._last_action(hage, henv)
        return start, hist_d
