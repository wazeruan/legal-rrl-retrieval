"""Linear-chain CRF over sentence emissions, written directly in torch.

Batch-first. ``mask`` is a bool tensor (B, T) whose valid positions form a left-aligned
prefix of each row (padding only at the end). Padded positions of ``tags`` may hold any
valid tag index; they are ignored. Each sequence has its own score, so
``neg_log_likelihood`` returns one value per sequence.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn


class LinearChainCRF(nn.Module):
    def __init__(self, num_tags: int):
        super().__init__()
        if num_tags < 1:
            raise ValueError("CRF needs at least one tag")
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))  # [prev, next]
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        for p in (self.transitions, self.start_transitions, self.end_transitions):
            nn.init.uniform_(p, -0.1, 0.1)

    # -- input checks ------------------------------------------------------

    def _mask(self, emissions: Tensor, mask: Optional[Tensor]) -> Tensor:
        if emissions.dim() != 3 or emissions.size(-1) != self.num_tags:
            raise ValueError(f"emissions must be (batch, time, {self.num_tags}), got {tuple(emissions.shape)}")
        if mask is None:
            return torch.ones(emissions.shape[:2], dtype=torch.bool, device=emissions.device)
        mask = mask.to(device=emissions.device, dtype=torch.bool)
        lengths = mask.sum(dim=1)
        expected = torch.arange(emissions.size(1), device=emissions.device)[None, :] < lengths[:, None]
        if not torch.equal(mask, expected) or bool((lengths == 0).any()):
            raise ValueError("mask must mark a non-empty, left-aligned prefix of each sequence")
        return mask

    # -- forward algorithm ---------------------------------------------------

    def _log_partition(self, emissions: Tensor, mask: Tensor) -> Tensor:
        alpha = self.start_transitions + emissions[:, 0]  # (B, K)
        for t in range(1, emissions.size(1)):
            # scores[b, i, j]: best prefix ending in i at t-1, then transition i -> j, emit j at t
            scores = alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + emissions[:, t].unsqueeze(1)
            nxt = torch.logsumexp(scores, dim=1)
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)
        return torch.logsumexp(alpha + self.end_transitions, dim=1)

    def _gold_score(self, emissions: Tensor, tags: Tensor, mask: Tensor) -> Tensor:
        score = self.start_transitions[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, emissions.size(1)):
            step = self.transitions[tags[:, t - 1], tags[:, t]] + emissions[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            score = score + step * mask[:, t].to(step.dtype)
        lengths = mask.sum(dim=1)
        last = tags.gather(1, (lengths - 1).unsqueeze(1)).squeeze(1)
        return score + self.end_transitions[last]

    def neg_log_likelihood(self, emissions: Tensor, tags: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Per-sequence negative log-likelihood, shape (B,)."""
        mask = self._mask(emissions, mask)
        tags = tags.to(device=emissions.device, dtype=torch.long)
        return self._log_partition(emissions, mask) - self._gold_score(emissions, tags, mask)

    # -- Viterbi -------------------------------------------------------------

    @torch.no_grad()
    def decode(self, emissions: Tensor, mask: Optional[Tensor] = None) -> list[list[int]]:
        """Most likely tag sequence per row, trimmed to each row's valid length."""
        mask = self._mask(emissions, mask)
        bsz, steps, k = emissions.shape
        score = self.start_transitions + emissions[:, 0]
        backpointers: list[Tensor] = []
        identity = torch.arange(k, device=emissions.device).expand(bsz, k)
        for t in range(1, steps):
            cand = score.unsqueeze(2) + self.transitions.unsqueeze(0)  # (B, prev, next)
            best, arg = cand.max(dim=1)
            new = best + emissions[:, t]
            keep = mask[:, t].unsqueeze(1)
            score = torch.where(keep, new, score)
            # padded steps point to themselves so backtracking stays on the last valid tag
            backpointers.append(torch.where(keep, arg, identity))
        final = score + self.end_transitions
        last = final.argmax(dim=1).tolist()
        lengths = mask.sum(dim=1).tolist()
        bp_cpu = [bp.tolist() for bp in backpointers]
        paths: list[list[int]] = []
        for b in range(bsz):
            cur = last[b]
            path = [cur]
            for bp in reversed(bp_cpu):
                cur = bp[b][cur]
                path.append(cur)
            path.reverse()
            paths.append(path[: lengths[b]])
        return paths
