"""DiLoCo outer-loop math for LoRA fragments (Douillard et al., 2023; Decoupled DiLoCo, 2026).

Several learners (here: chains of workers) train their own copy of the adapters. A fragment is a
contiguous range of layers. When a fragment is synchronised, each reporting learner contributes
its change since the global value, weighted by how much it trained, and the global value takes an
outer SGD step (with Nesterov momentum) along the merged change.
"""

import torch


def fragment_ranges(boundaries, num_layers, pieces=1):
    """Fragments covering [0, num_layers): split at every span boundary of every learner, so each
    fragment lies inside one stage of every chain, then into up to `pieces` parts each."""
    cuts = sorted({0, num_layers, *(b for b in boundaries if 0 < b < num_layers)})
    fragments = []
    for start, end in zip(cuts, cuts[1:]):
        count = max(1, min(pieces, end - start))
        edges = [start + (end - start) * i // count for i in range(count + 1)]
        fragments.extend(zip(edges, edges[1:]))
    return fragments


def offsets(num_fragments, period):
    """Step offset (mod `period`) at which each fragment is synchronised, spread evenly."""
    return [(p * period) // num_fragments for p in range(num_fragments)]


def weight(tokens, steps):
    """Decoupled DiLoCo's quantity x quality weight: tokens * (tokens / steps)."""
    return tokens * tokens / steps if steps > 0 and tokens > 0 else 0.0


def merge(theta, learners, weights, method="avg"):
    """The merged change (theta - learner), one tensor per entry of `theta`.

    "avg" is the weighted mean. "rda" (radial-directional averaging) averages the directions and
    the norms of each tensor's changes separately, so disagreeing learners do not shrink the step."""
    if method not in ("avg", "rda"):
        raise ValueError("merge method must be 'avg' or 'rda'")
    total = sum(weights)
    if total <= 0:
        return None
    result = []
    for i, current in enumerate(theta):
        deltas = [current - values[i] for values, w in zip(learners, weights) if w > 0]
        shares = [w / total for w in weights if w > 0]
        mean = sum(d * s for d, s in zip(deltas, shares))
        if method == "rda" and len(deltas) > 1:
            norms = [d.norm() for d in deltas]
            direction = sum((d / n) * s for d, n, s in zip(deltas, norms, shares) if n > 0)
            if torch.is_tensor(direction) and direction.norm() > 1e-12:
                radius = sum(n * s for n, s in zip(norms, shares))
                mean = direction / direction.norm() * radius
        result.append(mean)
    return result


class OuterOptimizer:
    """SGD (Nesterov momentum) on the global fragments, treating the merged change as a gradient.
    With lr=1 and momentum=0 the new global value is the weighted average of the learners."""

    def __init__(self, lr=1.0, momentum=0.0):
        if lr <= 0 or not 0 <= momentum < 1:
            raise ValueError("outer lr must be positive and momentum in [0, 1)")
        self.lr, self.momentum, self.buffers = lr, momentum, {}

    def step(self, key, theta, delta):
        if self.momentum:
            old = self.buffers.get(key)
            buffer = delta if old is None else [self.momentum * b + d for b, d in zip(old, delta)]
            self.buffers[key] = [b.clone() for b in buffer]
            delta = [d + self.momentum * b for d, b in zip(delta, buffer)]
        return [t - self.lr * d for t, d in zip(theta, delta)]


class GraceWindow:
    """How long the syncer waits for stragglers after the quorum has reported (paper Eq. 3):
    a fraction `gamma` of the slack left before a synchronisation would delay the next ones."""

    def __init__(self, overlap=2, gamma=0.9, maximum=None, alpha=0.3):
        self.overlap, self.gamma, self.maximum, self.alpha = overlap, gamma, maximum, alpha
        self.step_time = self.sync_time = None

    def _ema(self, old, value):
        return value if old is None else (1 - self.alpha) * old + self.alpha * value

    def observe_step(self, seconds):
        self.step_time = self._ema(self.step_time, seconds)

    def observe_sync(self, seconds):
        self.sync_time = self._ema(self.sync_time, seconds)

    def seconds(self):
        if self.step_time is None:
            return 0.0
        slack = self.overlap * self.step_time - (self.sync_time or 0.0)
        wait = max(0.0, min(self.gamma * slack, self.step_time))  # at most one step
        return wait if self.maximum is None else min(wait, self.maximum)
