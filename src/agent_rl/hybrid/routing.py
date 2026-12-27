"""One hand-off, trained on paired out-of-fold continuation returns."""
from dataclasses import dataclass

import numpy as np

ANCHOR = "knn_replan"
SL = "supervised"
FQ = "fitted_q"
Q = "q_learning"
UNIT = 0.02


@dataclass(frozen=True)
class Router:
    """Fit separately by task and budget. The anchor wins ties and weak evidence."""
    examples: tuple

    def select(self, observation, candidates):
        if len(self.examples) < 10:
            return ANCHOR
        x = np.asarray(observation)
        distance = np.array([np.sum((x - other) ** 2) for other, _ in self.examples])
        cutoff = np.partition(distance, min(20, len(distance)) - 1)[min(20, len(distance)) - 1]
        near = [r for d, (_, r) in zip(distance, self.examples) if d <= cutoff + 1e-12]
        # Ten pseudo-observations at the task-wide training average stabilize
        # local estimates. Only paired advantages over the anchor are used.
        choice, margin = ANCHOR, 0.01
        for name in candidates:
            local = sum(r[name] - r[ANCHOR] for r in near)
            pooled = sum(r[name] - r[ANCHOR] for _, r in self.examples) / len(self.examples)
            advantage = (local + 10 * pooled) / (len(near) + 10)
            if advantage > margin + 1e-12:
                choice, margin = name, advantage
        return choice


def run(start, advance, policies, observe, *, prefix, router=None, name=ANCHOR, collect=False):
    """One common paid prefix. Only training examples may branch counterfactually.

    advance is the simulator transition. Each expert gets just the observation.
    Test cases are committed to at most one continuation, with no rewind.
    """
    state = start
    history = []
    for _ in range(prefix):
        if state.proof is not None or not state.calls:
            break
        action = policies[ANCHOR](state)
        if action == "abstain":
            break
        state = advance(state, action)
        history.append((ANCHOR, action, state))

    def finish(expert, record):
        current = state
        while current.proof is None and current.calls:
            action = policies[expert](current)
            if action == "abstain":
                break
            current = advance(current, action)
            if record:
                history.append((expert, action, current))
        return current

    if collect:
        if state.proof is not None or not state.calls:
            return None
        payoffs = {}
        for expert in policies:
            final = finish(expert, False)
            payoffs[expert] = float(final.proof is not None) - UNIT * (state.remaining - final.remaining)
        return observe(state), payoffs
    if state.proof is None and state.calls:
        if router is not None:
            pool = [SL] if name == "no_rl" else [p for p in (SL, FQ, Q) if p in policies]
            name = router.select(observe(state), pool)
        state = finish(name, True)
    spent = start.remaining - state.remaining
    return dict(decision=state.proof or "abstain", credits=spent,
                reward=round(float(state.proof is not None) - UNIT * spent, 12)), history
