"""Re-use two repeat-task policies under one global joint budget."""
from .experts import cheap_first, observe
from .horizon import HorizonState, WIDTH
from .long import audits, evidence, fit_controller
from .routing import ANCHOR, FQ, Q, SL, UNIT

LOCAL_LIMIT = 6


class Staged:
    """Resolve anomaly first, then voyage. Each block gets a new routing decision."""
    def __init__(self, controllers, name, seed_index):
        self.controllers = controllers
        self.name = name
        self.seed_index = seed_index
        self.expert = [None, None]
        self.calls = [0, 0]
        self.paid = [0, 0]

    def choose(self, state):
        # The first affordable unfinished block wins. If only one credit
        # remains, there may be no affordable action in the first block.
        block = state.calls[0] // WIDTH
        start = block * WIDTH
        scope = slice(start, start + WIDTH)
        balance = min(state.remaining, max(0, LOCAL_LIMIT - self.paid[block]))
        local = HorizonState(("anomaly", "voyage")[block], "repeat",
                             state.sizes[scope], balance, state.cells[scope])
        if not local.calls:
            # The trained subpolicy has reached its local cap. Finish the
            # same investigation with the cheapest affordable action.
            full = HorizonState(local.kind, local.goal, local.sizes, state.remaining, local.cells)
            decision = "cheap_first", cheap_first(full) + start
        else:
            models, gate = self.controllers[block]
            expert = self.name
            if self.name in ("hybrid", "no_rl"):
                if self.calls[block] < 2:
                    expert = ANCHOR
                else:
                    if self.expert[block] is None:
                        pool = (SL, FQ, Q) if self.name == "hybrid" else (SL,)
                        self.expert[block] = gate.select(observe(local), pool)
                    expert = self.expert[block]
            decision = expert, models[self.seed_index][expert](local) + start
        self.calls[block] += 1
        self.paid[block] += state.cells[decision[1]].price
        return decision


def play(audit, budget, policy):
    steps, state = [], audit.start(budget)
    while state.calls:
        expert, index = policy.choose(state)
        after = audit.step(state, index)
        steps.append(evidence(state, index, after, expert))
        state = after
    spent = budget - state.remaining
    return dict(steps=steps, decision=state.proof or "abstain", credits=spent,
                reward=round(float(state.proof is not None) - UNIT * spent, 12))


def evaluate(fold, budget, seed, failure, seeds, episodes):
    controllers = [fit_controller(fold, kind, "repeat", LOCAL_LIMIT, seed, failure, seeds, episodes)
                   for kind in ("anomaly", "voyage")]
    yield from test_controllers(controllers, fold.test, budget, seed, failure)


def test_controllers(controllers, cases, budget, seed, failure):
    """Replay a fixed pair of trained controllers on a new failure tape."""
    models = controllers[0][0]
    for case, audit in audits(cases, "joint", "joint", seed, failure):
        traces = {}
        for name in (*models[0], "no_rl", "hybrid"):
            n = len(models) if name in (Q, "hybrid") else 1
            traces[name] = [play(audit, budget, Staged(controllers, name, i)) for i in range(n)]
        minimum = audit.minimum(audit.start(budget))
        diagnostics = dict(feasible=minimum <= budget, min_credits=minimum, min_calls=audit.min_calls)
        yield case, "staged", diagnostics, traces
