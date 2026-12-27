"""Online tabular Q-learning from sampled, budget-limited AIS investigations."""
from dataclasses import dataclass, field
from random import Random

from .horizon import HorizonState, WIDTH
from .routing import UNIT


def _bins(state):
    """Aggregate resolved sections per block, keeping the candidate's local evidence."""
    counts = []
    for start in range(0, len(state.cells), WIDTH):
        outcomes = [c.hit for c in state.cells[start:start + WIDTH]]
        counts.append((outcomes.count(True), outcomes.count(False)))
    context = state.kind, state.goal, state.remaining, tuple(counts)
    actions = []
    for i in state.calls:
        cell = state.cells[i]
        # Expected overlap under independent membership, available after a scan.
        product = (cell.left or 0) * (cell.right or 0)
        actions.append((i, cell.stage, cell.price, product >= state.sizes[i]))
    return context, actions


@dataclass(slots=True)
class _Node:
    state: HorizonState
    actions: list
    values: dict
    children: dict = field(default_factory=dict)


def train(audits, budget, *, seed, episodes=2000):
    """Fit one table and return a greedy policy on public observations only."""
    audits = tuple(audits)
    if not audits or type(episodes) is not int or episodes < 1:
        raise ValueError("Need training audits and a positive episode count")
    rng = Random(seed)
    table = {}

    def node(state):
        context, actions = _bins(state)
        values = table.setdefault(context, {})
        for action in actions:
            values.setdefault(action, 0.1)
        return _Node(state, actions, values)

    roots = [(audit, node(audit.start(budget))) for audit in audits]
    for _ in range(episodes):
        audit, current = rng.choice(roots)
        while current.actions:
            if rng.random() < 0.2:
                action = rng.choice(current.actions)
            else:
                action = max(current.actions, key=current.values.get)
            # A fixed audit has deterministic responses. Cache only prefixes
            # actually sampled for this audit, never outcomes across audits.
            index = action[0]
            child = current.children.get(index)
            if child is None:
                child = node(audit.step(current.state, index))
                current.children[index] = child
            paid = current.state.remaining - child.state.remaining
            future = (max(child.values[a] for a in child.actions) if child.actions
                      else float(child.state.proof is not None))
            q = current.values[action]
            current.values[action] = q + 0.15 * (future - UNIT * paid - q)
            current = child

    def choose(state):
        context, actions = _bins(state)
        if not actions:
            raise ValueError("No legal tool call")
        values = table.get(context, {})
        return max(actions, key=lambda a: values.get(a, 0.1))[0]

    return choose
