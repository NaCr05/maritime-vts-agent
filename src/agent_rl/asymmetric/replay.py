"""Meter elective attempts without altering the original desk's compulsory calls."""
from ..preference import desk
from ..stream.env import SETTLEMENT

TRACKS = ("free", "paced", "matched")


def target(issued):
    """Nearest integer to three quarters of credits already issued, half up."""
    return (3 * issued + 2) // 4


def choose(slate, policy, active, *, paced, cap):
    """An upper bound may veto a discretionary purchase, never demand one."""
    if len(slate.actions) == 1:
        return slate.actions[0]
    if paced and not slate.required:
        if active >= target(slate.issued) or (cap is not None and active >= cap):
            return desk.DEFER
    return policy(slate)


def replay(group, profile, task, tape, base, policy, gate=None, *, paced=True, cap=None):
    if cap is not None and (not paced or type(cap) is not int or cap < 0):
        raise ValueError("Invalid elective cap")
    worker = base if gate is None else gate
    q = desk.Desk(group, profile, task, tape, worker)
    pending = [[] for _ in range(desk.END + 1)]
    rows, voluntary = [], []
    mandatory = 0
    for now in range(desk.START, desk.END + 1):
        for ship, early in pending[now]:
            rows.append(dict(ship.settle(task, now), early=early))
        if now > desk.LAST:
            continue
        q.advance()
        if not q.balance:
            action = desk.DEFER
        else:
            action = choose(q.observe(), policy, len(voluntary), paced=paced, cap=cap)
            mandatory += q.required
            if not q.required and action != desk.DEFER:
                voluntary.append(now)
        for ship in q.step(action):
            early = False
            if gate is not None:
                c = base(ship.signals, ship.paid)
                early = c.fallback == "W" and gate(ship.signals, ship.paid).fallback != "W"
            pending[ship.record.arrival + SETTLEMENT].append((ship, early))
    q.check()
    if (len(rows) != len(group) or sum(r["queries"] for r in rows) != q.quota
            or sum(r["tick"] for r in rows) != q.waits or len(voluntary) + mandatory != q.quota
            or (cap is not None and len(voluntary) != cap)):
        raise ValueError("Invalid settlement or unmatched elective cap")
    ledger = dict(quota=q.quota, mandatory=mandatory)
    return rows, ledger, tuple(voluntary)


def diagnostics(rows):
    alerts = [r for r in rows if r["early"] and r["alert"]]
    clears = [r for r in rows if r["early"] and not r["alert"]]
    detected = [r["tick"] for r in rows if r["target"] and r["alert"]]
    return dict(exits=len(clears) + len(alerts), clear_exits=len(clears), alert_exits=len(alerts),
                early_misses=sum(r["target"] for r in clears),
                early_false=sum(not r["target"] for r in alerts),
                detected_ticks=sum(detected), by30=sum(t <= 3 for t in detected),
                positive_ticks=sum(r["tick"] for r in rows if r["target"]))


def compare(group, profile, task, tape, base, rules):
    """Offline control. Match on voluntary counts alone, never on outcomes.

    A cap can only change decisions *after* that many elective purchases.
    Re-simulate the entire affected policy, including all later mandatory work.
    The free and paced runs never consult another policy or the offline cap.
    """
    def run(name, **kwargs):
        return replay(group, profile, task, tape, base, *rules[name], **kwargs)

    free = {name: run(name, paced=False) for name in rules}
    paced = {name: run(name) for name in rules}
    cap = min(len(r[2]) for r in paced.values())
    matched = {}
    for name, result in paced.items():
        item = result if len(result[2]) == cap else run(name, cap=cap)
        if item[2] != result[2][:cap]:
            raise ValueError("Voluntary prefix changed")
        matched[name] = item
    return dict(free=free, paced=paced, matched=matched)
