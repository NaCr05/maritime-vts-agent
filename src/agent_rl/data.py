"""Build the historical task from the same validated samples as the app."""
from dataclasses import dataclass

from src.ais_loader import AISLoader

from .env import Case


def load_cases(loader=None, windows=5) -> tuple[Case, ...]:
    if type(windows) is not int or windows <= 0:
        raise ValueError("Expected a positive number of windows")
    points = (loader or AISLoader()).all_data
    cases = []
    for (vessel, month), group in points.groupby(["vessel_id", points.time.dt.to_period("M")]):
        n = len(group)
        if n < windows:
            raise ValueError(f"{vessel} {month} has only {n} samples for {windows} windows")
        # AISLoader preserves source order for equal timestamps.
        hits = (group.sog < 0.5).to_numpy()
        edges = [j * n // windows for j in range(windows + 1)]
        sizes = tuple(b - a for a, b in zip(edges, edges[1:]))
        low = tuple(int(hits[a:b].sum()) for a, b in zip(edges, edges[1:]))
        cases.append(Case(int(vessel), str(month), sizes, low))
    return tuple(cases)


@dataclass(frozen=True)
class Split:
    train: tuple[Case, ...]
    test: tuple[Case, ...]

    def __post_init__(self):
        if not self.train or not self.test:
            raise ValueError("Split needs non-empty training and test sets")
        if {x.vessel for x in self.train} & {x.vessel for x in self.test}:
            raise ValueError("Training and test vessels must be disjoint")


def leave_one_vessel_out(cases):
    for vessel in sorted({x.vessel for x in cases}):
        yield Split(tuple(x for x in cases if x.vessel != vessel),
                    tuple(x for x in cases if x.vessel == vessel))


def hold_out_year(cases, year=2020) -> Split:
    test = tuple(x for x in cases if int(x.month[:4]) == year)
    excluded = {x.vessel for x in test}
    train = tuple(x for x in cases if x.vessel not in excluded and int(x.month[:4]) < year)
    return Split(train, test)
