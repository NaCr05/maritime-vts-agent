"""Audit the last test day's replacement using only eligible identity counts."""

import argparse
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from src.agent_rl.listwise import data


def check(cases=data.DATA):
    screen = data._read(data.DATA.parent / "screened.json")
    history = data.archived()
    first = date(2026, 6, 4)
    last = date.fromisoformat(data.DAYS[-1])
    dates = [(first + timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]
    assert list(screen) == [d for d in dates if d not in history]
    assert list(screen)[-1] == data.DAYS[-1]
    for d, entry in screen.items():
        assert 0 <= entry["eligible"] <= entry["candidates"]
        assert (entry["eligible"] >= data.MIN_CASES) == (d == data.DAYS[-1])
    panel = data._read(cases / "blind.json")["panels"][data.DAYS[-1]]
    assert screen[data.DAYS[-1]] == dict(candidates=panel["candidates"], eligible=panel["available"],
                                        sha256=panel["source_sha256"])
    return screen


def replay(scratch, cases, mirror):
    from src.agent_rl.preference.ingest import read

    screen = check(cases)
    excluded, _ = data._development(scratch, cases)
    earlier = set()
    panels = data._read(cases / "blind.json")["panels"]
    with TemporaryDirectory(dir=scratch) as tmp:
        for day in data.DAYS[:-1]:
            rows = data._candidates(scratch, day, mirror)
            selected, meta = data.panel(rows, day, excluded, earlier, Path(tmp))
            assert meta == panels[day]
            earlier.update(selected)
    base = data.BASE.replace("huggingface.co", "hf-mirror.com") if mirror else data.BASE
    for day, entry in screen.items():
        name = f"ais-{day}.parquet"
        path = data.obtain(scratch, name, base + name, entry["sha256"])
        records = read(path, day)
        ids = {row[0] for row in records}
        assert len(ids) == len(records) == entry["candidates"]
        assert len(ids - excluded - earlier) == entry["eligible"]
        print(day, entry["eligible"], "eligible")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=data.DATA)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()
    replay(args.scratch, args.cases, args.mirror)
