"""Fetch pinned NOAA development and holdout objects without decoding any records."""
import argparse
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from src.agent_rl.event import data

DATES = data.source.DEV + data.PLANNED


def fetch(day, scratch):
    source = data if day in data.PLANNED else data.source
    path = data.private(scratch,f"ais-{day}.csv.zst")
    if path.exists():
        return source.verify_file(path,day)
    size, _, tag = source.PINS[day]
    url = data.source.BASE.format(day=day,year=day[:4])
    request = Request(url,headers={"If-Match":f'"{tag}"'})
    with TemporaryDirectory(dir=scratch) as temp:
        staged = Path(temp)/path.name
        with urlopen(request,timeout=180) as response, staged.open("xb") as out:
            if (response.status != 200 or response.headers.get("ETag","").strip('"') != tag
                    or int(response.headers["Content-Length"]) != size):
                raise ValueError("Unexpected source version")
            copyfileobj(response,out,length=1024*1024)
        checksum = source.verify_file(staged,day)
        staged.rename(path)
        return checksum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch",required=True,type=Path)
    parser.add_argument("--date",choices=DATES)
    args = parser.parse_args()
    data.check_dates()
    data.source.check_dates()
    args.scratch.mkdir(mode=0o700,parents=True,exist_ok=True)
    for day in ([args.date] if args.date else DATES):
        print(day,fetch(day,args.scratch),flush=True)
