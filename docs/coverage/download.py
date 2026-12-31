"""Fetch public daily objects into private scratch without parsing any AIS records."""
import argparse
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from src.agent_rl.coverage import data

BLOCK = 1024 * 1024


def validate(day, start, block, headers):
    size, checksum, tag = data.PINS[day]
    end = min(size, start+BLOCK)-1
    if (not 0 <= start < size or len(block) != end-start+1
            or headers.get("ETag", "").strip('"') != tag
            or headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
            or headers.get("x-ms-blob-content-md5") != checksum
            or headers.get("Content-MD5") != b64encode(md5(block,usedforsecurity=False).digest()).decode()):
        raise ValueError("Unexpected range, checksum or source version")


def fetch(day, scratch, workers):
    path = data.private(scratch,f"ais-{day}.csv.zst")
    size, _, tag = data.PINS[day]
    url = data.BASE.format(day=day,year=day[:4])
    if path.exists():
        return data.verify_file(path,day)

    def read(start):
        end = min(size, start+BLOCK)-1
        request = Request(url,headers={"If-Match":f'"{tag}"',"Range":f"bytes={start}-{end}",
                                       "x-ms-version":"2020-10-02","x-ms-range-get-content-md5":"true"})
        with urlopen(request,timeout=180) as response:
            block = response.read(BLOCK+1)
            validate(day,start,block,response.headers)
            return block

    with TemporaryDirectory(dir=scratch) as temp:
        staged = Path(temp)/path.name
        with ThreadPoolExecutor(workers) as pool, staged.open("xb") as out:
            for first in range(0,size,BLOCK*workers):
                for chunk in pool.map(read,range(first,min(first+BLOCK*workers,size),BLOCK)):
                    out.write(chunk)
        checksum = data.verify_file(staged,day)
        staged.rename(path)
        return checksum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch",required=True,type=Path)
    parser.add_argument("--date",choices=tuple(data.PINS))
    parser.add_argument("--workers",type=int,default=4,choices=range(1,17))
    args = parser.parse_args()
    data.check_dates()
    args.scratch.mkdir(parents=True,exist_ok=True,mode=0o700)
    for date in ([args.date] if args.date else data.DEV+data.PLANNED):
        print(date,fetch(date,args.scratch,args.workers),flush=True)
