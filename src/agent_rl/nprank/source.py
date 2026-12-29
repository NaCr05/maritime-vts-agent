"""Fetch pinned NOAA broadcast prefixes and recheck every cached Azure range."""
from base64 import b64encode
from email.parser import BytesHeaderParser
from hashlib import md5
from pathlib import Path
from urllib.request import Request, urlopen

from ..exchange.source import BASE, BLOCK, COUNTS

# Azure ETag, full compressed byte length and whole-blob Content-MD5 from HEAD.
# The range checksums below are transport integrity checks for the bytes read.
PINS = {
    "2026-07-07": ("0x8DF54A0D4B63ABC", 288535128, "jI3xvGsuBtJtHCUWc4nRZQ=="),
    "2026-07-25": ("0x8DF54A0CF0862AF", 331559957, "olxSOlLSlUTP7Ju4pHVbDA=="),
    "2026-08-16": ("0x8DF54A0D0DF269D", 305622035, "EK9y0fPqHbn1EkWGZqyp6A=="),
    "2026-08-21": ("0x8DF54A0DA9C75D5", 274582256, "dVxh4UIJQDUOafBJrD/hAA=="),
    "2026-09-07": ("0x8DF54A0DA756AB6", 296482788, "DOQnc8bWPooDjGMhvbYEYg=="),
    "2026-09-19": ("0x8DF54A0D92F89E6", 284867049, "yGcgsQrE1R7vlK8Wgahf8g=="),
}
DAYS = tuple(PINS)


def validate(day, index, chunk, headers):
    if day not in PINS or type(index) is not int or not 0 <= index < max(COUNTS):
        raise ValueError("Unapproved NOAA day or block")
    etag, length, checksum = PINS[day]
    start = index * BLOCK
    if (start + BLOCK > length or len(chunk) != BLOCK
            or headers.get("Content-Length") != str(BLOCK)
            or headers.get("Content-Range") != f"bytes {start}-{start + BLOCK - 1}/{length}"
            or headers.get("ETag") != f'"{etag}"'
            or headers.get("x-ms-blob-content-md5") != checksum
            or headers.get("Content-MD5") != b64encode(md5(chunk).digest()).decode()):
        raise ValueError(f"Invalid NOAA range for {day} block {index}")


def _cached_headers(raw):
    # Accept raw curl dumps (including a CONNECT response) or email-style fields.
    if raw.startswith(b"HTTP/"):
        status, _, raw = raw.rsplit(b"HTTP/", 1)[-1].partition(b"\n")
        if status.split()[1:2] != [b"206"]:
            raise ValueError("Expected a partial NOAA response")
    return BytesHeaderParser().parsebytes(raw)


def prefix(scratch: Path, day: str, count=14, *, cache_only=False) -> bytes:
    """Return the first count verified 4 MiB chunks; only fetch missing chunks."""
    if day not in PINS or type(count) is not int or count not in COUNTS:
        raise ValueError("Unapproved NOAA day or prefix size")
    directory = Path(scratch) / "blocks"
    if not cache_only:
        directory.mkdir(parents=True, exist_ok=True)
    url = BASE.format(year=day[:4], day=day)
    blocks = []
    for i in range(count):
        path = directory / f"{day}.{i:03}"
        metadata = directory / f"{day}.{i:03}.headers"
        if cache_only and not (path.is_file() and metadata.is_file()):
            raise FileNotFoundError(f"Missing NOAA cache for {day} block {i}")
        if path.exists() or metadata.exists():
            if not (path.is_file() and metadata.is_file()):
                raise ValueError(f"Incomplete NOAA cache for {day} block {i}")
            data = path.read_bytes()
            validate(day, i, data, _cached_headers(metadata.read_bytes()))
        else:
            offset = i * BLOCK
            request = Request(url, headers={
                "If-Match": f'"{PINS[day][0]}"',
                "Range": f"bytes={offset}-{offset + BLOCK - 1}",
                "x-ms-version": "2022-11-02", "x-ms-range-get-content-md5": "true",
            })
            with urlopen(request, timeout=600) as response:
                if response.status != 206:
                    raise ValueError("Expected a partial NOAA response")
                data = response.read(BLOCK + 1)
                validate(day, i, data, response.headers)
                metadata.write_bytes(response.headers.as_bytes())
            path.write_bytes(data)
        blocks.append(data)
    return b"".join(blocks)
