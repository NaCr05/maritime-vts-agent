"""Pinned public NOAA daily files. Fetch a fixed, transport-checked byte range."""
from base64 import b64encode
from hashlib import md5
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "https://noaaocm.blob.core.windows.net/ais/csv2/csv{year}/ais-{day}.csv.zst"
BLOCK = 4 * 1024 ** 2
COUNT = 14
# Continue 16 MiB extensions if minute coverage is still insufficient.
# 232 MiB fits even the shortest object in the manifest.
COUNTS = tuple(range(COUNT, 59, 4))
# Azure ETag, byte length and whole-object MD5 from HEAD before evaluation.
PINS = {
    "2025-07-12": ("0x8DE89A8F66C5FCF", 279420294, "aIAt8YQiQQpCVZc0d7JMlA=="),
    "2025-08-20": ("0x8DE89A8EF3807EC", 244109904, "TxW1CIeQ7ObWSsd28iY5AA=="),
    "2025-09-09": ("0x8DE89A8F36ED214", 246325116, "XY+0yAx/fGC9pP5z1uWEpA=="),
    "2025-10-24": ("0x8DE89A8F2F9171B", 253955366, "WeQEZOxOUvXrqC+P5hSxHQ=="),
    "2025-11-16": ("0x8DE89A8F383DDAA", 253963147, "SrQXObg5xSeJn4gI6C4SBg=="),
    "2025-12-10": ("0x8DE89A8F0137AB9", 249048701, "RCkQLA00ns8K3bBgmXEDDw=="),
    "2026-04-29": ("0x8DF15BB8C190CC6", 261768858, "PrbuAQI0rYuFQl6cYEtl8w=="),
    "2026-06-22": ("0x8DF15BB868E4B33", 282079357, "Bt8xwAtmSkglJ3uzacdqYg=="),
    "2026-07-05": ("0x8DF54A0DA79D292", 332367408, "s78n33iX39CdmYYd79pYVQ=="),
    "2026-07-11": ("0x8DF54A0CC1DA2A0", 300533174, "Ys2VjPlJyWp3dORFnnS2WA=="),
    "2026-07-16": ("0x8DF54A0DA519051", 303091454, "E+EqoC24yfzGcw536cbx/A=="),
    "2026-07-27": ("0x8DF54A0DB10EA5C", 315978079, "0LG9ZqSQqAmxWqug2+hDHw=="),
    "2026-08-04": ("0x8DF54A0D8E78747", 281832871, "QN5NLHIEYcnrHxmHAqaxEw=="),
    "2026-08-09": ("0x8DF54A0D53599DA", 279349009, "Mv3c3c4PO4JPoz4ksUi48A=="),
    "2026-08-15": ("0x8DF54A0D7705401", 303131361, "TA7IP44KO4HjXpgTFo4Shw=="),
    "2026-08-26": ("0x8DF54A0D06D6B14", 286690644, "TiEE6tQ+qkChinwJbrrHPg=="),
    "2026-09-04": ("0x8DF54A0DABEF231", 291011475, "QWVGp/YO64hKD0ZhR9x6Dw=="),
    "2026-09-06": ("0x8DF54A0D6844E2D", 305194032, "CBqQpDH3FOO9ka1H6gbq0w=="),
    "2026-09-15": ("0x8DF54A0D55753C6", 289933242, "6A/S550IdP4VblOAaNU3GA=="),
    "2026-09-26": ("0x8DF54A0D5CC10B4", 287040419, "bFIOgj6c3cdCgfjQY2eQJw=="),
    "2026-09-27": ("0x8DF54A0D5B153C8", 284945510, "0IAMVQ2K4FTuDUOcKFZGgg=="),
    "2026-09-28": ("0x8DF54A0D9290184", 273030709, "0zs0BObbMZTub6H7fVrbKQ=="),
    "2026-09-30": ("0x8DF54A0D96BEF49", 265438943, "ZhQPo606zly2Dt+YyLwXbg=="),
}


# Failed the coverage check before scoring. Kept only for the exclusion audit.
REJECTED = {"2026-08-02": ("0x8DF54A0D7925BC5", 280664147, "sIrY0jsITi4KFft+ebC8kg==")}


def _pin(day):
    return PINS[day] if day in PINS else REJECTED[day]


def validate(day, index, chunk, headers):
    etag, length, checksum = _pin(day)
    start = index * BLOCK
    expected = f"bytes {start}-{start + BLOCK - 1}/{length}"
    if (not 0 <= index < max(COUNTS) or len(chunk) != BLOCK
            or headers.get("Content-Range") != expected or headers.get("ETag") != f'"{etag}"'
            or headers.get("x-ms-blob-content-md5") != checksum
            or headers.get("Content-MD5") != b64encode(md5(chunk).digest()).decode()):
        raise ValueError(f"Unexpected NOAA response for {day} block {index}")


def prefix(scratch: Path, day: str, count=None) -> bytes:
    from email.message import Message
    from email.parser import BytesHeaderParser

    if count is not None and count not in COUNTS:
        raise ValueError("Unexpected prefix length")
    directory = scratch / "blocks"
    directory.mkdir(parents=True, exist_ok=True)
    url = BASE.format(year=day[:4], day=day)
    chunks = []
    for index in range(COUNT if count is None else count):
        path = directory / f"{day}.{index:03}"
        metadata = directory / f"{day}.{index:03}.headers"
        if metadata.exists() and path.exists():
            chunk = path.read_bytes()
            headers = BytesHeaderParser().parsebytes(metadata.read_bytes())
            validate(day, index, chunk, headers)
        else:
            start = index * BLOCK
            request = Request(url, headers={
                "If-Match": f'"{_pin(day)[0]}"',
                "Range": f"bytes={start}-{start + BLOCK - 1}",
                "x-ms-version": "2022-11-02", "x-ms-range-get-content-md5": "true",
            })
            with urlopen(request, timeout=180) as response:
                chunk = response.read(BLOCK + 1)
                validate(day, index, chunk, response.headers)
                headers = Message()
                for key in ("ETag", "Content-Range", "Content-MD5", "x-ms-blob-content-md5"):
                    headers[key] = response.headers[key]
                metadata.write_bytes(headers.as_bytes())
                path.write_bytes(chunk)
        chunks.append(chunk)
    return b"".join(chunks)
