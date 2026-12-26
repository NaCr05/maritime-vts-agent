"""One canonical CSV reader for the app, tools and offline scanner."""
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
SUMMARY_FILE = DATASET_DIR.parent / "data" / "vessel_summary.json"

ALIASES = {
    "vessel_id": ("渔船id", "vessel_id", "ship_id"),
    "lat": ("纬度", "latitude", "lat"),
    "lon": ("经度", "longitude", "lon"),
    "sog": ("速度", "speed", "sog"),
    "cog": ("方向", "heading", "direction", "cog"),
    "time": ("时间", "timestamp", "time"),
}
COLUMNS = {name: field for field, names in ALIASES.items() for name in names}


def read_points(path: Path) -> tuple[pd.DataFrame, int]:
    for encoding in ("utf-8-sig", "gbk"):
        try:
            raw = pd.read_csv(path, encoding=encoding, dtype=str)
            break
        except UnicodeDecodeError:
            continue
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise ValueError(f"{path.name} 的 CSV 格式无效") from exc
    else:
        raise ValueError(f"{path.name} 需要 UTF-8 或 GBK 编码")

    raw = raw.rename(columns=lambda name: COLUMNS.get(name.strip().lower(), name))
    missing = set(ALIASES) - set(raw.columns)
    if missing or raw.columns.has_duplicates:
        raise ValueError(f"{path.name} 缺少或重复 AIS 列，请检查 {', '.join(ALIASES)}")
    points = raw[list(ALIASES)].copy()
    # Naive timestamps keep their wall clock. Explicit offsets are converted to UTC.
    points["time"] = pd.to_datetime(
        points["time"], format="mixed", errors="coerce", utc=True
    ).dt.tz_localize(None)
    for field in ("vessel_id", "lat", "lon", "sog", "cog"):
        points[field] = pd.to_numeric(points[field], errors="coerce")
    valid = (
        points.time.notna()
        & points.vessel_id.between(1, 999_999_999)
        & (points.vessel_id == np.floor(points.vessel_id))
        & points.lat.between(-90, 90) & points.lon.between(-180, 180)
        & np.isfinite(points.sog) & (points.sog >= 0)
        & points.cog.between(0, 360, inclusive="left")
    )
    cleaned = points.loc[valid].astype({"vessel_id": "int64"})
    return cleaned, len(raw) - len(cleaned)


def vessel_records(points: pd.DataFrame, sources: dict[int, list[str]]) -> list[dict]:
    """Compute metadata for exactly the selected rows, grouped by vessel."""
    records = []
    for vid, group in points.groupby("vessel_id"):
        start, end = group.time.min(), group.time.max()
        stopped = int((group.sog < 0.5).sum())
        step = group.time.sort_values().diff().dt.total_seconds().median() if len(group) > 1 else None
        files = sources[int(vid)]
        records.append({
            "vessel_id": int(vid),
            "n_points": len(group),
            "time_start": start.isoformat(),
            "time_end": end.isoformat(),
            "lat_range": [float(group.lat.min()), float(group.lat.max())],
            "lon_range": [float(group.lon.min()), float(group.lon.max())],
            "sog_range": [round(float(group.sog.min()), 1), round(float(group.sog.max()), 1)],
            "sog_mean": round(float(group.sog.mean()), 1),
            "duration_hours": round((end - start).total_seconds() / 3600, 1),
            "sample_rate_min": round(float(step) / 60, 1) if step is not None else None,
            "n_stopped_points": stopped,
            "stopped_ratio": round(stopped / len(group) * 100, 1),
            "filename": files[0] if len(files) == 1 else None,
            **({"filenames": files} if len(files) > 1 else {}),
        })
    return records


class AISLoader:
    def __init__(self, dataset_dir: Path = DATASET_DIR):
        self.dataset_dir = Path(dataset_dir)
        self._registry: list[dict] = []
        self._all_data: pd.DataFrame | None = None
        self._sources: dict[int, list[str]] = {}
        self.rejected_rows: dict[str, int] = {}

    @property
    def csv_files(self):
        return sorted(self.dataset_dir.glob("*.csv"))

    def load_all(self, use_summary: bool = True) -> pd.DataFrame:
        """Refresh from CSV. The legacy use_summary flag is accepted for compatibility.

        Reading every CSV is necessary for trajectories. Never let a generated
        summary select files, exclude new ones, or override actual observations.
        """
        frames = []
        sources = {}
        rejected = {}
        for path in self.csv_files:
            points, dropped = read_points(path)
            if dropped:
                rejected[path.name] = dropped
            if not points.empty:
                for vid in points.vessel_id.unique():
                    sources.setdefault(int(vid), []).append(path.name)
                frames.append(points)
        if not frames:
            raise ValueError("CSV 数据集中没有有效的 AIS 轨迹点，请检查文件和字段")
        data = pd.concat(frames, ignore_index=True).sort_values(
            ["vessel_id", "time"], kind="stable", ignore_index=True
        )
        registry = vessel_records(data, sources)
        self._all_data, self._registry = data, registry
        self._sources, self.rejected_rows = sources, rejected
        return data

    @property
    def registry(self) -> list[dict]:
        if self._all_data is None:
            self.load_all()
        return self._registry

    @property
    def all_data(self) -> pd.DataFrame:
        if self._all_data is None:
            return self.load_all()
        return self._all_data

    def get_vessel(self, vessel_id: int) -> pd.DataFrame | None:
        result = self.all_data.loc[self.all_data.vessel_id == vessel_id].copy()
        return result if not result.empty else None

    def get_vessels_by_time(self, time_start: pd.Timestamp, time_end: pd.Timestamp) -> list[int]:
        points = self.all_data
        mask = points.time.between(time_start, time_end)
        return sorted(points.loc[mask, "vessel_id"].unique().tolist())

    def get_vessels_by_area(
        self, lat_min: float, lat_max: float, lon_min: float, lon_max: float
    ) -> list[int]:
        points = self.all_data
        mask = points.lat.between(lat_min, lat_max) & points.lon.between(lon_min, lon_max)
        return sorted(points.loc[mask, "vessel_id"].unique().tolist())

    @property
    def months(self) -> list[str]:
        return sorted(self.all_data.time.dt.to_period("M").unique().astype(str).tolist())

    def month_points(self, month: str) -> pd.DataFrame:
        start = pd.Timestamp(f"{month}-01")
        end = start + pd.DateOffset(months=1)
        points = self.all_data
        return points.loc[points.time.between(start, end, inclusive="left")].copy()

    def get_vessels_by_month(self, year: int, month: int) -> list[dict]:
        return vessel_records(self.month_points(f"{year:04d}-{month:02d}"), self._sources)
