"""
AIS 数据查询模块
在 AISLoader 基础上封装常用查询接口，
并生成可供 RAG 使用的知识文本。
"""
import pandas as pd
import numpy as np
from typing import Optional
from .ais_loader import AISLoader


class AISQuery:
    def __init__(self, loader: Optional[AISLoader] = None):
        self.loader = loader or AISLoader()

    def load(self) -> "AISQuery":
        # The loader owns the snapshot, including explicit refreshes.
        _ = self.loader.all_data
        return self

    @property
    def df(self) -> pd.DataFrame:
        return self.loader.all_data

    @staticmethod
    def _mean_course(course: pd.Series) -> float | None:
        direction = np.exp(1j * np.deg2rad(course.to_numpy())).mean()
        if abs(direction) < 1e-10:
            return None
        return round(float(np.angle(direction, deg=True)) % 360, 1) % 360

    def vessel_summary(self, vessel_id: int, *, month: str | None = None) -> dict:
        """Return statistics computed on exactly the points shown in replay."""
        vdf = self.get_trajectory(vessel_id, month=month)
        if len(vdf) == 0:
            return {}

        sog = vdf["sog"]
        cog = vdf["cog"]
        time_range = (vdf["time"].max() - vdf["time"].min())

        # 计算航程（简单 Haversine 近似）
        total_distance = self._calc_total_distance(vdf)

        # 停泊段识别（速度 < 0.5 节）
        stopped = vdf[vdf["sog"] < 0.5]
        stopped_ratio = len(stopped) / len(vdf) * 100

        stopped_positions = stopped[["lat", "lon"]].head(10).to_dict("records")

        # 速度分段统计
        speed_buckets = {
            "停泊 (0-0.5kn)": float((sog < 0.5).sum()),
            "低速 (0.5-3kn)": float(((sog >= 0.5) & (sog < 3)).sum()),
            "中速 (3-6kn)": float(((sog >= 3) & (sog < 6)).sum()),
            "高速 (≥6kn)": float((sog >= 6).sum()),
        }

        return {
            "vessel_id": int(vessel_id),
            "n_points": len(vdf),
            "time_start": str(vdf["time"].min()),
            "time_end": str(vdf["time"].max()),
            "duration_hours": round(time_range.total_seconds() / 3600, 1),
            "lat_center": round(float(vdf["lat"].mean()), 5),
            "lon_center": round(float(np.angle(np.exp(1j * np.deg2rad(
                vdf["lon"].to_numpy()
            )).mean(), deg=True)), 5),
            "lat_range": [round(float(vdf["lat"].min()), 5),
                          round(float(vdf["lat"].max()), 5)],
            "lon_range": [round(float(vdf["lon"].min()), 5),
                          round(float(vdf["lon"].max()), 5)],
            "sog_min": round(float(sog.min()), 1),
            "sog_max": round(float(sog.max()), 1),
            "sog_mean": round(float(sog.mean()), 1),
            "sog_median": round(float(sog.median()), 1),
            "cog_mean": self._mean_course(cog),
            "total_distance_nm": round(total_distance, 1),
            "stopped_ratio_pct": round(stopped_ratio, 1),
            "n_stopped_points": len(stopped),
            "speed_buckets": speed_buckets,
            "stopped_positions_sample": stopped_positions,
        }

    @classmethod
    def vessel_rows(cls, points: pd.DataFrame) -> list[dict]:
        """Statistics shared by the tool rankings, dashboard and monthly reports."""
        rows = []
        for vid, track in points.groupby("vessel_id"):
            track = track.sort_values("time", kind="stable")
            start, end = track.time.iloc[0], track.time.iloc[-1]
            rows.append({
                "vessel_id": int(vid), "n_points": len(track),
                "time_start": str(start), "time_end": str(end),
                "duration_hours": round((end - start).total_seconds() / 3600, 1),
                "total_distance_nm": round(cls._calc_total_distance(track), 1),
                "sog_mean": round(float(track.sog.mean()), 1),
                "sog_max": round(float(track.sog.max()), 1),
                "stopped_ratio_pct": round(float((track.sog < 0.5).sum() / len(track) * 100), 1),
            })
        return rows

    def multi_vessel_comparison(self, vessel_ids: list[int], *, month: str | None = None) -> dict:
        """对比多艘船的统计信息。"""
        result = {}
        for vid in vessel_ids:
            result[vid] = self.vessel_summary(vid, month=month)
        return result

    def get_trajectory(
        self,
        vessel_id: int,
        time_start: Optional[pd.Timestamp] = None,
        time_end: Optional[pd.Timestamp] = None,
        *, month: str | None = None,
    ) -> pd.DataFrame:
        """获取轨迹（可按时间切片）。"""
        df = self.df if month is None else self.loader.month_points(month)
        vdf = df[df["vessel_id"] == vessel_id].copy()
        if time_start:
            vdf = vdf[vdf["time"] >= time_start]
        if time_end:
            vdf = vdf[vdf["time"] <= time_end]
        return vdf.sort_values("time", kind="stable")

    def get_multi_trajectories(
        self,
        vessel_ids: list[int],
        time_start: Optional[pd.Timestamp] = None,
        time_end: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """获取多船轨迹。"""
        df = self.df
        mask = df["vessel_id"].isin(vessel_ids)
        if time_start:
            mask &= df["time"] >= time_start
        if time_end:
            mask &= df["time"] <= time_end
        return df[mask].sort_values("time", kind="stable")

    def generate_rag_knowledge(self, vessel_id: int) -> str:
        """生成船只的 RAG 知识文本，用于注入知识库。"""
        s = self.vessel_summary(vessel_id)
        if not s:
            return f"未找到渔船 ID {vessel_id} 的数据。"

        lines = [
            f"渔船 {vessel_id} 的航行记录摘要：",
            f"数据点数：{s['n_points']} 个，",
            f"记录时间范围：{s['time_start']} 至 {s['time_end']}，",
            f"总航行时长：约 {s['duration_hours']} 小时，",
            f"航速统计：平均 {s['sog_mean']} 节，最高 {s['sog_max']} 节，最低 {s['sog_min']} 节，中位数 {s['sog_median']} 节，",
            (f"平均航向：{s['cog_mean']} 度（0=北，90=东），"
             if s["cog_mean"] is not None else "航向分布无明确平均方向，"),
            f"地理活动范围：纬度 {s['lat_range'][0]}°N ~ {s['lat_range'][1]}°N，",
            f"经度 {s['lon_range'][0]}°E ~ {s['lon_range'][1]}°E，",
            f"活动中心：约 {s['lat_center']}°N, {s['lon_center']}°E，",
            f"估算总航程：约 {s['total_distance_nm']} 海里，",
            f"停泊点占比：{s['stopped_ratio_pct']}%（速度低于 0.5 节视为停泊），",
        ]

        sb = s["speed_buckets"]
        lines.append(
            f"速度分布：停泊 {sb['停泊 (0-0.5kn)']:.0f} 点，"
            f"低速 {sb['低速 (0.5-3kn)']:.0f} 点，"
            f"中速 {sb['中速 (3-6kn)']:.0f} 点，"
            f"高速 {sb['高速 (≥6kn)']:.0f} 点。"
        )

        return "".join(lines)

    def current_summaries(self) -> dict[int, str]:
        """Use the same loaded CSV snapshot as the analysis pages."""
        return {row["vessel_id"]: self.generate_rag_knowledge(row["vessel_id"])
                for row in self.loader.registry}

    def generate_all_knowledge(self) -> list[str]:
        return list(self.current_summaries().values())

    @staticmethod
    def _calc_total_distance(df: pd.DataFrame) -> float:
        """使用 Haversine 公式估算相邻点间总航程（海里）。"""
        if len(df) < 2:
            return 0.0

        lats = np.radians(df["lat"].values)
        lons = np.radians(df["lon"].values)
        dlat = np.diff(lats)
        dlon = np.diff(lons)

        a = np.sin(dlat / 2) ** 2 + np.cos(lats[:-1]) * np.cos(lats[1:]) * np.sin(dlon / 2) ** 2
        c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        nm_per_rad = 180 * 60 / np.pi
        return float(np.sum(c * nm_per_rad))

    @staticmethod
    def haversine_distance(
        lat1: float, lon1: float,
        lat2: float, lon2: float
    ) -> float:
        """两点间 Haversine 距离（海里）。"""
        R = 180 * 60 / np.pi
        phi1, phi2 = np.radians(lat1), np.radians(lat2)
        dphi = np.radians(lat2 - lat1)
        dlam = np.radians(lon2 - lon1)
        a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
        return float(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))) * R)
