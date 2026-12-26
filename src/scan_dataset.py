"""Export metadata using the same normalized data as the app."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

if __package__:
    from .ais_loader import AISLoader, SUMMARY_FILE, read_points, vessel_records
else:
    from ais_loader import AISLoader, SUMMARY_FILE, read_points, vessel_records


def scan_vessel(csv_path: Path) -> dict | None:
    points, _ = read_points(csv_path)
    if points.empty:
        return None
    if points.vessel_id.nunique() != 1:
        raise ValueError("scan_vessel 只接受单船 CSV，请使用 AISLoader 扫描多艘船")
    return vessel_records(points, {int(points.vessel_id.iloc[0]): [csv_path.name]})[0]


def export_summary(loader: AISLoader, target: Path = SUMMARY_FILE) -> None:
    payload = json.dumps(loader.registry, ensure_ascii=False, indent=2, allow_nan=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        work = Path(tmp.name)
    try:
        work.write_text(payload, encoding="utf-8")
        work.replace(target)
    finally:
        work.unlink(missing_ok=True)


def main():
    loader = AISLoader()
    results = loader.registry
    export_summary(loader)
    print(f"已写入 {SUMMARY_FILE}，过滤无效记录 {sum(loader.rejected_rows.values())} 条")
    # ===== 汇总统计 =====
    print("\n" + "=" * 60)
    print("【汇总统计】")
    print("=" * 60)

    n_points_list = [r["n_points"] for r in results]
    durations = [r["duration_hours"] for r in results]
    stopped_ratios = [r["stopped_ratio"] for r in results]

    print(f"船只总数:       {len(results)} 艘")
    print(f"总数据点数:     {sum(n_points_list):,} 点")
    print(f"平均每船点数:   {np.mean(n_points_list):.0f} 点")
    print(f"最多点数船只:   {max(n_points_list)} 点")
    print(f"最少点数船只:   {min(n_points_list)} 点")
    print(f"平均航行时长:   {np.mean(durations):.1f} 小时")
    intervals = [r["sample_rate_min"] for r in results if r["sample_rate_min"] is not None]
    if intervals:
        print(f"采样间隔中位数为 {np.median(intervals):.1f} 分钟")

    print(f"\n平均停泊率:     {np.mean(stopped_ratios):.1f}%")
    print(f"停泊率 > 50% 的船: {sum(1 for r in stopped_ratios if r > 50)} 艘  "
          f"（可能是作业渔船）")
    print(f"停泊率 < 5% 的船:  {sum(1 for r in stopped_ratios if r < 5)} 艘   "
          f"（持续航行）")

    # 时间重叠分析
    all_times = []
    for r in results:
        t_start = pd.Timestamp(r["time_start"])
        t_end = pd.Timestamp(r["time_end"])
        all_times.append((t_start, t_end, r["vessel_id"]))

    all_times.sort(key=lambda x: x[0])

    # 找出时间窗口重叠的船对
    overlapping_pairs = []
    for i in range(len(all_times)):
        for j in range(i + 1, len(all_times)):
            s1, e1, id1 = all_times[i]
            s2, e2, id2 = all_times[j]
            if s1 <= e2 and s2 <= e1:  # 有重叠
                overlap = min(e1, e2) - max(s1, s2)
                overlapping_pairs.append((id1, id2, s1.date(), s2.date(), str(overlap)))

    # 按月份分组
    month_counts = loader.all_data.groupby(loader.all_data.time.dt.strftime("%Y-%m")).vessel_id.nunique().to_dict()

    print(f"\n按月份船只分布（船只可能跨月）:")
    for month, count in sorted(month_counts.items()):
        print(f"  {month}: {count} 艘")

    if overlapping_pairs:
        print(f"\n时间重叠的船对: {len(overlapping_pairs)} 对（可做多船联合分析）")
        # 取前 5 对展示
        for pair in overlapping_pairs[:5]:
            print(f"  船 {pair[0]} & 船 {pair[1]}  | 船1覆盖 {pair[2]}  船2覆盖 {pair[3]}  重叠 {pair[4]}")
    else:
        print("\n时间重叠的船对: 0 对（所有船不在同一时段活跃）")

    # 地理范围
    lats = [r["lat_range"] for r in results]
    lons = [r["lon_range"] for r in results]
    all_lats = [v for rng in lats for v in rng]
    all_lons = [v for rng in lons for v in rng]
    print(f"\n地理范围:")
    print(f"  LAT: {min(all_lats):.4f}°N ~ {max(all_lats):.4f}°N")
    print(f"  LON: {min(all_lons):.4f}°E ~ {max(all_lons):.4f}°E")

    # 判断主要海域
    mid_lat = (min(all_lats) + max(all_lats)) / 2
    mid_lon = (min(all_lons) + max(all_lons)) / 2
    print(f"  中心: {mid_lat:.4f}°N, {mid_lon:.4f}°E")

    if 30 <= mid_lat <= 32 and 121 <= mid_lon <= 124:
        print("  -> 东海长江口/舟山渔场水域")


if __name__ == "__main__":
    main()
