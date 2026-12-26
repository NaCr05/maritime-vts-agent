import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import DBSCAN

from src.geo_fence import check_all_zones, get_violation_trajectory_segments
from src.speed_anomaly import detect_global
from src.stay_point_detection import detect_anchor_clusters, EARTH_RADIUS_NM
from src.voyage_segmentation import segment_voyages


def observations(lat, speed=0, ids=1):
    return pd.DataFrame({
        "lat": lat, "lon": 120, "sog": speed, "vessel_id": ids,
        "time": pd.date_range("2020-01-01 12:00:31.123", periods=len(lat), freq="h"),
    })


@pytest.mark.parametrize("zone", [
    {"name": "rect", "lat_min": 0, "lat_max": 1, "lon_min": 119, "lon_max": 121},
    {"name": "circle", "lat": 0.5, "lon": 120, "radius_nm": 35},
])
def test_no_highlight_between_geofence_entries(zone):
    points = observations([0.2, 0.5, 7, 0.8, 1.0])
    results = check_all_zones(points, [zone])
    assert results.iloc[0].n_entries == 2
    assert results.iloc[0].duration_h == 2
    paths = get_violation_trajectory_segments(points, results)[1]["paths"]
    assert paths == [[[120, 0.2], [120, 0.5]], [[120, 0.8], [120, 1.0]]]


def test_global_stops_never_span_vessels():
    points = observations([1] * 6, [0, 0, 0, 5, 5, 5], [1, 2, 3, 1, 2, 3])
    result = detect_global(points, threshold=0.1)
    assert len(result) == 6
    assert set(result.sog_mean) == {2.5}


def test_voyage_range_can_recover_original_points():
    points = observations([1, 2, 3], 5)
    trip = segment_voyages(points).iloc[0]
    assert pd.Timestamp(trip.start_time) == points.time.iloc[0]
    assert pd.Timestamp(trip.end_time) == points.time.iloc[-1]


@pytest.mark.parametrize("eps,min_samples", [(0.1, 2), (0.5, 7), (2, 1), (1, 300)])
def test_cluster_labels_match_reference(eps, min_samples):
    rng = np.random.default_rng(118)
    lat = np.r_[rng.normal(30, 0.009, 100), rng.normal(31, 0.02, 60), [32, 32, 33]]
    points = observations(lat)
    expected = DBSCAN(eps=eps / EARTH_RADIUS_NM, min_samples=min_samples, metric="haversine").fit_predict(
        np.radians(points[["lat", "lon"]].to_numpy())
    )
    _, assigned = detect_anchor_clusters(points, eps_nm=eps, min_samples=min_samples)
    np.testing.assert_array_equal(assigned.cluster_id, expected)
