"""Prepare local road and count layers in British National Grid coordinates."""

import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

r = Path(__file__).resolve().parents[1] / "work"
base = r / "city/gis"
base.mkdir(exist_ok=True)
d = pd.read_csv(r / "city/analysis/observed_hourly_counts.csv")
points = pd.read_csv(r / "city/analysis/map_count_points.csv")
manifest = []
spatial = []
for city, tiles in [("Bristol", ["ST"]), ("Manchester", ["SJ", "SD"])]:
    a = d[d.city == city]
    xmin, xmax = a.easting.min() - 900, a.easting.max() + 900
    ymin, ymax = a.northing.min() - 900, a.northing.max() + 900
    cx = (xmin + xmax) / 2
    cy = (ymin + ymax) / 2
    w = xmax - xmin
    h = ymax - ymin
    ratio = 9.2 / 12.5
    if w / h > ratio:
        h = w / ratio
    else:
        w = h * ratio
    bounds = (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))
    frames = []
    for tile in tiles:
        frames.append(
            gpd.read_file(r.parent / f"inputs/roads/{tile}_RoadLink.shp", bbox=bounds)
        )
    roads = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True), crs="EPSG:27700"
    ).drop_duplicates("identifier")
    roads = roads[roads.geometry.notna() & ~roads.geometry.is_empty].copy()
    clip = box(*bounds)
    roads.geometry = roads.geometry.intersection(clip)
    roads = roads[roads.geometry.type.isin(["LineString", "MultiLineString"])]
    roads = roads.rename(
        columns={
            "class": "rd_class",
            "roadNumber": "road_num",
            "identifier": "os_id",
            "name1": "rd_name",
            "formOfWay": "form_way",
        }
    )
    keep = ["os_id", "rd_class", "road_num", "rd_name", "form_way", "geometry"]
    roads = roads[keep]
    roads["map_class"] = np.where(
        roads.rd_class.isin(["Motorway", "A Road", "B Road"]), "Main roads", "Other roads"
    )
    path = base / f"{city}_context.gpkg"
    roads.to_file(path, layer="roads", driver="GPKG")
    a = points[(points.city == city) & (points.year == 2025)].copy()
    g = gpd.GeoDataFrame(
        a, geometry=gpd.points_from_xy(a.easting, a.northing), crs="EPSG:27700"
    )
    g = g.rename(
        columns={
            "count_point_id": "count_id",
            "capacity_required": "req_cap",
            "capacity_band": "cap_band",
        }
    )
    g.to_file(path, layer="count_points", driver="GPKG")
    nearest = (
        g.sjoin_nearest(
            roads[["os_id", "road_num", "geometry"]], how="left", distance_col="road_distance_m"
        )
        .reset_index()
        .sort_values("road_distance_m")
        .drop_duplicates("count_id")
    )
    nearest[
        ["city", "count_id", "road", "road_num", "road_distance_m", "easting", "northing"]
    ].to_csv(base / f"{city}_point_road_check.csv", index=False)
    spatial.append(
        {
            "city": city,
            "points": len(g),
            "max_nearest_road_distance_m": float(nearest.road_distance_m.max()),
            "median_nearest_road_distance_m": float(nearest.road_distance_m.median()),
            "over_50m": int((nearest.road_distance_m > 50).sum()),
            "over_100m": int((nearest.road_distance_m > 100).sum()),
        }
    )
    manifest.append(
        {
            "city": city,
            "tiles": tiles,
            "bbox": bounds,
            "roads": len(roads),
            "points_2025": len(g),
            "path": str(path.relative_to(r)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "crs": "EPSG:27700",
            "use": "Roads provide geographical context. Points retain the published locations.",
        }
    )
    print(
        city,
        "roads",
        len(roads),
        "points",
        len(g),
        "distance max",
        nearest.road_distance_m.max(),
        flush=True,
    )
(base / "input_manifest.json").write_text(json.dumps(manifest, indent=2))
(r / "checks/city_spatial_validation.json").write_text(json.dumps(spatial, indent=2))
