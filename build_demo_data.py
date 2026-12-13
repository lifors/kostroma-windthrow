"""Подготовить вырезки Sentinel-2 и контуры из каталога Shikhov et al. (2020)."""

import argparse
import io
import json
from datetime import datetime
from math import ceil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import rasterio
import shapefile
from rasterio.crs import CRS
from rasterio.windows import Window, from_bounds
from rasterio.warp import Resampling, reproject, transform, transform_geom
from shapely import make_valid
from shapely.geometry import mapping, shape


DATA = Path(__file__).resolve().parent / "data"
WGS84 = CRS.from_epsg(4326)
# Второе поле — индекс полигона в событии после сортировки по площади в исходной CRS.
SITES = [
    (624, 0, "ML-20160807", "ML-20160827", "Ветровал 624 · восток области"),
    (636, 0, "ML-20160725", "ML-20160807", "Ветровал 636 · север области"),
    (625, 0, "LL-20160807", "LL-20160906", "Ветровал 625 · север области"),
    (655, 1, "MK-20170720", "MK-20170817", "Ветровал 655 · юго-восток области"),
]


def open_catalog(path: Path) -> dict:
    with ZipFile(path) as archive:
        parts = {ext: io.BytesIO(archive.read(f"GIS/Windthrows.{ext}")) for ext in ("shp", "shx", "dbf")}
    required = {row[0] for row in SITES}
    with shapefile.Reader(**parts) as layer:
        return {item.record["ID"]: item for item in layer.iterShapeRecords() if item.record["ID"] in required}


def write_raster(path, image, crs, affine):
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(path, "w", driver="GTiff", width=image.shape[2], height=image.shape[1], count=3,
                           dtype="uint8", crs=crs, transform=affine, compress="deflate", photometric="RGB") as dest:
            dest.write(image)
            dest.write_mask(np.any(image > 0, axis=0))


def crop_pair(before_path, after_path, geometry):
    with rasterio.open(after_path) as after:
        projected = shape(transform_geom(WGS84, after.crs, mapping(geometry)))
        left, bottom, right, top = projected.bounds
        size = max(256, 32 * ceil((max(right - left, top - bottom) / 10 + 64) / 32))
        row, col = after.index((right + left) / 2, (bottom + top) / 2)
        window = Window(col - size // 2, row - size // 2, size, size)
        after_image = after.read(window=window, boundless=True, fill_value=0)
        grid = after.window_transform(window)
        crs = after.crs
        bounds = rasterio.windows.bounds(window, after.transform)
    with rasterio.open(before_path) as before:
        if before.crs != crs:
            raise ValueError("Для демонстрации оба снимка должны быть из одной плитки Sentinel-2.")
        before_window = from_bounds(*bounds, transform=before.transform).round_offsets().round_lengths()
        cropped = before.read(window=before_window, boundless=True, fill_value=0)
        before_image = np.zeros_like(after_image)
        reproject(cropped, before_image, src_transform=before.window_transform(before_window), src_crs=before.crs,
                  dst_transform=grid, dst_crs=crs, resampling=Resampling.nearest)

    # Воспроизводимая положительная точка имитирует ситуацию, когда оператор знает примерное место повреждения.
    inside = geometry.representative_point()
    easting, northing = transform(WGS84, crs, [inside.x], [inside.y])
    col, row = (~grid) * (easting[0], northing[0])
    return before_image, after_image, crs, grid, [int(col), int(row)]


def build(catalog: Path, images: Path):
    sources = json.loads((DATA / "satellite_sources.json").read_text(encoding="utf-8"))
    events = open_catalog(catalog)
    cases = []
    for event_id, polygon_index, before_key, after_key, title in SITES:
        event = events[event_id]
        props = event.record.as_dict()
        geometry = make_valid(shape(event.shape.__geo_interface__))
        polygons = sorted((p for p in getattr(geometry, "geoms", [geometry]) if p.geom_type == "Polygon"),
                          key=lambda p: p.area, reverse=True)
        polygon = polygons[polygon_index]
        scene_id = f"wt-{event_id}-{polygon_index + 1}"
        folder = DATA / scene_id
        folder.mkdir(exist_ok=True)
        before, after, crs, affine, point = crop_pair(images / f"{before_key}.jp2", images / f"{after_key}.jp2", polygon)
        write_raster(folder / "before.tif", before, crs, affine)
        write_raster(folder / "after.tif", after, crs, affine)
        props_json = {"windthrow_id": event_id, "storm_id": props["Storm_ID"], "polygon_rank": polygon_index + 1}
        feature = {"type": "Feature", "geometry": mapping(polygon), "properties": props_json}
        (folder / "reference.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}), encoding="utf-8")
        dates = f"{props['Date_1']:%d.%m.%Y} – {props['Date_2']:%d.%m.%Y}"
        case = {"id": scene_id, "name": title, **props_json, "point": point,
                "event_date": props["Date"] if props["Date"] != "-9999" else dates}
        for label, key in [("before", before_key), ("after", after_key)]:
            date = datetime.strptime(key.split("-")[1], "%Y%m%d").date().isoformat()
            case[label] = {"date": date, "asset": key, "url": sources[key]["url"]}
        cases.append(case)
        print(scene_id, after.shape[1:], point, "zero", round((after == 0).all(axis=0).mean(), 3))
    (DATA / "cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, help="Путь к ER_windthrow_dataset.zip")
    parser.add_argument("images", type=Path, help="Папка с файлами .jp2 из data/satellite_sources.json")
    options = parser.parse_args()
    build(options.catalog, options.images)
