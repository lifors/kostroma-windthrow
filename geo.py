"""Чтение геопривязанных снимков, оценка масок и экспорт в ГИС."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.features import rasterize, shapes
from rasterio.io import MemoryFile
from rasterio.warp import transform, transform_geom


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
WGS84 = CRS.from_epsg(4326)
MAX_SIZE = 1024


@dataclass(frozen=True)
class Scene:
    rgb: np.ndarray
    valid: np.ndarray
    crs: CRS
    affine: Affine

    @property
    def pixel_ha(self) -> float:
        unit_in_meters = self.crs.linear_units_factor[1]
        return abs(self.affine.determinant) * unit_in_meters**2 / 10_000

    def location(self, x: int, y: int) -> tuple[float, float]:
        px, py = self.affine * (x + 0.5, y + 0.5)
        lon, lat = transform(self.crs, WGS84, [px], [py])
        return lat[0], lon[0]


def open_scene(payload: bytes) -> Scene:
    with MemoryFile(payload) as memory, memory.open() as raster:
        if raster.driver != "GTiff" or raster.count != 3 or set(raster.dtypes) != {"uint8"}:
            raise ValueError("Нужен GeoTIFF с тремя каналами RGB и типом uint8.")
        if raster.crs is None or not raster.crs.is_projected or raster.transform.is_identity:
            raise ValueError("Укажите проекцию и геопривязку GeoTIFF. Для Костромской области подходит UTM.")
        if not (32 <= raster.width <= MAX_SIZE and 32 <= raster.height <= MAX_SIZE):
            raise ValueError(f"Ширина и высота снимка должны быть от 32 до {MAX_SIZE} пикселей.")
        if not np.isfinite(raster.transform.determinant) or raster.transform.determinant == 0:
            raise ValueError("Площадь пикселя по геопривязке должна быть конечной и положительной.")
        valid = np.all(raster.read_masks() > 0, axis=0)
        if not valid.any():
            raise ValueError("На снимке нет пикселей с данными.")
        rgb = np.ascontiguousarray(raster.read().transpose(1, 2, 0))
        return Scene(rgb, valid, raster.crs, raster.transform)


def open_case(case: dict) -> tuple[Scene, Scene, np.ndarray]:
    directory = DATA / case["id"]
    before = open_scene((directory / "before.tif").read_bytes())
    after = open_scene((directory / "after.tif").read_bytes())
    if (before.rgb.shape, before.crs, before.affine) != (after.rgb.shape, after.crs, after.affine):
        raise ValueError("Снимки события должны совпадать по размеру, проекции и сетке.")

    reference = json.loads((directory / "reference.geojson").read_text(encoding="utf-8"))
    geometry = [transform_geom(WGS84, after.crs, feature["geometry"]) for feature in reference["features"]]
    mask = rasterize(geometry, out_shape=after.valid.shape, transform=after.affine).astype(bool)
    return before, after, mask & after.valid


def metrics(prediction: np.ndarray, reference: np.ndarray, pixel_ha: float) -> dict:
    matched = np.count_nonzero(prediction & reference)
    found = np.count_nonzero(prediction)
    expected = np.count_nonzero(reference)
    return {
        "iou": matched / (found + expected - matched) if found or expected else None,
        "precision": matched / found if found else None,
        "recall": matched / expected if expected else None,
        "predicted_ha": found * pixel_ha,
        "reference_ha": expected * pixel_ha,
        "area_error_ha": (found - expected) * pixel_ha,
    }


def to_geojson(scene: Scene, mask: np.ndarray, case_id: str) -> bytes:
    features = []
    for geometry, _ in shapes(mask.astype("uint8"), mask=mask, transform=scene.affine):
        features.append({
            "type": "Feature", "geometry": transform_geom(scene.crs, WGS84, geometry),
            "properties": {"site": case_id, "type": "candidate_windthrow", "method": "SAM 2.1 Hiera Tiny"},
        })
    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False).encode("utf-8")
