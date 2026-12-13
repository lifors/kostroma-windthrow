"""Измерить совпадение масок SAM 2.1 с опубликованными контурами по одной точке."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from geo import DATA, metrics, open_case, to_geojson
from segment import Segmenter, enhance_contrast


def evaluate(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    cases = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))
    segmenter = Segmenter()
    results = []
    for case in cases:
        before, after, reference = open_case(case)
        x, y = case["point"]
        if not reference[y, x] or not (before.valid[y, x] and after.valid[y, x]):
            raise ValueError(f"{case['id']}: точка должна находиться внутри эталона и на двух доступных снимках.")
        for variant, rgb in [("rgb", after.rgb), ("contrast", enhance_contrast(after.rgb))]:
            embeddings = segmenter.encode(rgb)
            candidates = [mask & after.valid for mask in segmenter.candidates(rgb, embeddings, [(x, y, 1)])]
            scores = [metrics(mask, reference, after.pixel_ha) for mask in candidates]
            stats = scores[0]
            best = max(range(len(scores)), key=lambda index: scores[index]["iou"])
            results.append({"site": case["id"], "windthrow_id": case["windthrow_id"], "variant": variant, "x": x, "y": y,
                            **stats, "best_candidate_iou": scores[best]["iou"], "best_candidate_rank": best + 1})
            if variant == "contrast":
                (output / f"{case['id']}-candidate.geojson").write_bytes(to_geojson(after, candidates[0], case["id"]))
            print(f"{case['id']}  {variant}  IoU {stats['iou']:.1%}  площадь {stats['predicted_ha']:.2f} / {stats['reference_ha']:.2f} га", flush=True)

    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows({key: round(value, 6) if isinstance(value, float) else value for key, value in row.items()} for row in results)
    for variant in ("rgb", "contrast"):
        print(f"{variant}  медиана IoU {median(row['iou'] for row in results if row['variant'] == variant):.1%}  участков {len(cases)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA.parent / "results")
    evaluate(parser.parse_args().output)
