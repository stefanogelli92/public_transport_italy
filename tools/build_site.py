"""Build only the public static site; no model imports, API calls or credentials."""
from pathlib import Path
import argparse
import csv
import json
import math
import shutil
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/output/public_transport_score_grid.csv"

def read_summary(path):
    if not path.exists():
        return {}
    counts = Counter()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"longitude", "latitude", "score", "provincia"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Invalid score CSV schema")
        for r in reader:
            values = [float(r[k]) for k in ("longitude", "latitude", "score")]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("Non-finite score or coordinates")
            if not (-180 <= values[0] <= 180 and -90 <= values[1] <= 90 and r["provincia"].strip()):
                raise ValueError("Invalid coordinates or province")
            counts[r["provincia"]] += 1
    return dict(sorted(counts.items()))

def write_grid_geometry(source, target):
    """Project historical grid centres to their original metric CRS."""
    from pyproj import Transformer
    to_grid = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)
    to_map = Transformer.from_crs("EPSG:32632", "EPSG:4326", always_xy=True)
    with source.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    x, y = to_grid.transform([float(r["longitude"]) for r in rows],
                             [float(r["latitude"]) for r in rows])
    corners = []
    for dx, dy in ((-250, -250), (250, -250), (250, 250), (-250, 250)):
        lon, lat = to_map.transform([v + dx for v in x], [v + dy for v in y])
        corners.append([[round(a, 7), round(b, 7)] for a, b in zip(lat, lon)])
    target.write_text(json.dumps(list(zip(*corners)), separators=(",", ":")), encoding="utf-8")


def build(include_data=False):
    output = ROOT / "site_dist"
    if output.is_symlink():
        raise ValueError("Refusing to overwrite a symlink")
    summary = read_summary(CSV)
    if include_data and not summary:
        raise ValueError("No valid score CSV to publish")
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(ROOT / "web", output)
    for folder in ("texts", "images"):
        (output / "data" / folder).mkdir(parents=True)
    for lang in ("eng", "ita"):
        source = ROOT / "data/texts" / f"{lang}.json"
        data = json.loads(source.read_text(encoding="utf-8-sig"))
        # Preserve source documentation, but correct statements about available provinces
        # and distinguish alternative score formulas from verified historical provenance.
        if lang == "eng":
            data["cap3_text_2"] = "1. Extend coverage to other provinces and validate the methodology before making national comparisons."
            data["cap2_6_text_2"] = "The Python pipeline implements five alternative score formulas, based on travel time, velocity and distance. The historical CSV does not record which formula was used for each province."
            data["cap2_6_text_3"] = "The pipeline can normalise scores within each province. These experimental results must not be interpreted as a validated nationwide ranking."
        else:
            data["cap3_text_2"] = "1. Estendere la copertura ad altre province e validare la metodologia prima di effettuare confronti nazionali."
            data["cap2_6_text_2"] = "La pipeline Python implementa cinque formule alternative basate su tempi, velocità e distanza. Il CSV storico non documenta quale formula sia stata utilizzata per ciascuna provincia."
            data["cap2_6_text_3"] = "La pipeline può normalizzare i punteggi per provincia. I risultati sperimentali non costituiscono una classifica nazionale validata."
        (output / "data/texts" / f"{lang}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    # Exclude the Google Maps illustration until third-party image rights are verified.
    for name in ("idea.png", "grid.png", "two_grid.png", "filter_points.png", "score.png"):
        source = ROOT / "data/images" / name
        if source.is_file():
            shutil.copy2(source, output / "data/images" / name)
    if include_data:
        dest = output / "data/output" / CSV.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CSV, dest)
        geometry_path = dest.with_name("grid_geometry.json")
        write_grid_geometry(CSV, geometry_path)
        geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
        if len(geometry) != sum(summary.values()) or any(
            len(cell) != 4 or any(len(point) != 2 or not all(math.isfinite(v) for v in point)
                                  for point in cell) for cell in geometry
        ):
            raise ValueError("Grid geometry does not match the score CSV")
    (output / "site-config.json").write_text(json.dumps({
        "include_data": include_data, "provinces": summary if include_data else {},
    }), encoding="utf-8")
    (output / ".nojekyll").touch()
    print(f"Built {output}; data included: {include_data}; provinces: {summary if include_data else {}}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-data", action="store_true",
                        help="Use only after verifying data and map publication rights")
    args = parser.parse_args()
    build(args.include_data)
