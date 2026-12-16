"""Explicit entry points for the existing Python analysis; never called by Pages."""
import argparse
import os
import json
import shutil
from pathlib import Path
from datetime import datetime

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    stops = sub.add_parser("stops", help="Download stops using Overpass")
    stops.add_argument("--confirm-network", action="store_true", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--province", required=True)
    common.add_argument("--output-resolution", type=float, default=500)
    common.add_argument("--evaluation-resolution", type=float, default=2000)
    acquire = sub.add_parser("acquire", parents=[common], help="Request new travel-time matrix elements")
    acquire.add_argument("--departure", required=True, help="Future ISO datetime including UTC offset")
    acquire.add_argument("--max-elements", type=int, required=True, help="Hard cap on requested matrix elements in this run")
    acquire.add_argument("--routes", type=Path, required=True, help="New or compatible dated route CSV")
    acquire.add_argument("--confirm-api", action="store_true", required=True)
    acquire.add_argument("--evaluation-points", type=int, default=50)
    acquire.add_argument("--max-distance", type=float, default=500)
    score = sub.add_parser("score", parents=[common], help="Calculate score from previously collected routes, offline")
    score.add_argument("--routes", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--formula", choices=["TIME","VELOCITY","DISTANCE_WEIGHT_VELOCITY","TIME_DISTANCE","HARMONIC_TIME"], required=True)
    score.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.command == "acquire":
        try:
            departure = datetime.fromisoformat(args.departure)
            if departure.tzinfo is None or departure <= datetime.now(departure.tzinfo):
                raise ValueError()
        except ValueError:
            parser.error("--departure must be a future ISO datetime with explicit UTC offset")
        if args.max_elements <= 0 or args.evaluation_points <= 0 or args.max_distance <= 0:
            parser.error("Budget, evaluation points and maximum distance must be positive")
        key = os.getenv("GOOGLE_MAPS_API_KEY")
        if not key:
            try:
                from src.secret import GOOGLE_API
                key = GOOGLE_API
            except ImportError:
                parser.error("Set GOOGLE_MAPS_API_KEY or provide local src/secret.py")
        if not key:
            parser.error("Missing API key")
        metadata = {"departure": departure.isoformat(), "province": args.province,
                    "output_resolution": args.output_resolution,
                    "evaluation_resolution": args.evaluation_resolution,
                    "evaluation_points": args.evaluation_points, "max_distance": args.max_distance}
        sidecar = args.routes.with_suffix(args.routes.suffix + ".json")
        if args.routes.exists() and not sidecar.exists():
            parser.error("Legacy route file has no acquisition metadata. Use a new dated CSV to avoid mixing datasets.")
        if sidecar.exists() and json.loads(sidecar.read_text(encoding="utf-8")) != metadata:
            parser.error("Route cache metadata differs. Use a separate CSV.")
    if args.command != "stops" and (args.output_resolution <= 0 or args.evaluation_resolution < args.output_resolution):
        parser.error("Require 0 < output resolution <= evaluation resolution")
    from src.analysis import PublicTransportAnalysis, ScoreFormula
    import src.config as cfg
    if args.command == "stops":
        if cfg.public_stop_path.exists():
            backup = cfg.public_stop_path.with_suffix(".parquet.bak")
            if not backup.exists():
                shutil.copy2(cfg.public_stop_path, backup)
        PublicTransportAnalysis.download_public_transport_stops()
    elif args.command == "acquire":
        args.routes.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        analysis = PublicTransportAnalysis(max_api_elements=args.max_elements)
        analysis.process_province(args.province, args.output_resolution, args.evaluation_resolution,
            api_key=key, max_distance=args.max_distance, evaluation_n_points=args.evaluation_points,
            output_file=str(args.routes), departure_time=departure)
        print(f"Requested matrix elements: {analysis.n_api_call}/{args.max_elements}. Check cache completeness before scoring.")
    else:
        if not args.routes.is_file():
            parser.error("Route CSV does not exist")
        if args.routes.resolve() == args.output.resolve():
            parser.error("Input route CSV and output score CSV must differ")
        if args.output.exists():
            backup = args.output.with_name(args.output.name + "." + datetime.now().strftime("%Y%m%d_%H%M%S") + ".bak")
            shutil.copy2(args.output, backup)
        analysis = PublicTransportAnalysis()
        analysis.score_formula = ScoreFormula[args.formula]
        analysis.create_output_provincia(args.province, args.output_resolution,
            args.evaluation_resolution, routes_path=str(args.routes),
            plot_path="default" if args.plot else None, score_path=args.output)
        print(f"Score saved to {args.output}")

if __name__ == "__main__":
    main()
