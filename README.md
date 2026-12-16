# Public Transport Italy

An independent applied data science project exploring how public transport accessibility can be measured at a fine geographical resolution.

The goal is to develop a quantitative methodology that can be extended to different Italian provinces, while balancing geographical detail and computational cost.

## Project overview

The analytical pipeline uses a fine grid for origins and a coarser grid for candidate destinations. It filters locations by proximity to public transport stops, clusters destinations to reduce the number of travel-time queries, and calculates alternative accessibility scores based on travel time, distance and speed.

The historical pilot is experimental. The score definitions and normalisation require further validation before making comparisons across provinces. Results are not a live journey planner or a validated national ranking.

## Repository structure

| Path | Purpose |
| --- | --- |
| `src/analysis.py` | Geospatial processing, clustering, travel-time acquisition and scoring |
| `src/config.py` | Pipeline configuration and paths |
| `src/plot_app_images.py` | Methodology illustrations |
| `tools/run_analysis.py` | Command-line interface for analytical workflows |
| `tools/build_site.py` | Static website build |
| `web/` | Bilingual website source |
| `data/texts/`, `data/images/` | Methodology content and illustrations |
| `.github/workflows/` | GitHub Pages deployment |

## Run the website locally

The static website does not require Google Maps credentials or Python analytical dependencies.

```sh
python tools/build_site.py
python -m http.server 8000 --directory site_dist
```

Open <http://localhost:8000>.

By default, the build publishes the methodology without historical score data. The optional `--include-data` flag requires a valid score CSV in `data/output/public_transport_score_grid.csv` and appropriate rights to publish the underlying derived results.

## Analytical pipeline

Install the analytical dependencies in a dedicated Python environment:

```sh
python -m pip install -r requirements-analysis.txt
python -m tools.run_analysis --help
```

The pipeline exposes separate commands for acquiring stops, acquiring travel-time data, and calculating scores from cached routes:

```sh
python -m tools.run_analysis stops --help
python -m tools.run_analysis acquire --help
python -m tools.run_analysis score --help
```

The analysis requires local geographical input data (see `src/config.py`), including province geometries and public transport stops. Travel-time acquisition requires a valid Google Maps API key provided through the `GOOGLE_MAPS_API_KEY` environment variable or an untracked local `src/secret.py`. Acquisition may incur charges; set a request budget and confirm the applicable API terms before running it.

Raw data, cached API responses, logs, credentials and generated build output are intentionally excluded from version control. The original acquisition and scoring methods are retained independently of the website.

## Data sources and limitations

The project uses OpenStreetMap/Overpass and historical results derived from Google Maps APIs. Data and images remain subject to the applicable provider terms and attribution requirements. Only publish datasets and illustrations for which redistribution is permitted.

Further work includes validating the accessibility metric, documenting the provenance of historical scores, improving reproducibility and expanding geographical coverage.

## Author

Stefano Gelli
