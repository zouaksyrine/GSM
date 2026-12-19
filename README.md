# GSM < 30% dashboard pipeline
Run in order (Python 3, numpy, pandas, scikit-learn):
1. python ingest.py "<folder Rapports Signal GSM>" events.npz   # parses both CSV formats (comma and semicolon/BOM)
2. python features.py      # distance, min speed, mobility class, data-quality flags, zones, hex ids (32/8/2/0.5 km)
3. python aggregates.py    # map layers, zones, 10-min history, mobility histograms, top-5 priority
4. python anomalies.py     # rule checks, surge detection, hourly spikes/blackouts, Isolation Forest
5. python predict.py       # HistGradientBoosting Poisson models, backtest Feb-Mar 2024, forecast grid
Paths are set near the top of each script (/home/claude/work and /home/claude/out/data); edit them for your machine.
The dashboard is index.html + data/*.json; serve the folder with any static server (python -m http.server).

### Street map

The overview uses bundled Leaflet 1.9.4 and standard OpenStreetMap tiles.
No API key or billing account is needed. Internet access is required for
street detail. Select **Local map** for the bundled outline. The dashboard
also switches to it if the initial tiles cannot load.

Use the public tiles for normal interactive viewing only. Follow the
[OSM tile policy](https://operations.osmfoundation.org/policies/tiles/).
For heavy traffic use a dedicated provider or self-hosted tiles.

**Smooth heat** blends colors for display. Black dots mark centers of cells
with at least 30 alerts. Turn smoothing off for exact hexagons.
Empty areas do not imply good service.
