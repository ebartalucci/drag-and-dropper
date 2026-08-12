# VASP band-plotting test

`test_build_bandstructure_figure_*` and `test_plot_bandstructure_accepts_parsed_object`
run against synthetic in-memory data, no VASP output needed. The file-backed
tests additionally exercise the real vasprun.xml parser: drop one into this
folder, or point at one elsewhere:

```bash
VASPRUN_PATH=/path/to/vasprun.xml pytest tests/vasp_bands tests/io -v -s
```

Without either, the file-backed tests are skipped. They save a
`bands.png`/`bands.html` to a temp dir — to actually look at the figure, run
the plotter directly instead:

```bash
# static: matplotlib PNG/PDF/SVG
python -c "from d2d.plotters.bandstructure import plot_bandstructure; \
plot_bandstructure('/path/to/vasprun.xml', output_file='bands.png', backend='static')"

# interactive: zoomable/pannable plotly HTML, opens in browser if output_file is omitted
python -c "from d2d.plotters.bandstructure import plot_bandstructure; \
plot_bandstructure('/path/to/vasprun.xml', output_file='bands.html', backend='interactive')"
```

Colors/line width can be overridden per call, e.g.
`theme={"band_up": "green", "bg": "white"}`, `linewidth=1.2` — see
`DEFAULT_THEME` in `d2d/plotters/bandstructure.py` for all keys.
`viz-interactive` extra (`pip install d2d[viz-interactive]`) is required
for the interactive backend; `kaleido` is only needed if saving the
interactive figure as a static image (png/pdf/svg) instead of `.html`.

## Code-agnostic by design

`plot_bandstructure()` accepts either a path (auto-detects VASP/CP2K/QE via
`d2d.io.load_electronic_structure`, currently only VASP is implemented) or an
already-parsed `ElectronicStructure`/`BandStructure`. See `tests/io/` for the
dispatch-layer tests.

## Caching a parse: the common format

Re-parsing a large `vasprun.xml` every time you want to replot gets slow.
`d2d.writers.common` serializes the parsed `ElectronicStructure` to a single
`*.d2d.json` file, which `d2d.io.load_electronic_structure` (and hence
`plot_bandstructure`) auto-detects and reads directly - no code-specific
parser involved on subsequent loads. You can do this manually:

```python
from d2d.parsers.vasp import read_bands
from d2d.writers.common import write_electronic_structure

es = read_bands("vasprun.xml")
write_electronic_structure(es, "bands.d2d.json")   # parse once
```

```python
from d2d.plotters.bandstructure import plot_bandstructure

plot_bandstructure("bands.d2d.json", output_file="bands.png")   # then just reload
```

...or automatically, with `cache=True`: the first call parses `vasprun.xml`
and writes `vasprun.xml.d2d.json` next to it; every later call with the same
path reads that cache file instead, until `vasprun.xml`'s mtime moves past
the cache's (e.g. after rerunning the calculation into the same file), at
which point it transparently re-parses and refreshes the cache:

```python
plot_bandstructure("raw_data/vasprun.xml", output_file="bands.png", cache=True)
```

See `tests/writers/test_common.py` for round-trip tests and
`tests/io/test_loader.py` for the cache-hit/miss/invalidation tests.

## GUI (e.g. PyQt5) embedding

Use `build_bandstructure_figure(structure, backend=..., theme=...)` instead
of `plot_bandstructure()` — it only builds and returns the figure, it never
calls `show()`/`savefig()`, so it won't block or pop up its own window:

```python
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
fig = build_bandstructure_figure(structure, backend="static", theme=my_theme)
canvas = FigureCanvasQTAgg(fig)   # embed in a QWidget layout

# interactive backend -> embed via a web view instead of a canvas:
fig = build_bandstructure_figure(structure, backend="interactive")
web_view.setHtml(fig.to_html(include_plotlyjs="cdn"))
```

See the `d2d/plotters/bandstructure.py` module docstring for the full
contract (incl. a note on closing old matplotlib figures when rebuilding
repeatedly, e.g. on every theme change in a running GUI).
