# VASP band-plotting test

Drop a `vasprun.xml` into this folder, or point at one elsewhere:

```bash
VASPRUN_PATH=/path/to/vasprun.xml pytest tests/vasp_bands -v -s
```

Without either, the test is skipped. It saves a `bands.png` to a temp dir —
to actually look at the figure, run the plotter directly instead:

```bash
python -c "from d2d.plotters.vasp_plotbands import plot_bandstructure; \
plot_bandstructure('/path/to/vasprun.xml', output_file='bands.png')"
```
