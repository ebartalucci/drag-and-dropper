# VASP DOS/PDOS parsing test

`test_read_dos_total_and_partial` and `test_read_dos_tolerates_column_overflow_marker`
run against a small hand-written vasprun.xml fixture embedded in the test
file - no VASP output needed, and it's the only coverage for the `<partial>`
(projected/PDOS) branch. The real-file test additionally exercises
`d2d.parsers.vasp.read_dos` against actual VASP output: drop a `vasprun.xml`
into this folder, or point at one elsewhere:

```bash
VASPRUN_PATH=/path/to/vasprun.xml pytest tests/vasp_dos -v -s
```

`read_dos()` always populates `DensityOfStates.total`; `.projected` (per-atom,
per-orbital PDOS, keyed like `"Fe1"`/`"O2"`) is only populated when the run
used `LORBIT` in `{10, 11, 12}` - otherwise it's `{}`.

Two VASP quirks this parser works around, found while testing against real
data:

- **Fixed-width column overflow**: large DOS/PDOS values can overflow their
  column into a run of `*` (seen on the `integrated` column, which isn't
  even read). Only the columns actually needed are float-converted, and any
  that do hit an overflow marker become `NaN` instead of raising.
- **Noncollinear (`LNONCOLLINEAR`/`LSORBIT`) runs**: VASP's total DOS then
  carries 4 components along the first axis - total charge DOS, then
  mx/my/mz magnetization-resolved DOS - not spin up/down like the `ISPIN=2`
  case. Use `dos.total[0]` for the plain total DOS there.
