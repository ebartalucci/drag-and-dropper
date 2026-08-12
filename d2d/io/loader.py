"""
Code-agnostic loading: detects which compchem code (or d2d's own common
serialized format) produced a calculation directory/file and dispatches to
the matching reader, returning a plain d2d.core.electronic.ElectronicStructure.
This is the only place that needs to know the mapping from "code name" ->
reader module; everything downstream (analysers, plotters) works from the
returned dataclass and never needs to know where it came from.
"""
from __future__ import annotations

from pathlib import Path

from d2d.core.electronic import ElectronicStructure

# code name -> module exposing read_bands(path) -> ElectronicStructure,
# imported lazily so that e.g. a cp2k-only environment doesn't need the vasp
# parser's dependencies (and vice versa). "common" is d2d's own serialized
# format (see d2d.writers.common), not a compchem code, but it plugs into
# the exact same dispatch since it exposes the same read_bands() contract.
_READER_MODULES = {
    "vasp": "d2d.parsers.vasp",
    "cp2k": "d2d.parsers.cp2k",
    "qe": "d2d.parsers.qe",
    "lammps": "d2d.parsers.lammps",
    "common": "d2d.writers.common",
}

# filename markers used for auto-detection when `code` isn't given explicitly.
_DETECTION_MARKERS = {
    "vasprun.xml": "vasp",
    "PROCAR": "vasp",
    "OUTCAR": "vasp",
}
_DETECTION_SUFFIX = ".d2d.json"  # written by d2d.writers.common.write_electronic_structure


def detect_code(path: str | Path) -> str:
    """
    Guess which code produced the calculation at `path` (file or directory)
    from characteristic file names - including d2d's own ".d2d.json" common
    format. Raises ValueError if nothing could be determined - callers should
    then pass `code=` explicitly.
    """
    path = Path(path)
    candidates = [path] if path.is_file() else list(path.iterdir()) if path.is_dir() else []

    for candidate in candidates:
        if candidate.name.endswith(_DETECTION_SUFFIX):
            return "common"
        code = _DETECTION_MARKERS.get(candidate.name)
        if code:
            return code

    raise ValueError(
        f"Could not detect which code produced '{path}'. "
        f"Pass code=... explicitly (one of {sorted(_READER_MODULES)})."
    )


def _cache_path_for(path: Path) -> Path:
    if path.is_dir():
        return path / "electronic_structure.d2d.json"
    return path.with_name(path.name + _DETECTION_SUFFIX)


def load_electronic_structure(path: str | Path, code: str | None = None,
                               cache: bool = False) -> ElectronicStructure:
    """
    Load a calculation's band structure into a code-agnostic ElectronicStructure.

    Parameters
    ----------
    path  : str or Path - calculation directory, or the output/`.d2d.json` file itself
    code  : str or None - one of "vasp", "cp2k", "qe", "lammps", "common"; auto-detected
            from `path` when omitted.
    cache : bool - if True, cache the parsed result next to `path` as a `.d2d.json`
            file (see d2d.writers.common) and reuse it on later calls instead of
            re-parsing. No-op when `path`/`code` already point at a `.d2d.json`
            file. When `path` is a directory, the cache is trusted once written -
            if you rerun a calculation into the same folder, delete the
            `.d2d.json` (or pass cache=False once) to force a refresh; when
            `path` is a file, a newer mtime on `path` than the cache
            automatically invalidates it.
    """
    path = Path(path)
    code = code or detect_code(path)

    if cache and code != "common":
        cache_path = _cache_path_for(path)
        cache_is_fresh = cache_path.exists() and (
            path.is_dir() or cache_path.stat().st_mtime >= path.stat().st_mtime
        )
        if cache_is_fresh:
            print(f"  Loaded from cache -> {cache_path}")
            return load_electronic_structure(cache_path, code="common")

        structure = load_electronic_structure(path, code=code)
        from d2d.writers.common import write_electronic_structure
        write_electronic_structure(structure, cache_path)
        print(f"  Cached parse -> {cache_path}")
        return structure

    module_path = _READER_MODULES.get(code)
    if module_path is None:
        raise ValueError(f"Unknown code {code!r}; expected one of {sorted(_READER_MODULES)}")

    import importlib
    module = importlib.import_module(module_path)

    read_bands = getattr(module, "read_bands", None)
    if read_bands is None:
        raise NotImplementedError(
            f"{module_path} does not implement read_bands() yet - "
            "only 'vasp' and 'common' are currently supported."
        )

    return read_bands(path)
