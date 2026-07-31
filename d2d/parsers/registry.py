"""
The parser registry.

A parser module declares what it can build with the `register` decorator::

    @register(software="cp2k", produces="thermodynamics", patterns=("*.ener",))
    def _thermodynamics_from_ener(files, **options) -> Thermodynamics:
        ...

and, optionally, how a folder belonging to that code is recognised::

    @detector("cp2k")
    def _looks_like_cp2k(files) -> bool:
        ...

Nothing central lists the parsers: `load` imports 'd2d.parsers.<software>' on
demand and the decorators do the rest, so adding a code means adding one file.
"""
from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Callable
import importlib
import pkgutil
import warnings


@dataclass(frozen=True)
class Route:
    """One way of building one data structure for one code."""

    software: str
    produces: str
    patterns: tuple[str, ...]  # file names this route can be built from
    build: Callable

    def matches(self, files: list[Path]) -> bool:
        return any(fnmatch(f.name, p) for p in self.patterns for f in files)


_ROUTES: list[Route] = []
_DETECTORS: dict[str, Callable[[list[Path]], bool]] = {}

# Modules of this package that are machinery rather than a code's parser.
_NOT_PARSERS = {"registry", "base_parser"}


def register(software: str, produces: str, patterns) -> Callable:
    """Declare the decorated function as a builder of `produces`."""

    def decorator(build):
        _ROUTES.append(Route(software, produces, tuple(patterns), build))
        return build

    return decorator


def detector(software: str) -> Callable:
    """Declare the decorated function as the sniffer for `software`."""

    def decorator(recognise):
        _DETECTORS[software] = recognise
        return recognise

    return decorator


def load(software: str) -> None:
    """Import a parser module so that its routes register themselves."""
    name = f"{__package__}.{software}"
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:  # the module exists but one of its imports failed
            raise
        raise LookupError(
            f"unknown software {software!r}; known: {', '.join(known_software())}"
        ) from None


def load_all() -> None:
    """
    Import every parser module, needed before detecting or listing.

    A module that fails to import is reported and skipped: one code being
    broken should not stop the others from being usable.
    """
    for name in known_software():
        try:
            importlib.import_module(f"{__package__}.{name}")
        except Exception as error:
            warnings.warn(f"parser {name!r} could not be imported: {error}")


def known_software() -> list[str]:
    """Every code that has a parser module, whether or not it is imported."""
    package = importlib.import_module(__package__)
    return sorted(
        m.name
        for m in pkgutil.iter_modules(package.__path__)
        if not m.name.startswith("_") and m.name not in _NOT_PARSERS
    )


def produced_by(software: str) -> list[str]:
    """The data structures `software` can build."""
    load(software)
    return sorted({r.produces for r in _ROUTES if r.software == software})


def catalogue() -> dict[str, list[str]]:
    """Everything that can be parsed: {code: [data structures]}."""
    load_all()
    return {
        name: sorted({r.produces for r in _ROUTES if r.software == name})
        for name in known_software()
    }


def resolve(software: str, produces: str, files: list[Path]) -> Route:
    """
    The route that builds `produces` for `software` out of `files`.

    Raises with a message naming the alternatives when there is none, since
    that is the error a user hits most often.
    """
    load(software)
    routes = [r for r in _ROUTES if r.software == software and r.produces == produces]

    if not routes:
        available = produced_by(software)
        raise LookupError(
            f"{software} has no {produces!r} parser; it can build: "
            f"{', '.join(available) if available else '(nothing yet)'}"
        )

    for route in routes:
        if route.matches(files):
            return route

    patterns = sorted({p for r in routes for p in r.patterns})
    raise FileNotFoundError(
        f"none of the given files can provide {produces} for {software}; "
        f"expected one of {', '.join(patterns)}, got "
        f"{', '.join(f.name for f in files[:10]) or '(no files)'}"
    )


def detect(files: list[Path]) -> str:
    """Guess which code wrote `files`."""
    load_all()
    hits = [name for name, recognise in _DETECTORS.items() if recognise(files)]

    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise LookupError(
            "cannot tell which code produced these files; pass software= "
            f"explicitly (known: {', '.join(known_software())})"
        )
    raise LookupError(
        f"these files look like several codes at once ({', '.join(sorted(hits))}); "
        f"pass software= explicitly"
    )


def find(files: list[Path], *patterns: str) -> list[Path]:
    """
    Every file matching the first pattern that matches anything.

    Patterns are tried in order, so a builder can say 'log.lammps, or failing
    that any *.log' by listing them in that order.
    """
    for pattern in patterns:
        hits = [f for f in files if fnmatch(f.name, pattern)]
        if hits:
            return hits
    return []


def pick(files: list[Path], *patterns: str) -> Path | None:
    """
    The one file matching `patterns`, None if there is none.

    Several matches is an error rather than an arbitrary choice: a folder
    holding ten .xvg files does not say which one to plot.
    """
    hits = find(files, *patterns)
    if len(hits) > 1:
        names = ", ".join(f.name for f in hits[:10])
        raise ValueError(
            f"{len(hits)} files match {' or '.join(patterns)} ({names}); "
            f"pass the one you want explicitly"
        )
    return hits[0] if hits else None
