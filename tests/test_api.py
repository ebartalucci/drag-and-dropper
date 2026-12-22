"""
d2d.api: every name it promises is there, and is the object the module holds.
"""
import importlib

import pytest

import d2d.api as api


@pytest.mark.parametrize("name", api.__all__)
def test_every_promised_name_resolves_to_the_module_object(name):
    module, attribute = api._EXPORTS[name]
    try:
        expected = getattr(importlib.import_module(module), attribute)
    except ImportError as missing:          # an optional dependency
        pytest.skip(str(missing))
    assert getattr(api, name) is expected


def test_an_unknown_name_says_what_there_is():
    with pytest.raises(AttributeError, match="framework_descriptors"):
        api.no_such_thing


def test_from_import_works():
    from d2d.api import Trajectory, framework_descriptors, parse, rdf  # noqa: F401
