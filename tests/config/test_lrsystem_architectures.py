from pathlib import Path

import pytest

from lir.config import ConfigValue, YamlParseError
from lir.config.lrsystem_architectures import parse_lrsystem
from lir.lrsystems import BinaryLRSystem


def _binary_lrsystem_config(key: str) -> ConfigValue:
    return ConfigValue.wrap(
        ['lrsystem'],
        {'architecture': 'binary_lrsystem', key: {'steps': {'prep': 'identity'}}},
    )


def test_binary_lrsystem_pipeline_key():
    lrsystem = parse_lrsystem(_binary_lrsystem_config('pipeline'), Path()).lrsystem
    assert isinstance(lrsystem, BinaryLRSystem)


def test_binary_lrsystem_modules_key_is_deprecated():
    with pytest.warns(DeprecationWarning, match='`modules` is deprecated'):
        lrsystem = parse_lrsystem(_binary_lrsystem_config('modules'), Path()).lrsystem
    assert isinstance(lrsystem, BinaryLRSystem)


def test_binary_lrsystem_rejects_pipeline_and_modules():
    config = ConfigValue.wrap(
        ['lrsystem'],
        {
            'architecture': 'binary_lrsystem',
            'pipeline': {'steps': {'prep': 'identity'}},
            'modules': {'steps': {'prep': 'identity'}},
        },
    )
    with pytest.raises(YamlParseError, match='mutually exclusive'):
        parse_lrsystem(config, Path())
