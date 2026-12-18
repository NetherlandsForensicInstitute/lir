from pathlib import Path
from typing import Any

import pytest

from lir.config.base import ConfigValue, YamlParseError
from lir.config.experiment_strategies import parse_experiment_strategy
from lir.experiments.predefined_experiment import PredefinedExperiment, parse_grid_experiment


# Minimal baseline configurations. These are not materialized by these tests, so their
# contents are not validated, but the hyperparameter paths must exist for substitution.
LRSYSTEM: dict[str, Any] = {
    'architecture': 'specific_source',
    'modules': {
        'steps': {
            'clf': 'logistic_regression',
            'to_llr': 'probabilities_to_logodds',
        },
    },
}
DATA: dict[str, Any] = {
    'setup': 'splits',
    'provider': {'head': 10},
}

LRSYSTEM_PARAMETERS: list[dict[str, Any]] = [
    {
        'name': 'clf',
        'path': 'modules.steps.clf',
        'options': ['logit', 'svm'],
    },
    {
        'name': 'to_llr',
        'path': 'modules.steps.to_llr',
        'options': ['logodds', 'kde'],
    },
]

DATA_PARAMETERS: list[dict[str, Any]] = [
    {
        'name': 'head',
        'path': 'provider.head',
        'options': ['small', 'large'],
    },
]


def _grid_config(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        'lrsystem': dict(LRSYSTEM),
        'lrsystem_parameters': [dict(parameter) for parameter in LRSYSTEM_PARAMETERS],
        'data': dict(DATA),
        'data_parameters': [dict(parameter) for parameter in DATA_PARAMETERS],
    }
    config.update(overrides)
    return config


def _parse_grid(config: dict[str, Any], tmp_path: Path) -> PredefinedExperiment:
    return parse_grid_experiment.parse(ConfigValue.wrap(['experiments', '0'], config), tmp_path)


def _option_names(configs: list) -> list[tuple[str, ...]]:
    return [tuple(option.name for option in config.params.values()) for config in configs]


def test_includes_all_combinations(tmp_path):
    experiment = _parse_grid(_grid_config(), tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [
        ('logit', 'logodds'),
        ('logit', 'kde'),
        ('svm', 'logodds'),
        ('svm', 'kde'),
    ]
    assert _option_names(experiment._data_configs) == [('small',), ('large',)]


def test_exclude_rule(tmp_path):
    config = _grid_config(
        lrsystem_parameter_rules=[{'options': ['svm', '*'], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [('logit', 'logodds'), ('logit', 'kde')]


def test_numeric_rule_options(tmp_path):
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'type': 'float', 'low': 0, 'high': 1, 'step': 0.5}],
        lrsystem_parameter_rules=[{'options': [0.5], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [('0.0',), ('1.0',)]


def test_numeric_rule_options_match_generated_option_names(tmp_path):
    # floating-point option names are generated with `str()`, so the name of 0.3 is not necessarily `0.3`
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'type': 'float', 'low': 0, 'high': 0.6, 'step': 0.1}],
        lrsystem_parameter_rules=[{'options': [0.3], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [
        ('0.0',),
        ('0.1',),
        ('0.2',),
        ('0.4',),
        ('0.5',),
    ]

    # an integer matches a floating-point option with the same value
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'type': 'float', 'low': 100.0, 'high': 200.0, 'step': 100}],
        lrsystem_parameter_rules=[{'options': [100], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [('200.0',)]


def test_boolean_rule_options(tmp_path):
    # options declared as YAML booleans are named `True` and `False`; the rule can use the boolean directly
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': [True, False]}],
        lrsystem_parameter_rules=[{'options': [True], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [('False',)]

    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': [True, False]}],
        lrsystem_parameter_rules=[{'options': [False], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [('True',)]


def test_boolean_rule_option_is_distinct_from_string_option(tmp_path):
    # a quoted string is the name of a string option, not a boolean option
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': [True, 'true']}],
        lrsystem_parameter_rules=[{'options': ['true'], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [('True',)]


def test_rule_options_name_complex_options(tmp_path):
    # a complex option is referred to by its `option_name`, or by the name generated from its position
    config = _grid_config(
        lrsystem_parameters=[
            {
                'path': 'modules.steps.clf',
                'options': [
                    {'method': 'kde', 'bandwidth': 'silverman'},
                    'logit',
                    {'option_name': 'named', 'value': {'method': 'svm'}},
                ],
            }
        ],
        lrsystem_parameter_rules=[
            {'options': ['option0'], 'action': False},
            {'options': ['named'], 'action': False},
        ],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [('logit',)]


def test_numeric_rule_options_prefer_exact_match(tmp_path):
    # at this magnitude, the floating-point tolerance spans the neighbouring option
    config = _grid_config(
        lrsystem_parameters=[
            {'path': 'modules.steps.clf', 'type': 'float', 'low': 1_000_000_000.0, 'high': 1_000_000_002.0, 'step': 1.0}
        ],
        lrsystem_parameter_rules=[{'options': [1_000_000_000], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [('1000000001.0',), ('1000000002.0',)]


def test_ambiguous_numeric_rule_option(tmp_path):
    config = _grid_config(
        lrsystem_parameters=[
            {'path': 'modules.steps.clf', 'type': 'float', 'low': 1_000_000_000.0, 'high': 1_000_000_002.0, 'step': 1.0}
        ],
        lrsystem_parameter_rules=[{'options': [1_000_000_000.5], 'action': False}],
    )
    with pytest.raises(
        YamlParseError, match=r'ambiguous option: 1000000000.5; matches parameter modules\.steps\.clf options'
    ):
        _parse_grid(config, tmp_path)


def test_small_numeric_rule_option_does_not_match_another_small_option(tmp_path):
    # the tolerance is relative, so a rule naming the nonexistent option 0 must not match the option named 1e-13
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['1e-13', 'x']}],
        lrsystem_parameter_rules=[{'options': [0], 'action': False}],
    )
    with pytest.raises(YamlParseError, match=r'unrecognized option: 0; available options for parameter'):
        _parse_grid(config, tmp_path)


def test_ambiguous_exact_numeric_rule_option(tmp_path):
    # both option names are numerically equal to the rule option, so the rule is rejected as ambiguous
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['1e0', 1.0]}],
        lrsystem_parameter_rules=[{'options': [1], 'action': False}],
    )
    with pytest.raises(
        YamlParseError, match=r'ambiguous option: 1; matches parameter modules\.steps\.clf options: 1e0, 1\.0'
    ):
        _parse_grid(config, tmp_path)


def test_multiple_exact_numeric_rule_options_are_ambiguous(tmp_path):
    # both options are numerically equal to the rule option, but only one is also within the tolerance
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['1', '1.0']}],
        lrsystem_parameter_rules=[{'options': ['01'], 'action': False}],
    )
    with pytest.raises(
        YamlParseError, match=r'ambiguous option: 01; matches parameter modules\.steps\.clf options: 1, 1\.0'
    ):
        _parse_grid(config, tmp_path)


def test_huge_integer_rule_option_does_not_overflow(tmp_path):
    # both values are integral, so they are compared exactly and the huge integer never becomes a float
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': [10**400]}],
        lrsystem_parameter_rules=[{'options': [1.0], 'action': False}],
    )
    with pytest.raises(YamlParseError, match=r'unrecognized option: 1\.0'):
        _parse_grid(config, tmp_path)

    # converting the huge integer to float raises OverflowError, which must not escape as such
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': [1.5]}],
        lrsystem_parameter_rules=[{'options': [10**400], 'action': False}],
    )
    with pytest.raises(
        YamlParseError,
        match=r'unrecognized option: 1[0]+; available options for parameter modules\.steps\.clf: 1\.5',
    ):
        _parse_grid(config, tmp_path)


def test_non_finite_numeric_option_names_are_not_numeric(tmp_path):
    # 1e400 and 2e400 both convert to floating-point infinity; they are not the same number
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['1e400']}],
        lrsystem_parameter_rules=[{'options': ['2e400'], 'action': False}],
    )
    with pytest.raises(YamlParseError, match=r'unrecognized option: 2e400'):
        _parse_grid(config, tmp_path)


def test_underflowing_numeric_option_names_are_not_numeric(tmp_path):
    # a nonzero value that underflows to zero must not match the option named 0
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['0']}],
        lrsystem_parameter_rules=[{'options': ['1e-400'], 'action': False}],
    )
    with pytest.raises(YamlParseError, match=r'unrecognized option: 1e-400'):
        _parse_grid(config, tmp_path)


def test_subnormal_numeric_option_names_are_not_numeric(tmp_path):
    # distinct subnormal values are represented by the same float
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['5e-324']}],
        lrsystem_parameter_rules=[{'options': ['4e-324'], 'action': False}],
    )
    with pytest.raises(YamlParseError, match=r'unrecognized option: 4e-324'):
        _parse_grid(config, tmp_path)


def test_long_integer_rule_option_is_not_numeric(tmp_path):
    # Python's integer string conversion limit must not escape as a ValueError
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['2' * 4301, 'x']}],
        lrsystem_parameter_rules=[{'options': ['1' * 4301], 'action': False}],
    )
    with pytest.raises(YamlParseError, match=r'unrecognized option: 1+'):
        _parse_grid(config, tmp_path)


def test_out_of_range_exponent_is_not_numeric(tmp_path):
    # Decimal refuses an exponent above 10**18 - 1, even for a zero value
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['0e999999999999999999999999']}],
        lrsystem_parameter_rules=[{'options': [0], 'action': False}],
    )
    with pytest.raises(YamlParseError, match=r'unrecognized option: 0; available options for parameter'):
        _parse_grid(config, tmp_path)

    # the rule option can carry an out-of-range exponent as well
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['0']}],
        lrsystem_parameter_rules=[{'options': ['0e999999999999999999999999'], 'action': False}],
    )
    with pytest.raises(YamlParseError, match=r'unrecognized option: 0e999999999999999999999999'):
        _parse_grid(config, tmp_path)


def test_non_decimal_option_names_are_not_numeric(tmp_path):
    # numeric matching uses decimal notation only; `float()` would also accept `1_000`
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['1_000', 'x']}],
        lrsystem_parameter_rules=[{'options': [1000], 'action': False}],
    )
    with pytest.raises(
        YamlParseError,
        match=r'unrecognized option: 1000; available options for parameter modules\.steps\.clf: 1_000, x',
    ):
        _parse_grid(config, tmp_path)


def test_non_ascii_digit_option_names_are_not_numeric(tmp_path):
    # `\d` also matches the Arabic-Indic digits, which are not decimal notation in this context
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['\u0661\u0662\u0663']}],
        lrsystem_parameter_rules=[{'options': [123], 'action': False}],
    )
    with pytest.raises(YamlParseError, match=r'unrecognized option: 123'):
        _parse_grid(config, tmp_path)


def test_large_integer_rule_options_are_compared_exactly(tmp_path):
    # both values have the same floating-point representation, but they are different integers
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': [2**53 + 1]}],
        lrsystem_parameter_rules=[{'options': [2**53], 'action': False}],
    )
    with pytest.raises(
        YamlParseError,
        match=r'unrecognized option: 9007199254740992; available options for parameter modules\.steps\.clf: '
        r'9007199254740993',
    ):
        _parse_grid(config, tmp_path)


def test_large_integer_rule_option_does_not_match_integral_float(tmp_path):
    # the tolerance must not conflate integer-valued options above 2**53
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['9007199254740992.0']}],
        lrsystem_parameter_rules=[{'options': [9007199254740993], 'action': False}],
    )
    with pytest.raises(
        YamlParseError,
        match=r'unrecognized option: 9007199254740993; available options for parameter modules\.steps\.clf: '
        r'9007199254740992\.0',
    ):
        _parse_grid(config, tmp_path)


def test_fractional_decimal_option_name_matches_within_tolerance(tmp_path):
    # the option name rounds to an integer when parsed as a float, but its decimals have a fractional part
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['1.0000000000000001', 'x']}],
        lrsystem_parameter_rules=[{'options': [1], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [('x',)]


def test_large_integral_float_option_matches_its_exact_integer(tmp_path):
    # a decimal option name above 2**53 must still match its exact integer value
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['9007199254740993.0', 'x']}],
        lrsystem_parameter_rules=[{'options': [9007199254740993], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [('x',)]

    # a rule option one below the option name must not select it
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['9007199254740993.0']}],
        lrsystem_parameter_rules=[{'options': [9007199254740992], 'action': False}],
    )
    with pytest.raises(YamlParseError, match=r'unrecognized option: 9007199254740992'):
        _parse_grid(config, tmp_path)


def test_exact_option_name_is_preferred_over_numeric_match(tmp_path):
    # both options are numerically equal to the rule option; the exactly named option wins
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': ['1', '1.0']}],
        lrsystem_parameter_rules=[{'options': [1], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [('1.0',)]


def test_ambiguous_duplicate_option_name(tmp_path):
    # two options may share a name; a rule cannot tell them apart
    config = _grid_config(
        lrsystem_parameters=[
            {
                'path': 'modules.steps.clf',
                'options': [
                    {'option_name': 'duplicate', 'value': 'logit'},
                    {'option_name': 'duplicate', 'value': 'svm'},
                ],
            }
        ],
        lrsystem_parameter_rules=[{'options': ['duplicate'], 'action': False}],
    )
    with pytest.raises(
        YamlParseError,
        match=r'ambiguous option: duplicate; parameter modules\.steps\.clf has multiple options with this name',
    ):
        _parse_grid(config, tmp_path)


def test_null_rules_mean_no_rules(tmp_path):
    # an optional field may be left empty with an explicit null
    config = _grid_config(lrsystem_parameter_rules=None, data_parameter_rules=None)
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [
        ('logit', 'logodds'),
        ('logit', 'kde'),
        ('svm', 'logodds'),
        ('svm', 'kde'),
    ]
    assert _option_names(experiment._data_configs) == [('small',), ('large',)]


def test_exclude_rule_data_parameters(tmp_path):
    config = _grid_config(
        data_parameter_rules=[{'options': ['small'], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._data_configs) == [('large',)]


def test_last_rule_takes_precedence(tmp_path):
    # an earlier exclude is overridden by a later include
    config = _grid_config(
        lrsystem_parameter_rules=[
            {'options': ['logit', '*'], 'action': False},
            {'options': ['logit', 'logodds'], 'action': True},
        ],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [
        ('logit', 'logodds'),
        ('svm', 'logodds'),
        ('svm', 'kde'),
    ]

    # a later exclude overrides the default include
    config = _grid_config(
        lrsystem_parameter_rules=[
            {'options': ['logit', 'logodds'], 'action': True},
            {'options': ['logit', 'logodds'], 'action': False},
        ],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [
        ('logit', 'kde'),
        ('svm', 'logodds'),
        ('svm', 'kde'),
    ]


def test_include_only_matching_combinations(tmp_path):
    # exclude everything, then include one specific combination
    config = _grid_config(
        lrsystem_parameter_rules=[
            {'options': ['*', '*'], 'action': False},
            {'options': ['svm', 'kde'], 'action': True},
        ],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._lrsystem_configs) == [('svm', 'kde')]


def test_rules_do_not_affect_the_other_parameters(tmp_path):
    config = _grid_config(
        lrsystem_parameter_rules=[{'options': ['svm', '*'], 'action': False}],
    )
    experiment = _parse_grid(config, tmp_path)
    assert _option_names(experiment._data_configs) == [('small',), ('large',)]


def test_grid_strategy_with_rules_via_registry(tmp_path):
    # parse the full experiment strategy, as done for a YAML configuration file
    config = _grid_config(
        strategy='grid',
        lrsystem_parameter_rules=[{'options': ['svm', '*'], 'action': False}],
        data_parameter_rules=[{'options': ['small'], 'action': False}],
    )
    experiment = parse_experiment_strategy(ConfigValue.wrap(['experiments', '0'], config), tmp_path)
    assert isinstance(experiment, PredefinedExperiment)
    assert _option_names(experiment._lrsystem_configs) == [('logit', 'logodds'), ('logit', 'kde')]
    assert _option_names(experiment._data_configs) == [('large',)]


@pytest.mark.parametrize(
    'rules,match',
    [
        pytest.param(
            [{'options': ['logit', 'logodds'], 'action': 'skip'}],
            r'illegal value for field `action`: expected type: <class .bool.>; found: <class .str.>',
            id='invalid-action',
        ),
        pytest.param(
            [{'action': False}],
            r'missing field: `options`',
            id='missing-options',
        ),
        pytest.param(
            [{'options': 'logit', 'action': False}],
            r"illegal value for field `options`: expected type: <class 'list'>; found: <class 'str'>",
            id='options-not-a-list',
        ),
        pytest.param(
            [{'options': ['logit', 'logodds']}],
            r'missing field: `action`',
            id='missing-action',
        ),
        pytest.param(
            [{'options': ['logit', 'logodds'], 'action': False, 'comment': 'unused'}],
            r'unrecognized argument: comment',
            id='unexpected-field',
        ),
        pytest.param(
            [{'options': ['logit', ['logodds']], 'action': False}],
            r'option at index 1 must be an option name or the wildcard `\*`; a complex option is referred to by its '
            r'name \(for example `option0`\); found: \[\'logodds\'\]',
            id='non-scalar-option',
        ),
        pytest.param(
            [{'options': ['logit'], 'action': False}],
            r'rule lists 1 option, but lrsystem_parameters defines 2 parameters: clf, to_llr',
            id='too-few-options',
        ),
        pytest.param(
            [{'options': ['logit', 'logodds', 'extra'], 'action': False}],
            r'rule lists 3 options, but lrsystem_parameters defines 2 parameters: clf, to_llr',
            id='too-many-options',
        ),
        pytest.param(
            [{'options': ['nonexistent', '*'], 'action': False}],
            r'unrecognized option: nonexistent; available options for parameter clf: logit, svm',
            id='unknown-option',
        ),
        pytest.param(
            [{'options': ['*', '*'], 'action': False}],
            r'the grid experiment has no runs: the lrsystem parameter rules exclude every combination',
            id='all-excluded',
        ),
    ],
)
def test_invalid_rules(tmp_path, rules: list[dict[str, Any]], match: str):
    config = _grid_config(lrsystem_parameter_rules=rules)
    with pytest.raises(YamlParseError, match=match):
        _parse_grid(config, tmp_path)


def test_grid_without_parameter_options_has_no_runs(tmp_path):
    # an empty option list is a configuration error, even when no parameter rules are configured
    config = _grid_config(lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': []}])
    with pytest.raises(
        YamlParseError,
        match=r'^experiments\.0: the grid experiment has no runs: the lrsystem parameters define no options: '
        r'modules\.steps\.clf$',
    ):
        _parse_grid(config, tmp_path)


def test_grid_without_data_parameter_options_has_no_runs(tmp_path):
    # the error identifies the parameter group that has no options
    config = _grid_config(data_parameters=[{'path': 'provider.head', 'options': []}])
    with pytest.raises(
        YamlParseError,
        match=r'^experiments\.0: the grid experiment has no runs: the data parameters define no options: '
        r'provider\.head$',
    ):
        _parse_grid(config, tmp_path)


def test_data_parameter_rules_exclude_all_combinations(tmp_path):
    # the error identifies the data parameter group for a rule set that leaves no runs
    config = _grid_config(data_parameter_rules=[{'options': ['*'], 'action': False}])
    with pytest.raises(
        YamlParseError,
        match=r'^experiments\.0: the grid experiment has no runs: the data parameter rules exclude every combination$',
    ):
        _parse_grid(config, tmp_path)


def test_data_rules_without_parameters(tmp_path):
    config = _grid_config(data_parameter_rules=[{'options': ['*'], 'action': False}])
    del config['data_parameters']
    with pytest.raises(YamlParseError, match=r'defines no data_parameters'):
        _parse_grid(config, tmp_path)


def test_grid_without_parameter_options_and_rules_has_no_runs(tmp_path):
    # the empty option list is the cause, even when a non-excluding rule is configured
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': []}],
        lrsystem_parameter_rules=[{'options': ['*'], 'action': True}],
    )
    with pytest.raises(
        YamlParseError,
        match=r'^experiments\.0: the grid experiment has no runs: the lrsystem parameters define no options: '
        r'modules\.steps\.clf$',
    ):
        _parse_grid(config, tmp_path)


def test_rule_for_parameter_without_options_has_no_runs(tmp_path):
    # the empty option list, not the rule, is the cause of the grid without runs
    config = _grid_config(
        lrsystem_parameters=[{'path': 'modules.steps.clf', 'options': []}],
        lrsystem_parameter_rules=[{'options': ['logit'], 'action': False}],
    )
    with pytest.raises(
        YamlParseError,
        match=r'^experiments\.0: the grid experiment has no runs: the lrsystem parameters define no options: '
        r'modules\.steps\.clf$',
    ):
        _parse_grid(config, tmp_path)


def test_rules_field_must_be_a_list(tmp_path):
    config = _grid_config(lrsystem_parameter_rules={'options': ['logit'], 'action': False})
    with pytest.raises(
        YamlParseError,
        match=r"illegal value for field `lrsystem_parameter_rules`: expected type: list \| None; found: <class 'dict'>",
    ):
        _parse_grid(config, tmp_path)


def test_rule_must_be_a_mapping(tmp_path):
    config = _grid_config(lrsystem_parameter_rules=['logit'])
    with pytest.raises(
        YamlParseError,
        match=r"^experiments\.0\.lrsystem_parameter_rules\.0: mapping expected; found type: <class 'str'>",
    ):
        _parse_grid(config, tmp_path)


def test_rules_without_parameters(tmp_path):
    config = _grid_config(lrsystem_parameter_rules=[{'options': ['*'], 'action': False}])
    del config['lrsystem_parameters']
    with pytest.raises(YamlParseError, match=r'defines no lrsystem_parameters'):
        _parse_grid(config, tmp_path)


def test_invalid_data_rules_report_data_context(tmp_path):
    config = _grid_config(
        data_parameter_rules=[{'options': ['nonexistent'], 'action': False}],
    )
    with pytest.raises(
        YamlParseError,
        match=r'^experiments\.0\.data_parameter_rules\.0: unrecognized option: nonexistent; '
        r'available options for parameter head: small, large',
    ):
        _parse_grid(config, tmp_path)
