import math
import re
import sys
from decimal import Decimal, InvalidOperation
from itertools import product
from pathlib import Path
from typing import Any, NamedTuple

from tqdm import tqdm

import lir
from lir.aggregation import Aggregation
from lir.config.aggregation import parse_aggregations
from lir.config.base import (
    ConfigAttribute,
    ConfigValue,
    YamlParseError,
    check_is_empty,
    config_parser,
    pop_field,
)
from lir.config.lrsystem_architectures import augment_config
from lir.config.substitution import Hyperparameter, HyperparameterOption, parse_config_with_parameters
from lir.experiments import Experiment
from lir.util import check_type

from .execution import DataConfig, LRSystemConfig, parallelize_runs, run_multiple


class ParameterRule(NamedTuple):
    """
    A rule to include or exclude a combination of parameter options in a grid experiment.

    A rule lists one option name or wildcard per parameter of the parameter section it belongs to, in the order the
    parameters are defined in that section. The wildcard ``*`` matches any option of the corresponding parameter. When
    a combination of options matches the rule, the rule's ``action`` determines whether the combination is included in
    the grid.

    This is a named tuple with the following fields:

    - ``options``: option names or wildcards, one per parameter of the rule's parameter section, in the order of the
      parameters;
    - ``action``: whether a matching combination is included in or excluded from the grid;
    - ``context``: YAML path of the rule, used for error messages.
    """

    options: tuple[str, ...]
    action: bool
    context: list[str]


class PredefinedExperiment(Experiment):
    """
    Experiment strategy that runs a pre-defined set of LR systems on a pre-defined set of data setups.

    To set up a single run experiment in a YAML configuration:

    .. code-block:: yaml

        experiments:
          - strategy: single_run
            name: my experiment
            data: *my_data_setup
            lrsystem: *my_lrsystem
            output: *my_aggregations

    Multiple runs can be defined using the ``grid`` strategy, with additional configuration options:

    - use the ``lrsystem_parameters`` field to configure which hyperparameters can be varied;
    - use the ``data_parameters`` field to configure which data parameters can be varied;
    - use the ``lrsystem_parameter_rules`` or ``data_parameter_rules`` field to include or exclude specific
      combinations of options;
    - set the ``enable_parallelization`` field to ``True`` to enable parallelization.

    For more guidance and working examples, see: :doc:`/experiment-setup`.

    Parameters
    ----------
    data_configs : list[DataConfig]
        Data configurations evaluated by this experiment.
    output : Aggregation
        Output aggregation definitions executed after each run.
    output_path : Path
        Path where generated outputs are written.
    lrsystem_configs : list[LRSystemConfig]
        LR-system configurations evaluated by this experiment.
    enable_parallelization : bool
        Whether to run the LR systems in parallel.
    """

    def __init__(
        self,
        data_configs: list[DataConfig],
        output: Aggregation,
        output_path: Path,
        lrsystem_configs: list[LRSystemConfig],
        enable_parallelization: bool = False,
    ):
        super().__init__(output_path)
        self._lrsystem_configs = lrsystem_configs
        self._data_configs = data_configs
        self.output = output
        self._enable_parallelization = enable_parallelization

    def _generate_and_run(self) -> None:
        # Only display the progress bar when running interactively and there are multiple configurations to evaluate.
        number_of_runs = len(self._lrsystem_configs) * len(self._data_configs)
        disable_tqdm = not lir.is_interactive() or number_of_runs == 1

        run_func = parallelize_runs if self._enable_parallelization else run_multiple
        with tqdm(desc=self.output_path.name, total=number_of_runs, disable=disable_tqdm) as progress:
            for result in run_func(self.output_path, self._lrsystem_configs, self._data_configs):
                self.output.report(result)
                progress.update(1)

    def run(self) -> None:
        """
        Execute the experiment.

        This method ensures that all outputs are properly closed after the experiment run.
        """
        try:
            self._generate_and_run()
        finally:
            self.output.close()


@config_parser(
    attributes=[
        ConfigAttribute('data', DataConfig, required=True),
        ConfigAttribute('lrsystem', LRSystemConfig, required=True),
        ConfigAttribute('output', list[Aggregation], required=False),
    ]
)
def parse_single_run(config: ConfigValue, output_dir: Path) -> PredefinedExperiment:
    """
    Get an experiment for a single run.

    Parameters
    ----------
    config : ConfigValue
        Experiment strategy configuration.
    output_dir : Path
        Base output directory for this experiment.

    Returns
    -------
    PredefinedExperiment
        Predefined single-run experiment.
    """
    exp = PredefinedExperiment(
        [DataConfig(pop_field(config, 'data'), {}, output_dir)],
        parse_aggregations(config.pop('output', required=False), output_dir),
        output_dir,
        [LRSystemConfig(pop_field(config, 'lrsystem'), {}, output_dir)],
    )
    check_is_empty(config)
    return exp


@config_parser(
    attributes=[
        ConfigAttribute('data', DataConfig, required=True),
        ConfigAttribute('data_parameters', list[Hyperparameter], required=False),
        ConfigAttribute(
            'data_parameter_rules',
            list[ParameterRule],
            required=False,
            description='Rules to include or exclude combinations of the options of the data parameters from the grid; '
            'each rule lists one option per data parameter, and a boolean action determines whether matching '
            'combinations are included.',
        ),
        ConfigAttribute('lrsystem', LRSystemConfig | None, required=True),
        ConfigAttribute('lrsystem_parameters', list[Hyperparameter], required=False),
        ConfigAttribute(
            'lrsystem_parameter_rules',
            list[ParameterRule],
            required=False,
            description='Rules to include or exclude combinations of the options of the lrsystem parameters from the '
            'grid; each rule lists one option per lrsystem parameter, and a boolean action determines whether '
            'matching combinations are included.',
        ),
        ConfigAttribute('output', list[Aggregation], required=False),
        ConfigAttribute('enable_parallelization', bool, default=False),
    ]
)
def parse_grid_experiment(config: ConfigValue, output_dir: Path) -> PredefinedExperiment:
    """
    Get experiment for a grid search strategy.

    The experiment runs the LR system for each combination of the LR system and data parameter options,
    unless the combinations are excluded by the ``lrsystem_parameter_rules`` or ``data_parameter_rules``. A rule
    applies to the parameters of its own section, and specifies a combination of option names (one per parameter of
    that section, in the order the parameters are defined), where the wildcard ``*`` matches any option. Together with
    a boolean ``action``, it determines whether the matching combinations are included or excluded. Rules are
    evaluated in order, and the last rule that matches a combination determines its action; combinations that no rule
    matches are included.

    Parameters
    ----------
    config : ConfigValue
        Experiment strategy configuration.
    output_dir : Path
        Base output directory for this experiment.

    Returns
    -------
    PredefinedExperiment
        Predefined experiment with the included parameter combinations.
    """
    aggregation = parse_aggregations(config.pop('output', required=False), output_dir)

    if 'lr_system' in config:
        raise ValueError("The attribute 'lr_system' has been replaced by 'lrsystem' as of lir v1.7.")

    lrsystem_rules = _parse_parameter_rules(config, 'lrsystem_parameter_rules')
    data_rules = _parse_parameter_rules(config, 'data_parameter_rules')

    lrsystem_configs = [
        LRSystemConfig(*cfg, output_dir)
        for cfg in _create_configs_from_hyperparameters(
            config, output_dir, 'lrsystem', 'lrsystem_parameters', lrsystem_rules
        )
    ]
    data_configs = [
        DataConfig(*cfg, output_dir)
        for cfg in _create_configs_from_hyperparameters(config, output_dir, 'data', 'data_parameters', data_rules)
    ]
    enable_parallelization = pop_field(config, 'enable_parallelization', validate=bool, default=False)
    check_is_empty(config)

    return PredefinedExperiment(
        data_configs,
        aggregation,
        output_dir,
        lrsystem_configs,
        enable_parallelization=enable_parallelization,
    )


def _parse_parameter_rules(config: ConfigValue, rules_field: str) -> list[ParameterRule]:
    """
    Parse the parameter rules of a grid experiment from configuration.

    Parameters
    ----------
    config : ConfigValue
        Experiment configuration section. The rules field is popped from this section.
    rules_field : str
        Name of the rules field within the experiment configuration section.

    Returns
    -------
    list[ParameterRule]
        Parsed rules, in configuration order. An empty list when the field is not configured or null.
    """
    rules = config.pop(rules_field, required=False, validate_type=list | None)
    if rules.value is None:
        return []
    return [_parse_parameter_rule(rule) for rule in check_type(list, rules.value)]


def _parse_parameter_rule(rule: ConfigValue) -> ParameterRule:
    """
    Parse one parameter rule.

    A rule has an ``options`` field that lists one option name or wildcard per parameter, and a boolean ``action``
    field that determines whether a matching combination is included in or excluded from the grid. Scalar options are
    converted to their string representation, because option names are strings (numeric and boolean options, for
    example, are named after their value).

    Parameters
    ----------
    rule : ConfigValue
        Rule specification.

    Returns
    -------
    ParameterRule
        Parsed rule.
    """
    with rule:
        options = rule.pop_field('options', validate_type=list)
        option_names = []
        for index, option in enumerate(options):
            if not isinstance(option, (str, int, float, bool)):
                raise YamlParseError(
                    rule.context,
                    f'option at index {index} must be an option name or the wildcard `*`; a complex option is '
                    f'referred to by its name (for example `option0`); found: {option}',
                )
            option_names.append(str(option))

        action = rule.pop_field('action', validate_type=bool)

    return ParameterRule(tuple(option_names), action, rule.context)


_INTEGER_PATTERN = re.compile(r'[+-]?[0-9]+')
_NUMBER_PATTERN = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')


def _parse_number(text: str) -> int | float | None:
    """
    Parse a decimal number, or return ``None`` if the text is not a decimal number.

    Unlike :func:`float` and :func:`int`, this function only accepts ASCII decimal notation, with an optional exponent,
    so an option name such as ``1_000`` or `` 1 `` is not treated as a number. Integer strings are parsed exactly; a
    value outside the normal floating-point range, such as ``1e400``, is not treated as a number, because converting it
    to floating point would make distinct numbers compare equal. The same applies to a value whose exponent is outside
    the range of :class:`decimal.Decimal`, because such a value cannot be compared exactly.

    Parameters
    ----------
    text : str
        Text to parse.

    Returns
    -------
    int | float | None
        The number, or ``None`` if the text is not a decimal number.
    """
    if _INTEGER_PATTERN.fullmatch(text):
        try:
            return int(text)
        except ValueError:
            # Python refuses to convert extremely long digit strings
            return None
    if _NUMBER_PATTERN.fullmatch(text):
        number = float(text)
        # a value outside the normal floating-point range loses information when converted to float, which would make
        # distinct numbers compare equal
        if not math.isfinite(number):
            return None
        if number == 0.0:
            if any(char in '123456789' for char in text.lower().split('e')[0]):
                # a nonzero value that underflows to zero
                return None
        elif abs(number) < sys.float_info.min:
            # a subnormal value
            return None
        try:
            Decimal(text)
        except InvalidOperation:
            # an exponent outside the range of Decimal, such as `0e999999999999999999999999`
            return None
        return number
    return None


def _numbers_equal(first: str, second: str, *, exact: bool) -> bool:
    """
    Determine whether two strings represent the same number.

    Exact comparisons use decimal arithmetic, because converting integral values to floating point loses precision
    above ``2**53``. Values without a fractional part are compared exactly; the tolerance is only applied when at least
    one of the values has a fractional part.

    Parameters
    ----------
    first : str
        First value.
    second : str
        Second value.
    exact : bool
        Whether the numbers must be exactly equal, or may be equal within floating-point tolerance.

    Returns
    -------
    bool
        Whether both values are numeric and represent the same number.
    """
    first_number = _parse_number(first)
    second_number = _parse_number(second)
    if first_number is None or second_number is None:
        return False

    first_decimal = Decimal(first)
    second_decimal = Decimal(second)
    if exact:
        return first_decimal == second_decimal

    if first_decimal == first_decimal.to_integral_value() and second_decimal == second_decimal.to_integral_value():
        return False
    try:
        return math.isclose(float(first_number), float(second_number), rel_tol=1e-9)
    except OverflowError:
        # an integer outside the floating-point range cannot be close to a floating-point number
        return False


def _resolve_option(
    pattern: str,
    parameter_name: str,
    options: list[HyperparameterOption],
    rule: ParameterRule,
) -> str:
    """
    Resolve a rule option to the name of the matching parameter option.

    The wildcard and option names are returned as-is. An exact option name takes precedence over numeric matching. A
    numeric pattern is compared numerically with the option names, because the name of a floating-point option is its
    string representation, which may not be the same as the number written in the rule (the option ``0.3`` of a
    parameter with step size ``0.1``, for example, is named ``0.30000000000000004``). An exact numeric match is
    preferred over a match within floating-point tolerance, because the tolerance can span multiple adjacent options.
    A pattern that refers to multiple options, either by an exact name or by a numeric match, is rejected as ambiguous.

    Parameters
    ----------
    pattern : str
        Option name or wildcard from the rule.
    parameter_name : str
        Name of the parameter, for error messages.
    options : list[HyperparameterOption]
        Options of the parameter.
    rule : ParameterRule
        Rule that declares the option, for error messages.

    Returns
    -------
    str
        Option name or wildcard.

    Raises
    ------
    YamlParseError
        If the option does not exist for this parameter, or if multiple options match.
    """
    option_names = [option.name for option in options]
    if pattern == '*':
        return pattern

    if pattern in option_names:
        if option_names.count(pattern) > 1:
            raise YamlParseError(
                rule.context,
                f'ambiguous option: {pattern}; parameter {parameter_name} has multiple options with this name',
            )
        return pattern

    exact_matches = [name for name in option_names if _numbers_equal(pattern, name, exact=True)]
    if len(exact_matches) == 1:
        return exact_matches[0]
    if exact_matches:
        raise YamlParseError(
            rule.context,
            f'ambiguous option: {pattern}; matches parameter {parameter_name} options: {", ".join(exact_matches)}',
        )

    close_matches = [name for name in option_names if _numbers_equal(pattern, name, exact=False)]
    if len(close_matches) == 1:
        return close_matches[0]

    if close_matches:
        raise YamlParseError(
            rule.context,
            f'ambiguous option: {pattern}; matches parameter {parameter_name} options: {", ".join(close_matches)}',
        )

    raise YamlParseError(
        rule.context,
        f'unrecognized option: {pattern}; available options for parameter {parameter_name}: {", ".join(option_names)}',
    )


def _validate_rules(
    rules: list[ParameterRule],
    parameters_field: str,
    parameter_names: list[str],
    parameter_options: list[list[HyperparameterOption]],
) -> list[ParameterRule]:
    """
    Validate parameter rules against the parameters of a grid experiment.

    Each rule must list one option per parameter of its own section, and a non-wildcard option must exist for the
    corresponding parameter. Numeric patterns are resolved to the name of the matching option (see
    :func:`_resolve_option`).

    Parameters
    ----------
    rules : list[ParameterRule]
        Rules to validate.
    parameters_field : str
        The field name of the parameters within the experiment configuration section.
    parameter_names : list[str]
        Names of the parameters, in configuration order.
    parameter_options : list[list[HyperparameterOption]]
        Options of the parameters, in configuration order.

    Returns
    -------
    list[ParameterRule]
        The rules, with their options resolved to option names.

    Raises
    ------
    YamlParseError
        If a rule is invalid.
    """
    resolved_rules = []
    for rule in rules:
        if len(rule.options) != len(parameter_names):
            option_count = len(rule.options)
            parameter_count = len(parameter_names)
            raise YamlParseError(
                rule.context,
                f'rule lists {option_count} option{"" if option_count == 1 else "s"}, but {parameters_field} defines '
                f'{parameter_count} parameter{"" if parameter_count == 1 else "s"}: {", ".join(parameter_names)}',
            )
        resolved_options = tuple(
            _resolve_option(pattern, name, options, rule)
            for pattern, name, options in zip(rule.options, parameter_names, parameter_options, strict=True)
        )
        resolved_rules.append(rule._replace(options=resolved_options))
    return resolved_rules


def _is_included(option_names: tuple[str, ...], rules: list[ParameterRule]) -> bool:
    """
    Determine whether a combination of parameter options is included in the grid.

    Rules are evaluated in order, and the last rule that matches the combination determines its action. A rule
    matches when each of its options is the wildcard ``*`` or equals the option name of the combination at the same
    position. Combinations that no rule matches are included.

    Parameters
    ----------
    option_names : tuple[str, ...]
        Option names of the combination, in the order of the parameters.
    rules : list[ParameterRule]
        Rules to evaluate.

    Returns
    -------
    bool
        Whether the combination is included in the grid.
    """
    included = True
    for rule in rules:
        if all(pattern == '*' or pattern == name for pattern, name in zip(rule.options, option_names, strict=True)):
            included = rule.action
    return included


def _create_configs_from_hyperparameters(
    config: ConfigValue,
    output_dir: Path,
    baseline_field: str,
    parameters_field: str,
    rules: list[ParameterRule],
) -> list[tuple[ConfigValue, dict[str, Any]]]:
    """
    Create configurations for the included combinations of parameter options.

    Generates a Cartesian product of all parameter options and creates a configuration for each included combination
    by substituting the values into the baseline configuration. Which combinations are included is determined by the
    rules (see :func:`_is_included`).

    This is used for both data parameters and lrsystem parameters in grid search.

    Parameters
    ----------
    config : ConfigValue
        The experiment configuration section.
    output_dir : Path
        Output directory path.
    baseline_field : str
        The field name of the baseline configuration within the experiment configuration section.
    parameters_field : str
        The field name of the parameters within the experiment configuration section.
    rules : list[ParameterRule]
        Rules that determine which combinations of options are included.

    Returns
    -------
    list[tuple[ConfigValue, dict[str, Any]]]
        Augmented configurations and applied substitutions, one per included combination.

    Raises
    ------
    YamlParseError
        If parameter rules are configured without the corresponding parameters field, if a parameter defines no
        options, or if no combination of options is included, because the grid experiment would then have no runs.
    """
    baseline_config, parameters = parse_config_with_parameters(config, output_dir, baseline_field, parameters_field)

    parameter_names = [param.name for param in parameters]
    if rules and not parameter_names:
        raise YamlParseError(
            config.context,
            f'parameter rules are configured, but the experiment defines no {parameters_field}',
        )

    parameter_options = [param.options() for param in parameters]
    empty_parameters = [name for name, options in zip(parameter_names, parameter_options, strict=True) if not options]
    if empty_parameters:
        raise YamlParseError(
            config.context,
            f'the grid experiment has no runs: the {baseline_field} parameters define no options: '
            f'{", ".join(empty_parameters)}',
        )

    resolved_rules = _validate_rules(rules, parameters_field, parameter_names, parameter_options)

    configs = []
    for value_set in product(*parameter_options):
        option_names = tuple(option.name for option in value_set)
        if _is_included(option_names, resolved_rules):
            substitutions = dict(zip(parameter_names, value_set, strict=True))
            substituted_config = augment_config(baseline_config, substitutions)
            configs.append((substituted_config, substitutions))

    if not configs:
        raise YamlParseError(
            config.context,
            f'the grid experiment has no runs: the {baseline_field} parameter rules exclude every combination',
        )

    return configs
