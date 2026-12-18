import datetime
import re
import types
from collections.abc import Callable
from numbers import Number
from typing import Any

import confidence

from lir import DataProvider, DataStrategy, Transformer, registry
from lir.aggregation import Aggregation
from lir.config.base import (
    ConfigAttribute,
    ConfigParser,
    ConfigValue,
    GenericConfigParser,
    GenericFunctionConfigParser,
)
from lir.config.substitution import Hyperparameter
from lir.datasets.synthesized_normal_binary import SynthesizedNormalData
from lir.experiments.execution import DataConfig, LRSystemConfig
from lir.experiments.predefined_experiment import ParameterRule
from lir.metrics import MetricType
from lir.transform.pairing import PairingMethod
from lir.transform.pipeline import Pipeline


DEFINITIONS: dict[type | types.UnionType | tuple[type, type], dict[str, Any]] = {
    Any: {},
    int: {'type': 'integer'},
    bool: {'type': 'boolean'},
    float: {'type': 'number'},
    Number: {'type': 'number'},
    str: {'type': 'string'},
    dict: {'type': 'object', 'additionalProperties': True},
    Transformer: {'$ref': '#/definitions/module'},
    (Transformer, Pipeline): {'$ref': '#/definitions/pipeline'},
    PairingMethod: {'$ref': '#/definitions/pairingConfiguration'},
    DataProvider: {
        '$ref': '#/definitions/dataProvider',
        'description': 'The data provider specifies the data source and how to load it.',
    },
    DataStrategy: {
        '$ref': '#/definitions/dataSplits',
        'description': 'Choose a data splitting strategy to define how to divide data into training and testing sets.',
    },
    DataConfig: {
        '$ref': '#/definitions/dataConfiguration',
        'description': 'Data configuration for this experiment (references are resolved before validation).',
    },
    LRSystemConfig: {
        '$ref': '#/definitions/lrSystemConfiguration',
        'description': 'LR system configuration that defines the architecture and modules for likelihood ratio '
        + 'calculation.',
    },
    Aggregation: {
        '$ref': '#/definitions/aggregation',
        'description': 'Output aggregations.',
    },
    SynthesizedNormalData: {
        'type': 'object',
        'required': ['mean', 'std', 'size'],
        'properties': {
            'mean': {
                'type': 'number',
                'description': 'Mean value.',
            },
            'std': {
                'type': 'number',
                'description': 'Standard deviation.',
            },
            'size': {
                'type': 'integer',
                'description': 'Number of instances.',
            },
        },
    },
    list[Hyperparameter]: {
        'type': 'array',
        'description': 'List of hyperparameters to vary (for grid and optuna strategies).',
        'items': {'$ref': '#/definitions/hyperparameter'},
    },
    ParameterRule: {'$ref': '#/definitions/parameterRule'},
    MetricType: {
        '$ref': '#/definitions/metric',
        'description': 'An output metric.',
    },
    types.NoneType: {
        'type': 'null',
    },
}


def _generate_type_definition(config_type: type | types.UnionType | tuple) -> dict[str, Any]:
    """
    Generate a schema for a type definition.

    Parameters
    ----------
    config_type : type | UnionType | tuple
        The type to generate a schema for.

    Returns
    -------
    dict[str, Any]
        The schema definition.
    """
    # if the type is predefined, return its value
    if config_type in DEFINITIONS:
        return DEFINITIONS[config_type]

    if isinstance(config_type, tuple):
        raise ValueError(f'no rule for generating a type definition for {config_type}')

    # if the type is a union of multiple types, allow any of the types
    if isinstance(config_type, types.UnionType):
        return {'anyOf': [_generate_type_definition(attr) for attr in config_type.__args__]}

    # if the type is a list, allow an array of its element types
    if isinstance(config_type, types.GenericAlias) and issubclass(config_type.__origin__, list):
        elem_type = config_type.__args__[0]
        return {'type': 'array', 'items': _generate_type_definition(elem_type)}

    # if the type is a dict, allow a dictionary whose values of its declared value types
    if isinstance(config_type, types.GenericAlias) and issubclass(config_type.__origin__, dict):
        key_type, value_type = config_type.__args__
        if not issubclass(key_type, str):
            raise ValueError(f'key must be str; found: {key_type}')
        return {
            'type': 'object',
            'additionalProperties': _generate_type_definition(value_type),
        }

    raise ValueError(f'no schema for type: {config_type}')


def _generate_attribute_definition(attribute: ConfigAttribute, strict: bool) -> dict[str, Any]:
    """
    Generate a schema for an attribute in a configuration section.

    Parameters
    ----------
    attribute : ConfigAttribute
        The attribute to generate a schema for.
    strict : bool
        Enforce strict syntax mode.

    Returns
    -------
    dict[str, Any]
        The schema definition.
    """
    is_complex_type = not isinstance(attribute.default, (Number, bool, str, types.NoneType))

    # use the default type to generate the type definition, unless it is a complex type
    attr_type = (attribute.type, attribute.default) if is_complex_type else attribute.type

    # in lenient mode, allow the attribute to be None if it is not required
    if not attribute.required and not strict:
        attr_type |= types.NoneType

    # generate the schema
    schema = dict(_generate_type_definition(attr_type))
    if attribute.description is not None:
        schema['description'] = attribute.description
    if attribute.default is not None and not is_complex_type:
        schema['default'] = attribute.default

    return schema


def _list_components(prefix: str) -> list[str]:
    components = [component[len(prefix) :] for component in registry.registry() if component.startswith(prefix)]
    return components


def _prune(schema: Any) -> Any:
    """
    Prune a schema by dropping empty elements.

    This creates a copy of the schema from which non-functional elements are removed.

    Parameters
    ----------
    schema : Any
        A schema to prune.

    Returns
    -------
    Any
        The pruned schema.
    """
    if isinstance(schema, dict):
        schema = {key: _prune(value) for key, value in schema.items()}
        if 'required' in schema and len(schema['required']) == 0:
            del schema['required']
        if 'properties' in schema and len(schema['properties']) == 0:
            del schema['properties']
        if 'then' in schema and len(schema['then']) == 0:
            del schema['if']
            del schema['then']
        if 'allOf' in schema and len(schema['allOf']) == 0:
            del schema['allOf']
        if 'oneOf' in schema and len(schema['oneOf']) == 1:
            schema |= schema['oneOf'][0]
        if 'anyOf' in schema and len(schema['anyOf']) == 1:
            schema |= schema['anyOf'][0]
        return schema
    elif isinstance(schema, list):
        schema = [_prune(item) for item in schema]
        schema = [item for item in schema if not (isinstance(item, dict) and len(item) == 0)]
        return schema
    else:
        return schema


def _get_docstr_short(class_name: str | ConfigParser) -> str:
    # TODO: reuse from docs/config.py
    if isinstance(class_name, ConfigParser):
        class_name = class_name.reference()

    docstr = registry._get_attribute_by_name(class_name).__doc__ or ''
    docstr = re.sub('\n.*', '', docstr.strip())
    return docstr


class SchemaGenerator:
    """
    Class for schema generation.

    Parameters
    ----------
    strict : bool
        Enforce strict syntax rules.
    """

    def __init__(self, strict: bool = False):
        self.strict = strict

    def _generate_alternatives_as_dict(
        self,
        config_parsers: dict[str, ConfigParser],
        method_key: str,
        default_option: str | None = None,
        extra_properties: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Generate a schema for a configuration section of a particular registry category.

        The configuration section must have its canonical form, e.g.

        .. code-block:: yaml

            method: my_method
            arg1: value1
            arg2: value2

        Parameters
        ----------
        config_parsers : dict[str, ConfigParser]
            The configuration parsers that can be applied in the configuration section.
        method_key : str
            The key that refers to the configuration parser.
        default_option : str, optional
            A default method.
        extra_properties : dict[str, dict[str, Any]], optional
            Additional properties that are accepted in the configuration section, in addition to the attributes of
            the configuration parsers.

        Returns
        -------
        dict[str, Any]
            The schema definition.
        """
        schema: dict[str, Any] = {
            'type': 'object',
            'required': [],
            'properties': {
                method_key: {
                    'enum': list(config_parsers.keys()),
                },
                'additionalProperties': not all(parser.attributes() is not None for parser in config_parsers.values()),
            },
            'allOf': [],
        }

        if extra_properties:
            schema['properties'].update(extra_properties)

        # require the method key if there is no default option
        if default_option is None:
            schema['required'].append(method_key)

        if default_option is not None:
            schema['properties'][method_key]['default'] = default_option

        for name, parser in config_parsers.items():
            schema['allOf'].append(
                {
                    'if': {'properties': {method_key: {'const': name}}},
                    'then': {
                        'required': [attr.name for attr in parser.attributes() or [] if attr.required],
                        'properties': {'__comment__': {'type': 'null', 'description': _get_docstr_short(parser)}}
                        | {
                            attr.name: _generate_attribute_definition(attr, strict=self.strict)
                            for attr in parser.attributes() or []
                            if not attr.obsolete
                        },
                    },
                }
            )

        return schema

    def _generate_alternatives_schema(
        self,
        category: str,
        section_description: str,
        method_key: str | None,
        default_option: str | None = None,
        allow_shorthand: bool = False,
        default_config_parser: Callable[..., ConfigParser] = GenericConfigParser,
        extra_properties: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Generate a schema for a configuration section of a particular category in the registry.

        Parameters
        ----------
        category : str
            The name of the registry section. This refers to a section in the registry, i.e. ``registry.yaml``.
        section_description : str
            Description of the section. This should describe the role of the selected option.
        method_key : str
            The key in the configuration section that is used to select an option, e.g. ``method`` for module selection.
        default_option : str | None
            The default value for the variable.
        allow_shorthand : bool
            Allow shorthand-notation in tolerant (non-strict) mode.
        default_config_parser : Callable[..., ConfigParser]
            Configuration parser used for registry entries that are not themselves configuration parsers.
        extra_properties : dict[str, dict[str, Any]], optional
            Additional properties that are accepted in the canonical form of the configuration section, in addition
            to the attributes of the configuration parsers.

        Returns
        -------
        dict[str, Any]
            A schema for the configuration section, excluding the section name itself.
        """
        config_parsers = {
            name: registry.get(name, default_config_parser=default_config_parser, search_path=[category])
            for name in _list_components(f'{category}.')
        }

        if not config_parsers:
            raise ValueError(f'no candidates for category: {category}')

        options = []

        if method_key:
            options.append(
                self._generate_alternatives_as_dict(
                    config_parsers, method_key, default_option, extra_properties=extra_properties
                )
            )

        if not method_key or (not self.strict and allow_shorthand):
            options.append({'type': 'string', 'enum': list(config_parsers.keys())})

        if len(options) == 1:
            return options[0] | {
                'description': section_description,
            }
        else:
            return {
                'description': section_description,
                'anyOf': options,
            }

    def generate(self) -> dict[str, Any]:
        """
        Generate a schema for the YAML configuration.

        Returns
        -------
        dict
            The schema as a dict.
        """
        hyperparameter_schema_options = [
            self._generate_alternatives_schema(
                'hyperparameter_types', 'Select the parameter type', 'type', 'categorical'
            )
        ]

        if not self.strict:
            hyperparameter_schema_options = [
                {
                    'type': 'object',
                    'properties': {
                        'type': {
                            'type': 'string',
                            'description': 'The hyperparameter type.',
                        },
                        'name': {
                            'type': 'string',
                            'description': 'Optional descriptive name for the hyperparameter (defaults to path).',
                        },
                        'path': {
                            'type': 'string',
                            'description': 'Dot-separated path to the parameter in the configuration (e.g., '
                            + "'comparing.steps.clf').",
                        },
                        'options': {
                            'type': 'array',
                            'description': 'List of categorical options or clustered substitutions.',
                            'items': {
                                'oneOf': [
                                    {'type': 'string'},
                                    {'type': 'number'},
                                    {'type': 'boolean'},
                                    {
                                        'type': 'object',
                                        'properties': {
                                            'option_name': {
                                                'type': 'string',
                                                'description': 'Name for this option.',
                                            },
                                            'value': {
                                                'description': 'Value to substitute (alternative to inline '
                                                + 'specification).'
                                            },
                                            'method': {
                                                'type': 'string',
                                                'description': 'Method name (when option is a module specification).',
                                            },
                                            'substitutions': {
                                                'type': 'array',
                                                'description': 'List of path/value substitutions (for cluster type).',
                                                'items': {
                                                    'type': 'object',
                                                    'properties': {'path': {'type': 'string'}, 'value': {}},
                                                    'required': ['path', 'value'],
                                                    'additionalProperties': False,
                                                },
                                            },
                                        },
                                        'additionalProperties': True,
                                    },
                                ]
                            },
                        },
                        'low': {'type': 'number', 'description': 'Lower bound for float hyperparameter.'},
                        'high': {'type': 'number', 'description': 'Upper bound for float hyperparameter.'},
                        'step': {
                            'type': 'number',
                            'description': 'Step size for float hyperparameter (for grid search).',
                        },
                        'log': {
                            'type': 'boolean',
                            'description': 'Sample from log space instead of linear (for float hyperparameter).',
                        },
                        'folder': {
                            'type': 'string',
                            'description': 'Path to folder containing options (for folder hyperparameter type).',
                        },
                        'ignore_files': {
                            'type': 'array',
                            'description': 'File patterns to ignore in folder (for folder hyperparameter type).',
                            'items': {'type': 'string'},
                        },
                        'value': {'description': 'Constant value (for constant hyperparameter type).'},
                    },
                    'additionalProperties': False,
                }
            ]

        experiments_definition = self._generate_alternatives_schema(
            'experiment_strategies',
            'Define a LiR experiment. First, choose the experiment execution strategy, controlling how the '
            + 'experiment is run.',
            'strategy',
        )

        schema = {
            '$schema': 'http://json-schema.org/draft-07/schema#',
            'title': 'LiR Configuration Schema',
            'description': 'Configuration file for running Likelihood Ratio (LiR) experiments. A configuration defines '
            + 'where outputs are written and specifies one or more experiments, each describing data, system '
            + "configuration, and requested output artefacts.\n\nNote: This configuration uses the 'confidence' library"
            + ' which extends standard YAML with variable substitution using ${variable_name} syntax. This is NOT part '
            + 'of standard YAML but a LiR-specific feature.',
            'type': 'object',
            'properties': {
                'output_path': {
                    'type': 'string',
                    'minLength': 1,
                    'description': 'Base directory where all experiment outputs will be written. The path may '
                    + 'contain placeholders such as ${timestamp}, which are resolved at runtime using the confidence '
                    + 'library to create unique output folders per run. The ${timestamp} variable is automatically '
                    + 'provided by LiR.',
                },
                'include_versions_in_output': _generate_attribute_definition(
                    ConfigAttribute(
                        'include_versions_in_output',
                        bool,
                        required=False,
                        default=True,
                        description='Whether to write system and package version information to versions.yaml in the '
                        + 'output directory.',
                    ),
                    strict=self.strict,
                ),
                'experiments': {
                    'type': 'array',
                    'minItems': 1,
                    'description': 'List of experiments to execute. Each experiment defines a LiR pipeline '
                    + 'including data selection, LR system configuration, execution strategy, and requested outputs. '
                    + 'Experiments are executed independently and produce their own outputs within '
                    + 'the configured output path.',
                    'items': {'$ref': '#/definitions/experiment'},
                },
            },
            'definitions': {
                'experiment': experiments_definition,
                'dataConfiguration': self._generate_alternatives_schema(
                    'data_setup', 'Choose your data setup.', 'setup', default_option='splits'
                ),
                'dataProvider': self._generate_alternatives_schema(
                    'data_providers', 'The data provider specifies the data source and how to load it.', 'method'
                ),
                'dataSplits': self._generate_alternatives_schema(
                    'splitting_strategies',
                    'Choose a data splitting strategy to define how to divide data into training and '
                    + 'testing sets.',
                    'strategy',
                ),
                'lrSystemConfiguration': self._generate_alternatives_schema(
                    'lrsystem_architectures', 'Choose an LR system architecture.', 'architecture'
                ),
                'module': self._generate_alternatives_schema(
                    'modules',
                    'Select the module to run. Multiple modules can be combined in a pipeline. The '
                    + 'identity module does nothing and can be used as a placeholder.',
                    'method',
                    default_option='identity',
                    allow_shorthand=True,
                ),
                'pipeline': self._generate_alternatives_schema(
                    'modules',
                    'Select the module to run. Multiple modules can be combined in a pipeline. The '
                    + 'identity module does nothing and can be used as a placeholder.',
                    'method',
                    default_option='pipeline',
                    allow_shorthand=True,
                ),
                'pairingConfiguration': self._generate_alternatives_schema(
                    'pairing',
                    'Select the pairing method, which controls how instances are combined into pairs.',
                    'method',
                    allow_shorthand=True,
                ),
                'hyperparameter': {
                    'oneOf': hyperparameter_schema_options,
                },
                'parameterRule': {
                    'type': 'object',
                    'description': 'A rule to include or exclude a combination of parameter options in a grid '
                    + 'experiment.',
                    'required': ['options', 'action'],
                    'properties': {
                        'options': {
                            'type': 'array',
                            'description': 'Option names or wildcards (*), one per parameter of the corresponding '
                            + 'parameter section, in the order the parameters are defined there.',
                            'items': {'type': ['string', 'number', 'boolean']},
                        },
                        'action': {
                            'type': 'boolean',
                            'description': 'Whether matching combinations are included (true) or excluded (false).',
                        },
                    },
                    'additionalProperties': False,
                },
                'aggregation': self._generate_alternatives_schema(
                    'output',
                    'Select methods for collecting system output, plots and metrics.',
                    'method',
                    allow_shorthand=True,
                ),
                'metric': self._generate_alternatives_schema(
                    'metric',
                    'Select a metric for evaluation of the results.',
                    'method',
                    allow_shorthand=True,
                    default_config_parser=GenericFunctionConfigParser,
                    extra_properties={
                        'name': {
                            'type': 'string',
                            'description': 'Label for the metric in the output (defaults to the metric name).',
                        },
                    },
                ),
            },
        }

        return _prune(schema)


def generate_schema(strict: bool = False) -> dict[str, Any]:
    """
    Generate a schema for LiR experiment definition.

    Parameters
    ----------
    strict : bool
        Enforce strict syntax rules (recommended for form generation, not for validation).

    Returns
    -------
    dict
        A schema.
    """
    return SchemaGenerator(strict=strict).generate()


def validate_config(cfg: confidence.Configuration, strict: bool = False) -> None:
    """
    Validate a configuration setup against the schema.

    In strict mode, only the canonical form is allowed. This is generally recommended if the use of a GUI is intended.

    Parameters
    ----------
    cfg : confidence.Configuration
        The configuration that needs to be validated.
    strict : bool, optional
        Strict mode.

    Raises
    ------
    ValidationError
        If the YAML file does not conform to the schema.
    """
    from jsonschema import validate

    schema = generate_schema(strict=strict)

    # Resolve ${...} references before validation
    context = {'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H-%M-%S')}  # noqa: DTZ005
    cfg = confidence.Configuration(cfg, context)

    # Validate data against schema
    validate(instance=ConfigValue.wrap([], cfg).unwrap(), schema=schema)
