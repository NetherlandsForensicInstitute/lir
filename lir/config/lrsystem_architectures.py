import itertools
import logging
import warnings
from pathlib import Path
from typing import Self

from lir import Transformer
from lir.config.base import (
    ConfigAttribute,
    ConfigValue,
    YamlParseError,
    check_is_empty,
    config_parser,
    pop_field,
)
from lir.config.substitution import (
    HyperparameterOption,
    substitute_parameters,
)
from lir.config.transform import parse_module, parse_pairing_config
from lir.config.util import parse_config
from lir.data.models import InstanceData, LLRData
from lir.lrsystems.base import LRSystem
from lir.lrsystems.binary_lrsystem import BinaryLRSystem
from lir.lrsystems.score_based import ScoreBasedSystem
from lir.lrsystems.two_level import TwoLevelSystem
from lir.transform.pairing import PairingMethod
from lir.transform.pipeline import Pipeline


LOG = logging.getLogger(__name__)


class ParsedLRSystem(LRSystem):
    """
    Represent a given initialized LR system based on the provided configuration.

    Parameters
    ----------
    lrsystem : LRSystem
        Underlying LR system implementation.
    config : ConfigValue
        Original LR system configuration.
    """

    def __init__(self, lrsystem: LRSystem, config: ConfigValue):
        self.lrsystem = lrsystem
        self.config = config

    def fit(self, instances: InstanceData) -> Self:
        """
        Fit the LR system on instance data.

        Parameters
        ----------
        instances : InstanceData
            Training instances.

        Returns
        -------
        Self
            This wrapper instance.
        """
        self.lrsystem.fit(instances)
        return self

    def apply(self, instances: InstanceData) -> LLRData:
        """
        Apply the fitted LR system.

        Parameters
        ----------
        instances : InstanceData
            Instances to score.

        Returns
        -------
        LLRData
            Computed likelihood-ratio data.
        """
        return self.lrsystem.apply(instances)


@config_parser(
    attributes=[
        ConfigAttribute(name='pipeline', type=Transformer, required=False),
        ConfigAttribute(name='modules', type=Transformer, required=False),
    ]
)
def binary_lrsystem(config: ConfigValue, output_dir: Path) -> BinaryLRSystem:
    """
    Construct a binary LR system based on the provided configuration.

    The `binary_lrsystem` function name corresponds with the naming scheme in the
    registry. See for example: `lir.config.lrsystem_architectures`.

    The config can contain:
     - pipeline: module configuration for the pipeline
     - modules: deprecated alias for `pipeline`
     - intermediate_output: boolean flag to determine whether to use logging pipeline as default

    The fields ``pipeline`` and ``modules`` are mutually exclusive. If any other fields are present, an exception is
    raised.

    Parameters
    ----------
    config : ConfigValue
        Binary LR system architecture configuration.
    output_dir : Path
        Output directory passed to nested module parsers.

    Returns
    -------
    BinaryLRSystem
        Configured binary LR system.
    """
    if 'modules' in config:
        if 'pipeline' in config:
            raise YamlParseError(config.context, 'fields `pipeline` and `modules` are mutually exclusive')
        warnings.warn(
            f'{".".join(config.context)}: `modules` is deprecated and will be removed in a future version; '
            'use `pipeline` instead',
            DeprecationWarning,
            stacklevel=2,
        )
        pipeline_config = pop_field(config, 'modules')
    else:
        pipeline_config = pop_field(config, 'pipeline')

    pipeline = parse_module(pipeline_config, output_dir, default_method=parse_default_pipeline(config))
    check_is_empty(config)
    return BinaryLRSystem(pipeline)


@config_parser(
    attributes=[
        ConfigAttribute(name='preprocessing', type=Transformer, required=False),
        ConfigAttribute(name='pairing', type=PairingMethod, required=True),
        ConfigAttribute(name='comparing', type=Transformer, default=Pipeline, required=True),
    ]
)
def score_based(config: ConfigValue, output_dir: Path) -> ScoreBasedSystem:
    """
    Construct a score-based LR system based on the provided configuration.

    The `score_based` function name corresponds with the naming scheme in the
    registry. See for example: `lir.config.lrsystem_architectures`.

    The config can contain:
     - preprocessing: module configuration for preprocessing
     - pairing: module configuration for pairing
     - comparing: module configuration for comparing between scores
     - intermediate_output: boolean flag to determine whether to use logging pipeline as default

    If any other fields are present, an exception is raised.

    Parameters
    ----------
    config : ConfigValue
        Score-based architecture configuration.
    output_dir : Path
        Output directory passed to nested module parsers.

    Returns
    -------
    ScoreBasedSystem
        Configured score-based LR system.
    """
    default_pipeline = parse_default_pipeline(config)

    preprocessing = parse_module(pop_field(config, 'preprocessing'), output_dir, default_method=default_pipeline)
    pairing_function = parse_pairing_config(pop_field(config, 'pairing'), output_dir)
    evaluation = parse_module(pop_field(config, 'comparing'), output_dir, default_method=default_pipeline)

    check_is_empty(config)
    return ScoreBasedSystem(preprocessing, pairing_function, evaluation)


@config_parser(
    attributes=[
        ConfigAttribute(name='preprocessing', type=Transformer, required=True),
        ConfigAttribute(name='pairing', type=PairingMethod, required=True),
        ConfigAttribute(name='postprocessing', type=Transformer, required=True),
        ConfigAttribute(name='n_trace_instances', type=int, required=True),
        ConfigAttribute(name='n_ref_instances', type=int, required=True),
    ]
)
def two_level(config: ConfigValue, output_dir: Path) -> TwoLevelSystem:
    """
    Construct a two-level LR system based on the provided configuration.

    The `two_level` function name corresponds with the naming scheme in the
    registry. See for example: `lir.config.lrsystem_architectures`.

    The config can contain:
    - preprocessing: module for preprocessing trace and reference data
    - pairing: configuration for pairing function
    - postprocessing: module for postprocessing scores to LLRs
    - n_trace_instances: number of trace instances to use
    - n_ref_instances: number of reference instances to use
    - intermediate_output: boolean flag to determine whether to use logging pipeline as default

    If any other fields are present, an exception is raised.

    Parameters
    ----------
    config : ConfigValue
        Two-level architecture configuration.
    output_dir : Path
        Output directory passed to nested module parsers.

    Returns
    -------
    TwoLevelSystem
        Configured two-level LR system.
    """
    default_pipeline = parse_default_pipeline(config)

    preprocessing = parse_module(pop_field(config, 'preprocessing'), output_dir, default_method=default_pipeline)
    pairing_function = parse_pairing_config(pop_field(config, 'pairing'), output_dir)
    postprocessing = parse_module(pop_field(config, 'postprocessing'), output_dir, default_method=default_pipeline)
    n_trace_instances = pop_field(config, 'n_trace_instances', validate=int)
    n_ref_instances = pop_field(config, 'n_ref_instances', validate=int)

    check_is_empty(config)
    return TwoLevelSystem(
        preprocessing,
        pairing_function,
        postprocessing,
        n_trace_instances,
        n_ref_instances,
    )


def parse_lrsystem(config: ConfigValue, output_dir: Path) -> ParsedLRSystem:
    """
    Determine and initialise corresponding LR system from configuration values.

    LR systems are provided under the `architectures` key.

    Parameters
    ----------
    config : ConfigValue
        LR system configuration.
    output_dir : Path
        Output directory for nested parser calls.

    Returns
    -------
    ParsedLRSystem
        Wrapper containing parsed LR system and source configuration.
    """
    lrsystem = parse_config(
        config.clone(), output_dir, method_key='architecture', search_path=['lrsystem_architectures']
    )
    return ParsedLRSystem(lrsystem, config)


def augment_config(baseline_config: ConfigValue, hyperparameters: dict[str, HyperparameterOption]) -> ConfigValue:
    """
    Parse an augmented LR system.

    The LR system is parsed from a base configuration and a set of parameter substitutions that override parts of the
    base configuration.

    Parameters
    ----------
    baseline_config : ConfigValue
        Base LR system configuration.
    hyperparameters : dict[str, HyperparameterOption]
        Hyperparameter substitutions overriding parts of the base configuration.

    Returns
    -------
    ConfigValue
        Augmented LR system configuration.
    """
    substitutions = dict(itertools.chain(*[opt.substitutions.items() for opt in hyperparameters.values()]))

    # generate a descriptive name from the substitutions
    name = '__'.join([f'{key}={value}' for key, value in hyperparameters.items()])

    # generate the YAML context, for debugging and error messages
    context = baseline_config.context + [f'substitution[{name}]']

    # build the augmented configuration for the LR system
    augmented_config = substitute_parameters(baseline_config, substitutions, context)

    return augmented_config


def parse_default_pipeline(config: ConfigValue) -> str:
    """
    Parse the intermediate output flag to determine the default pipeline method.

    Parameters
    ----------
    config : ConfigValue
        Configuration dictionary.

    Returns
    -------
    str
        Default method name (``'logging_pipeline'`` or ``'pipeline'``).
    """
    intermediate_output = pop_field(config, 'intermediate_output', default=False)
    default_method = 'logging_pipeline' if intermediate_output else 'pipeline'
    if intermediate_output:
        LOG.debug('Using logging pipeline by default as `intermediate_output` is set to true.')

    return default_method
