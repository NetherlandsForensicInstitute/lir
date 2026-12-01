import logging
from os import PathLike
from pathlib import Path
from typing import Any, Self

import numpy as np

from lir.config.base import ConfigAttribute, ConfigValue, check_is_empty, config_parser, pop_field
from lir.config.transform import parse_module
from lir.data.io import DataFileBuilderCsv
from lir.data.models import FeatureData, InstanceData
from lir.transform import Transformer, as_transformer
from lir.util import check_type


_LOG = logging.getLogger(__name__)


__all__ = [
    'Pipeline',
    'LoggingPipeline',
    'logging_pipeline',
]


class Pipeline(Transformer):
    """
    A pipeline of processing modules.

    Each step in the pipeline may be one of the following:

    - a scikit-learn style transformer (with ``fit()`` and ``transform()`` functions),
    - a scikit-learn style estimator (with ``fit()`` and ``predict_proba()``), or
    - a LiR ``Transformer`` object.

    Example:

    .. code-block:: python

        from sklearn.preprocessing import StandardScaler
        from sklearn.ensemble import RandomForestClassifier
        from lir.transform.pipeline import Pipeline
        from lir.algorithms.logistic_regression import LogitCalibrator
        from lir.util import probability_to_odds

        pipeline = Pipeline(steps=[
                ('scaler', StandardScaler()),       # a scikit-learn transformer, for scaling the data
                ('clf', RandomForestClassifier()),  # a scikit-learn estimator, to calculate pseudo-probabilities
                ('to_odds', probability_to_odds),   # a plain function, to convert probabilities to pseudo-LLRs
                ('calibrator', LogitCalibrator()),  # a LiR transformer, to calibrate the LLRs
        ])

    Parameters
    ----------
    steps : list[tuple[str, Transformer | Any]]
        Ordered transformer steps executed by this pipeline.
    """

    def __init__(self, steps: list[tuple[str, Transformer | Any]]):
        self.steps = [(name, as_transformer(module)) for name, module in steps]

    def fit(self, instances: InstanceData) -> Self:
        """
        Fit the model on the instance data.

        Parameters
        ----------
        instances : InstanceData
            Input instances to be processed by this method.

        Returns
        -------
        Self
            The fitted pipeline instance.
        """
        for _name, module in self.steps[:-1]:
            instances = module.fit_apply(instances)

        if len(self.steps) > 0:
            _, last_module = self.steps[-1]
            last_module.fit(instances)

        return self

    def apply(self, instances: InstanceData) -> InstanceData:
        """
        Apply the fitted model on the instance data.

        Parameters
        ----------
        instances : InstanceData
            Input instances to be processed by this method.

        Returns
        -------
        InstanceData
            Instance data object produced by this operation.
        """
        for _name, module in self.steps:
            instances = module.apply(instances)
        return instances

    def fit_apply(self, instances: InstanceData) -> InstanceData:
        """
        Combine fitting the transformer/estimator and applying the model to the instances.

        Parameters
        ----------
        instances : InstanceData
            Input instances to be processed by this method.

        Returns
        -------
        InstanceData
            Instance data object produced by this operation.
        """
        for _name, module in self.steps:
            instances = module.fit_apply(instances)
        return instances


def parse_steps(config: ConfigValue, output_dir: Path) -> list[tuple[str, Transformer]]:
    """
    Parse the defined pipeline steps in the configuration and return the initialized modules as a list.

    Parameters
    ----------
    config : ConfigValue
        Configuration mapping used to construct this component.
    output_dir : Path
        Directory where generated outputs are written.

    Returns
    -------
    list[tuple[str, Transformer]]
        List of (name, module) tuples for the pipeline steps.
    """
    if config.value is None:
        return []
    module_names = list(
        config.as_dict(message=f'invalid value for "steps": expected `dict`; found: {type(config)}').keys()
    )
    return [
        (
            module_name,
            parse_module(pop_field(config, module_name), output_dir),
        )
        for module_name in module_names
    ]


@config_parser(
    attributes=[
        ConfigAttribute(
            name='steps',
            type=dict[str, Transformer],
            required=True,
            description='Sequence of operations in the pipeline.',
        ),
    ]
)
def pipeline(config: ConfigValue, output_dir: Path) -> Pipeline:
    """
    Construct a scikit-learn Pipeline based on the provided configuration.

    Parameters
    ----------
    config : ConfigValue
        Configuration mapping used to construct this component.
    output_dir : Path
        Directory where generated outputs are written.

    Returns
    -------
    Pipeline
        The constructed pipeline instance.
    """
    if config.value is None:
        return Pipeline([])

    steps = parse_steps(pop_field(config, 'steps'), output_dir)

    check_is_empty(config)
    return Pipeline(steps)


class LoggingPipeline(Pipeline):
    """
    A pipeline that writes debugging output to a CSV file.

    This pipeline acts like a normal ``Pipeline``, but has a CSV file as a side effect. Depending on the settings and
    data, the CSV file may have the following columns:

    - ``batch``: if the data strategy yields multiple train/test splits, the batch value is the sequence number of the
      test set
    - ``label``: the hypothesis label

    In addition, there may be columns for the input features and output of individual steps. If the feature names are
    available (see :attr:`~lir.data.models.FeatureData.feature_names`), the columns are named ``features.NAME`` for
    input features or ``stepname.NAME`` for step output, where ``NAME`` is the feature name. For paired features, the
    index within the pair is included as well, e.g. ``features.0.NAME``. Without feature names, the columns are named
    ``features.I`` or ``stepname.I``, where ``I`` refers to the index of the feature value.

    Parameters
    ----------
    steps : list[tuple[str, Transformer | Any]]
        Ordered transformer steps executed by this pipeline.
    output_file : PathLike
        Destination file used to log intermediate pipeline output.
    include_batch_number : bool
        Whether to include the batch number in logged output.
    include_labels : bool
        Whether to include labels in logged output.
    include_fields : list[str] | None
        Additional instance fields to include in logged output.
    include_steps : list[str] | None
        Whether to include step names in logged output.
    include_input : bool, optional
        Whether to log the pipeline input (defaults to ``True`` iff it is of type :class:`~lir.FeatureData`).
    """

    def __init__(
        self,
        steps: list[tuple[str, Transformer | Any]],
        output_file: PathLike,
        include_batch_number: bool = True,
        include_labels: bool = True,
        include_fields: list[str] | None = None,
        include_steps: list[str] | None = None,
        include_input: bool | None = None,
    ):
        super().__init__(steps)
        self.output_file = Path(output_file)
        self.include_batch_number = include_batch_number
        self.include_labels = include_labels
        self.include_fields: list[str] = include_fields or []
        self.include_steps = include_steps
        self.include_input = include_input
        self.n_batches = 0

    @staticmethod
    def _add_features(csv_builder: DataFileBuilderCsv, instances: FeatureData, header_prefix: str) -> None:
        """
        Add the features of `instances` as columns to the csv builder.

        If the feature names are available, the column headers are ``prefix.name``, e.g. ``features.K39``. For
        higher-dimensional features (e.g. paired data), the features are also numbered by their other dimensions, e.g.
        ``prefix.0.name``, where ``0`` is the index within the pair. Otherwise, all columns are numbered as
        ``prefix.index``.

        Parameters
        ----------
        csv_builder : DataFileBuilderCsv
            CSV builder used to accumulate logged output.
        instances : FeatureData
            Instance data containing the features to be logged.
        header_prefix : str
            Prefix used for generated header names, typically the name of the pipeline step.
        """
        names = instances.feature_names
        if names is None:
            csv_builder.add_column(instances.features, header_prefix)
        else:
            last_dim = instances.features.ndim - 1
            csv_builder.add_column(instances.features, header_prefix, {last_dim: [f'.{name}' for name in names]})

    def apply(self, instances: InstanceData) -> InstanceData:
        """
        Apply the pipeline to the incoming instances.

        Parameters
        ----------
        instances : InstanceData
            Input instances to be processed by this method.

        Returns
        -------
        InstanceData
            Instance data object produced by this operation.
        """
        # initialize the csv builder
        write_mode = 'w' if self.n_batches == 0 else 'a'
        csv_builder = DataFileBuilderCsv(self.output_file, write_mode=write_mode)

        # add column: batch
        if self.include_batch_number:
            csv_builder.add_column(np.full((len(instances), 1), self.n_batches), 'batch')

        # add column: label
        if self.include_labels and instances.hypothesis is not None:
            csv_builder.add_column(instances.hypothesis, 'label')

        # add columns: features
        if self.include_input or (self.include_input is None and isinstance(instances, FeatureData)):
            instances = check_type(FeatureData, instances, message='expected FeatureData as pipeline input')
            self._add_features(csv_builder, instances, 'features')

        try:
            # add columns for the output of each step
            for module_name, module in self.steps:
                instances = module.apply(instances)

                if self.include_steps is None:
                    add_to_log = isinstance(instances, FeatureData)
                else:
                    add_to_log = module_name in self.include_steps

                if add_to_log:
                    instances = check_type(
                        FeatureData, instances, message=f'expected FeatureData as output of pipeline step {module_name}'
                    )
                    self._add_features(csv_builder, instances, module_name)

            # add columns for extra fields
            for field in self.include_fields:
                values = getattr(instances, field)
                if not isinstance(values, np.ndarray):
                    raise ValueError(f'expected type: np.ndarray; found: {type(values)}')
                csv_builder.add_column(values, field)

        finally:
            # write all data that we accumulated, even if some steps failed
            csv_builder.write()

        self.n_batches += 1
        return instances


@config_parser(
    reference=LoggingPipeline,
    attributes=[
        ConfigAttribute(
            name='steps',
            type=dict[str, Transformer],
            required=True,
            description='Sequence of operations in the pipeline.',
        ),
    ],
)
def logging_pipeline(config: ConfigValue, output_dir: Path) -> Pipeline:
    """
    Construct a LoggingPipeline based on the provided configuration.

    Parameters
    ----------
    config : ConfigValue
        Configuration mapping used to construct this component.
    output_dir : Path
        Directory where generated outputs are written.

    Returns
    -------
    Pipeline
        Logging pipeline configured from the provided YAML section.
    """
    if config.value is None:
        return Pipeline([])

    steps = parse_steps(pop_field(config, 'steps'), output_dir)
    default_filename = f'{config.context[-1]}.csv' if config.context else 'pipeline.csv'
    output_file = output_dir / pop_field(config, 'output_file', default=default_filename)

    return LoggingPipeline(steps, output_file, **config.as_dict())
