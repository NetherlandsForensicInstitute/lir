import logging
from enum import Enum
from functools import partial
from pathlib import Path

from lir.aggregation import Aggregation, AggregationData
from lir.config import ConfigValue, config_parser
from lir.config.aggregation import parse_aggregations
from lir.config.base import ConfigAttribute
from lir.data.models import get_instances_by_category
from lir.util import check_is_enum_option, check_not_none


LOG = logging.getLogger(__name__)


class AggregationLevel(Enum):
    """
    The level at which a :class:`~lir.aggregation.SubsetAggregation` writes the output of its category subsets.

    This determines the output directories that the wrapped aggregation method receives, and therefore where its
    output is written. The wrapped method does not need to be aware of categorization at all.

    EXPERIMENT
        Output is written to a subdirectory, named after the category field, of the experiment output directory.
    RUN
        Output is written to a subdirectory, named after the category field, of the run output directory.
    """

    EXPERIMENT = 'experiment'
    RUN = 'run'


class SubsetAggregation(Aggregation):
    """
    Aggregation method that manages data categorization.

    This aggregation relies on a set of other aggregation methods which are called once for each category for each run.
    The `category_field` parameter refers to an attribute in the input data. It must be available as a numpy array of
    the same length as the number of instances, and its values are the categories of the instances.

    The :class:`~lir.aggregation.AggregationData` attributes are adjusted accordingly:

    - `llrdata` contains only instances of a single category.
    - `lrsystem` is unchanged.
    - `parameters` is modified to include the category field/value pair.
    - `run_name` is modified to include the category key/value pair, to make it unique within an experiment, even across
      categories.
    - `experiment_output_dir` is modified to a subdirectory named after the category field, either within the
      experiment output directory or within the run output directory, depending on `aggregation_level`.
    - `run_output_dir` is modified to be unique within an experiment, even across categories.

    Because only the output directories are adjusted, any aggregation method, including user-defined ones, can be used
    without modification: it simply writes to the directories it is given.

    In a configuration file, the aggregation is used in the ``output`` section, and is referred to as `by_category`.
    Example of use:

    .. code-block:: yaml

        experiment:
          [...]
          output:
            by_category:
              category_field: my_category
              aggregation_level: experiment
              output:
                - metrics_csv

    Parameters
    ----------
    aggregation_method : Aggregation
        A list of methods to aggregate results by category.
    category_field : str
        The name of the category field.
    aggregation_level : AggregationLevel, optional
        The level at which the category subsets are aggregated, determining where their output is written. Defaults to
        :attr:`AggregationLevel.EXPERIMENT`.
    """

    def __init__(
        self,
        aggregation_method: Aggregation,
        category_field: str,
        aggregation_level: AggregationLevel = AggregationLevel.EXPERIMENT,
    ):
        self.aggregation_method = aggregation_method
        self.category_field = category_field
        self.aggregation_level = aggregation_level

    def report(self, data: AggregationData) -> None:
        """
        Report that new results are available.

        The data are categorized into subsets and forwarded to the actual aggregation method.

        Parameters
        ----------
        data : AggregationData
            The aggregated data to be reported.
        """
        # the category subsets share a subdirectory, named after the category field, of either the experiment or the
        # run output directory, depending on the aggregation level
        base_experiment_dir = (
            data.experiment_output_dir if self.aggregation_level == AggregationLevel.EXPERIMENT else data.run_output_dir
        )
        run_name_prefix = f'{data.run_name}_' if data.run_name else ''
        for category, subset in get_instances_by_category(check_not_none(data.llrdata), self.category_field):
            category_str = '_'.join(str(v) for v in category.reshape(-1))
            run_name = f'{run_name_prefix}{category_str}'

            category_data = data._replace(
                llrdata=subset,
                parameters=data.parameters | {self.category_field: category_str},
                run_name=run_name,
                experiment_output_dir=base_experiment_dir / self.category_field,
                run_output_dir=data.run_output_dir / f'{self.category_field}={category_str}',
            )

            self.aggregation_method.report(category_data)

    def close(self) -> None:
        """Close all subset aggregation methods."""
        self.aggregation_method.close()


@config_parser(
    attributes=[
        ConfigAttribute('category_field', str, required=True),
        ConfigAttribute(
            'aggregation_level',
            str,
            default=AggregationLevel.EXPERIMENT.value,
            description='The level at which the category subsets are aggregated: `experiment` or `run`.',
        ),
        ConfigAttribute('output', list[Aggregation], required=True),
    ]
)
def subset_aggregation(config: ConfigValue, output_dir: Path) -> SubsetAggregation:
    """
    Parse a configuration section for a categorized subset aggregation.

    See also: :class:`~lir.aggregation.SubsetAggregation`

    Parameters
    ----------
    config : ConfigValue
        Configuration section.
    output_dir : Path
        Output directory.

    Returns
    -------
    SubsetAggregation
        Parsed subset aggregation object.
    """
    with config:
        category_field = config.pop_field('category_field', validate_type=str)
        aggregation_level = AggregationLevel(
            config.pop_field(
                'aggregation_level',
                default=AggregationLevel.EXPERIMENT.value,
                validate=partial(check_is_enum_option, AggregationLevel),
            )
        )
        aggregation = parse_aggregations(config.pop('output'), output_dir)

        return SubsetAggregation(aggregation, category_field, aggregation_level)
