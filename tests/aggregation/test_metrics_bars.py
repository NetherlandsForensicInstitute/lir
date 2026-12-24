from pathlib import Path

import confidence
import numpy as np
import pytest

from lir.aggregation import AggregationData, MetricsBarPlot
from lir.aggregation.metrics_bars import parse
from lir.config import ConfigValue, YamlParseError
from lir.data.models import LLRData


@pytest.mark.parametrize(
    's,err',
    [
        # plot_params and metrics are optional; check if they can be omitted.
        ('', None),
        # plot_params is optional; check if it can be omitted.
        (
            """
            metrics:
              - cllr
              - cllr_min
              """,
            None,
        ),
        # valid configuration with plot_params and metrics.
        (
            """
            metrics:
              - cllr
              - cllr_min
            plot_params:
              ylim: [0, 1]
              xlabel: run
            """,
            None,
        ),
        # metrics may take arguments, and may be renamed in the output.
        (
            """
            metrics:
              - cllr
              - name: cllr_forensic
                method: cllr
                h1_weight: 0.9
            """,
            None,
        ),
        # invalid configuration: the metric does not take this argument.
        (
            """
            metrics:
              - method: cllr
                bogus: 0.9
            """,
            YamlParseError,
        ),
        # invalid configuration: xlabel should be an argument to plot_params, not a top-level key.
        (
            """
            metrics:
              - cllr
            xlabel: run
            """,
            YamlParseError,
        ),
    ],
)
def test_parse(s: str, err: type[BaseException] | None):
    cfg = ConfigValue.wrap([], confidence.loads(s))
    if err:
        with pytest.raises(err):
            parse(cfg, Path('/'))
    else:
        parse(cfg, Path('/'))


def test_metrics_bar_plot_handles_int_and_none(tmp_path: Path):
    llrdata = LLRData(
        features=np.array([0.5, -0.5, 1.0, -1.0]).reshape(-1, 1),
        hypothesis=np.array([1, 0, 1, 0]),
    )
    aggr = MetricsBarPlot(
        path=Path('metrics.png'),
        metrics={
            'count': lambda _: 4,
            'count_h1': lambda _: np.int64(2),
            'missing': lambda _: None,
        },
    )
    aggr.report(
        AggregationData(
            run_name='run',
            llrdata=llrdata,
            parameters={'model': 'a'},
            lrsystem=None,
            experiment_output_dir=tmp_path,
            run_output_dir=tmp_path,
        )
    )
    aggr.close()

    assert aggr.calculated_values == [[4.0, 2.0, None]]
    assert (tmp_path / 'metrics.png').is_file()
