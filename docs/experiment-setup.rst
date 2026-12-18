Setting up an experiment
========================

This page shows how to write an experiment setup using LiR.

Before you begin, make sure you have a working `lir command`_.

Experiments are defined in an experiment setup file. For a quick start, use one of the `examples`_.

An experiment setup file is a YAML file with at least the ``experiments`` property that lists the experiments, and the
``output_path`` property:

.. code-block:: yaml

    output_path: ./output  # this is where generated output is saved
    experiments:
      - ... definition of experiment 1 ...
      - ... definition of experiment 2 ...

LiR uses the ``confidence`` package for parsing YAML files. Refer to the :doc:`yaml-configuration` page for an
overview of the structure of a YAML configuration and the extra features that the package provides, such as
``${...}`` references and dotted keys, and to its `documentation`_ for the full details! In particular, you may use
the ``timestamp`` variable to substitute the current date and time in the YAML configuration, for example:

.. code-block:: yaml

    output_path: ./${timestamp}_output  # this is where generated output is saved
    experiments:
      - ... definition of experiment 1 ...
      - ... definition of experiment 2 ...

.. _lir command: index.html
.. _examples: lrsystem_yaml.html
.. _documentation: https://github.com/NetherlandsForensicInstitute/confidence


Experiment definition
---------------------

An experiment definition has all the configuration required to run an experiment. There are several ways to set up an
experiment, but the most simple strategy is to use a single LR system and run it. This is the ``single_run`` strategy.
Below is a fully working example:

.. literalinclude:: snippets/minimal-single-run.yaml
    :language: yaml

Every experiment configuration has a ``strategy`` property, which defines the type of experiment, and also which
configuration settings are required. Our ``single_run`` setup has three main sections:

- ``data``, which defines the dataset (``provider``) and how it is split into training and test data (``splits``);
- ``lrsystem``, which defines the LR system; and
- ``output``, which specifies the required output.

More advanced `strategies`_, such as the ``grid`` strategy and the ``optuna`` strategy, are extensions of this. They
can evaluate a range of LR systems for model selection, sensitivity analyses, or hyperparameter optimization.

.. _strategies: reference.html#experiment-strategies

For now, we'll stick with the ``single_run`` strategy. Save this setup to a file named ``minimal-single-run.yaml`` and
run it as:

.. code-block:: shell

    lir minimal-single-run.yaml

This will:

- load data from a CSV file;
- split the data randomly into a training set and a test set;
- train the LR system on the training set;
- apply the LR system on the test set;
- calculate the CLLR and the CLLR_min on the test set.

Results are written to the directory in ``output_path``.

By default, a detailed log file is written to ``output_path/log.txt``. In addition, the experiment setup file is
copied to ``output_path/config.yaml``, and system and package version information (such as the version and commit
hash of LiR itself) is written to ``output_path/versions.yaml``, so that each result can be traced back to the code
that produced it. The latter can be disabled with ``include_versions_in_output: false`` in the experiment setup.

Within ``output_path``, a directory is created with the same name as the experiment. In the above example,
the experiment only has a single run, but other experiment strategies may have multiple. In that case, a separate
directory is created for each run, with the following files:

- ``data.yaml``: the data organization that was used for the run;
- ``lrsystem.yaml``: the LR system setup that was used for the run.

Additionally, we expect to find the output specified in the ``output`` section. After running the example, the full
directory listing is as follows.

.. jupyter-execute::
    :hide-code:

    import tempfile
    import glob
    import os
    import lir.main

    def run_and_list_directory(setup_file: str):
        with tempfile.TemporaryDirectory() as tmpdirname:
            lir.main.main([setup_file, '--set', f'output_path={tmpdirname}'])
            for filename in glob.glob(f'{tmpdirname}/**', recursive=True):
                shortname = filename[len(tmpdirname)+1:]
                if not shortname:
                    pass  # do not print the root
                elif os.path.isdir(filename):
                    print(f'{shortname}/')
                else:
                    print(shortname)

    run_and_list_directory('docs/snippets/minimal-single-run.yaml')


Data organization
-----------------

The `data provider`_ delivers the dataset. The organization depends somewhat on whether the LR system is
**common source** or **specific source**. Generally, the attributes are:

- **hypothesis:** The hypothesis labels of the instances, as a 1-dimensional array with one value per instance, can be
    either 0 or 1. This attribute may be provided by the data provider, or derived at a later stage, particularly if the
    data are individual instances that are paired later to be used in a common source system.
- **source_ids:** The identifiers of all sources that contributed to the instances. Each instance is from a single
    source, except if it is a pair, in which case it has two sources. This attribute is not used once hypothesis labels
    are available.
- **features:** Numerical values that characterize the instances, used to calculate an LR. This attribute may be derived
    at a later stage, for example from media such as text in case of authorship analysis.
- **instance_ids:** Optional attribute, used to identify instances. This attribute is mostly useful for debugging.
- **role_assignments:** Optional attribute, used to prescribe which instances should be used for training/testing. To be
    used with a predefined train/test split (e.g. :class:`~lir.splitting_strategies.PredefinedTrainTestSplit`).
- **fold_assignments:** Optional attribute, used to prescribe how cross-validation should be applied. To be used
    with predefined cross-validation (e.g. :class:`~lir.splitting_strategies.PredefinedCrossValidation`).

In a YAML setup, the data provider has at least the ``method`` property, and any other property is passed
as a parameter of the data provision method.

In evaluative settings, the data provider delivers **labeled data**. In the setup above, that means that the instances
include **source ids**. We don't have hypothesis labels yet, because we evaluate the instances only after pairing them.

We could substitute the glass data for another data provider. Let's try synthesized data:

.. code-block:: yaml

    provider:
      method: synthesized_normal_multiclass  # for a comparative evaluation, we use the multiclass variant
      seed: 0                    # the random seed
      population:
        size: 100                # the number of sources
        instances_per_source: 2  # the number of instances that are drawn for each source
      dimensions:
        - mean: 0                # the average true value of all sources
          std: 1                 # the standard deviation of the true value of all sources
          error_std: 1           # the standard deviation of the measurement error

In the ``single_run`` example above, we used a train/test split (``train_test_sources``) to split the data into a
training set and a test set. This is fine if you have plenty of data, but other `splitting strategies`_ use the data more
efficiently. We could instead use `cross validation`_:

.. _cross validation: https://en.wikipedia.org/wiki/Cross-validation_(statistics)

.. code-block:: yaml

    splits:
      strategy: cross_validation_sources
      folds: 5

Now, if we run the experiment again, the system will be trained and applied five times, on different subsets. The five
test sets are merged and we can calculate the metrics on the full dataset!

In some cases, we want full control over which instances are used for training and which ones end up in the test set.
In that case, the train/test roles are assigned by the data provider, and we can use the predefined splitting strategies
``predefined_train_test`` or ``predefined_cross_validation``.

.. code-block:: yaml

    data:
      setup: splits
      provider:
        method: glass
        cache_dir: .glass-data
      splits:
        strategy: predefined_train_test

Both the ``splits`` and the ``inference`` setup support an optional ``filter`` key. The filter is a transformer whose
``apply()`` method is called without ``fit()`` and which may change the number of instances. In the ``splits`` setup it
is applied to the raw data before splitting; in the ``inference`` setup it is applied to the training and the
inference data separately. For example, to keep only the first five instances of each dataset:

.. code-block:: yaml

    data:
      setup: inference
      training: {...}   # any data provider configuration
      inference: {...}  # any data provider configuration
      filter:
        method: select_instances
        indices:
          - 0-4

.. _data provider: reference.html#data-providers
.. _splitting strategies: reference.html#data-strategies

So far, we assumed that the instances are paired by the LR system. The data provider delivers source ids, but not
hypothesis labels. If the instances are not paired, and the data provider delivers hypothesis labels, we also need to
choose our splitting strategy differently. Applicable data strategies are ``train_test_instances`` and ``cross_validation_instances``. See
the setup file ``specific_source_evaluation.yaml`` in the ``examples`` folder for a fully working example.


LR systems
----------

The LR system section defines the LR system. There are various `architectures`_, and the architecture as well as the
processing modules should support the input data.

In the experiment setup example above, we used the ``score_based`` architecture. That means that we can specify a
preprocessing method, a pairing method, and a comparing method.

Preprocessing is done on the individual instances. The `pairing method`_ governs how instances are combined into pairs.
Comparing is done after pairing and should involve calculating LLRs.

Both the preprocessing and the comparing methods are `modules`_ that transform the data, but *never* change the number
of instances or the order of the instances. The ``pipeline`` module can be used to arrange a sequence of modules.

.. _architectures: reference.html#lr-system-architecture
.. _modules: reference.html#lr-system-modules
.. _pairing method: reference.html#pairing-methods

Above, our preprocessing was done by the scaler. The **shortest** way to write this in the setup is as follows.

.. code-block:: yaml

    lrsystem:
      architecture: score_based
      preprocessing: standard_scaler
      ...

However, if we need to pass additional **parameters** to the scaler, we use the standard form.

.. code-block:: yaml

    lrsystem:
      architecture: score_based
      preprocessing:
        method: standard_scaler
        with_mean: True
        with_std: True
      ...

In this form, the ``method`` specifies the module, and any other fields are passed as parameters to the module on
initialization.

Still, we may not be satisfied, because we want to use more than one module for preprocessing. So, we create a pipeline.

.. code-block:: yaml

    lrsystem:
      architecture: score_based
      preprocessing:
        method: pipeline
        steps:
          imputer: sklearn.impute.SimpleImputer
          scaler:
            method: standard_scaler
            with_mean: True
            with_std: True
      ...

Output
------

The output section declares how to aggregate the results from the test set.


Hyperparameters and data parameters
-----------------------------------

`Experiments`_ that involve multiple runs have a ``lrsystem_parameters`` or a ``data_parameters`` section.

.. _Experiments: reference.html#experiment-strategies

For example, the ``grid`` strategy runs the LR system for each combination of hyperparameter values.
The ``optuna`` strategy runs the LR system a fixed number of times, while trying to optimize parameter values.


Model selection
^^^^^^^^^^^^^^^

In the ``single_run`` example, we have a fully working LR system that uses logistic regression to calculate LRs. Let's
say we want to try other LR calculation methods as well, and compare the results. To make this work, we use the same
"baseline LR system", but make two modifications to the experiment:

- replace the ``single_run`` strategy by the ``grid`` strategy; and
- define a hyperparameter for the LR calculation method.

.. literalinclude:: snippets/model-selection.yaml
    :language: yaml
    :emphasize-lines: 3-4,43-49

This will run the LR system three times, once for each LR calculation method. All metrics are collected in
``metrics.csv`` and its contents are the following.

.. jupyter-execute::
    :hide-code:

    with tempfile.TemporaryDirectory() as tmpdirname:
        lir.main.main(['docs/snippets/model-selection.yaml', '--set', f'output_path={tmpdirname}'])
        with open(f'{tmpdirname}/my_model_selection_exp/metrics.csv', 'r') as f:
            print(f.read())



Sensitivity analysis
^^^^^^^^^^^^^^^^^^^^

We may also want to know how well the LR system is able to cope with few data points.

Therefore, the CSV reader has the argument ``head`` to read only the first ``n`` instances. We are going to use that
argument to vary the amount of input data. This is similar to the model selection setup, but since
we vary the input data, we use ``data_parameters`` instead of ``lrsystem_parameters``, like so:

.. literalinclude:: snippets/sensitivity-analysis.yaml
    :language: yaml
    :emphasize-lines: 3,17,44-52

Again, this generates the results for the different data sizes, and metrics are collected in ``metrics.csv``.

.. jupyter-execute::
    :hide-code:

    with tempfile.TemporaryDirectory() as tmpdirname:
        lir.main.main(['docs/snippets/sensitivity-analysis.yaml', '--set', f'output_path={tmpdirname}'])
        with open(f'{tmpdirname}/my_sensitivity_exp/metrics.csv', 'r') as f:
            print(f.read())


Advanced use of parameters
^^^^^^^^^^^^^^^^^^^^^^^^^^

So far, we only used categorical parameters. There are `other types of parameters`_, such as numerical parameters,
cluster parameters or constants.

In the sensitivity analysis, the data size (``provider.head``) is implicitly understood to be a categorical parameter.
We may instead use a numerical variable, which yields the exact same results:

.. literalinclude:: snippets/sensitivity-analysis-numerical.yaml
    :language: yaml
    :emphasize-lines: 45-48

In the examples above, the parameters are automatically recognized to be categorical or numerical. However, we can also
explicitly specify the parameter type. The following is equivalent to the above.

.. code-block:: yaml
    :emphasize-lines: 2

    lrsystem_parameters:
      - path: comparing.steps.to_llr
        type: categorical
        options:
          - logistic_calibrator
          - method: kde
            bandwidth: silverman
          - isotonic_calibrator

In most cases, the ``type`` property can be omitted, but it may be necessary when using custom parameter types.

.. _other types of parameters: reference.html#lrsystem_parameters

Selecting combinations of options
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``grid`` strategy runs the LR system for each combination of LR system parameter options and data parameter options.
Some combinations may be invalid or uninteresting, for example when a certain combination of parameters is not
supported. The fields ``lrsystem_parameter_rules`` and ``data_parameter_rules`` can be used to include or exclude
specific combinations of options.

A rule consists of an ``options`` list and an ``action``. A rule applies to the parameters of its own field: a rule in
``lrsystem_parameter_rules`` has one entry per parameter in ``lrsystem_parameters``, and a rule in
``data_parameter_rules`` has one entry per parameter in ``data_parameters``, in the order the parameters are defined
there. An entry is either the name of an option, or the wildcard ``*`` that matches any option. A rule cannot combine
options of an LR system parameter with options of a data parameter.

Option names are strings, but numbers and booleans are accepted as well. An option whose name is exactly equal to the
rule option is selected first; if multiple options share that name, the rule is rejected as ambiguous. Otherwise,
numbers are compared numerically with the option names, which allows the generated name of a floating-point option to
have more digits (``0.3`` matches the option named ``0.30000000000000004``, for example). An unquoted ``true`` or
``false`` refers to the option named ``True`` or ``False``, while a quoted ``'true'`` or ``'false'`` is the name of a
string option. An option whose name is numerically equal to a numeric rule option is preferred over an option that
only matches within the floating-point tolerance; if a numeric rule option matches multiple option names exactly, or
multiple options within the tolerance when no exact match exists, it is rejected as ambiguous. Values without a
fractional part are compared exactly, so the tolerance only applies when at least one of the values has a fractional
part. A rule entry always refers to an option name, not to the option's value. Complex options (mappings or lists) are
referred to by their ``option_name`` if one is declared, or otherwise by a generated name of the form ``option0``,
``option1``, and so on. The ``action`` is a boolean that determines whether the matching combinations are included
(``true``) or excluded (``false``) in the grid.

Rules are evaluated in order, and the last rule that matches a combination determines its action. Combinations that
no rule matches are included by default. A rule set that excludes every combination is rejected as a configuration
error, because the experiment would then have no runs. The same applies when a parameter defines an empty ``options``
list. The wildcard must be quoted (``'*'``), because YAML interprets an unquoted ``*`` as an alias.

The examples below show only the fields that are relevant to the rules; the ``data``, ``output`` and other unrelated
fields of the experiment are omitted.

.. code-block:: yaml

    experiments:
      - name: model_selection
        strategy: grid
        lrsystem: ${lrsystem}
        lrsystem_parameters:
          - path: comparing.steps.score
            options:
              - manhattan_distance
              - euclidean_distance
          - path: comparing.steps.to_llr
            options:
              - logistic_calibrator
              - isotonic_calibrator
        lrsystem_parameter_rules:
          - options: [euclidean_distance, isotonic_calibrator]
            action: false

Here, ``${lrsystem}`` refers to a top-level ``lrsystem`` section, as in the files under ``examples/``. The LR system
itself is the one from the model selection example above; that example defines it inside the experiment, so it must be
defined at the top level to be referenced here. This setup runs the LR system for all combinations of distance measure
and calibration method, except for the combination of ``euclidean_distance`` with ``isotonic_calibrator``.

To include only specific combinations, first exclude all combinations, and then include the desired ones. For
example, the following data parameter fields keep only a data size of ``100``:

.. code-block:: yaml

    data_parameters:
      - path: provider.head
        options:
          - 100
          - 600
    data_parameter_rules:
      - options: ['*']
        action: false
      - options: [100]
        action: true

A rule has exactly one entry per parameter, so excluding all combinations of the two LR system parameters of the first
example in this section requires a wildcard for each of them: ``options: ['*', '*']``.
