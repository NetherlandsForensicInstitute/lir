from abc import ABC, abstractmethod
from numbers import Number
from typing import Any

import numpy as np

from lir.config.base import ConfigAttribute
from lir.data.models import FeatureData, InstanceData, PairedFeatureData, concatenate_instances
from lir.util import check_type


class PairingMethod(ABC):
    """
    Base class for pairing methods.

    A pairing method should implement the `pair()` function.
    """

    @abstractmethod
    def pair(
        self,
        instances: InstanceData,
        n_trace_instances: int = 1,
        n_ref_instances: int = 1,
    ) -> PairedFeatureData:
        """
        Take instances as input, and return pairs.

        A pair may be a pair of sources, with multiple instances per source.

        The returned features have dimensions ``(p, i, ...)`` where the first dimension is the pairs, the second
        dimension is the instances, and subsequent dimensions are the features.
        If the input has labels, the returned labels are an array of source labels, one label per pair, where the labels
        are 0=different source, 1=same source.
        Any other attributes are combined into tuples.

        Parameters
        ----------
        instances : InstanceData
            Input instances to be processed by this method.
        n_trace_instances : int
            Number of trace instances to include in each pairing.
        n_ref_instances : int
            Number of reference instances to include in each pairing.

        Returns
        -------
        PairedFeatureData
            PairedFeatureData object containing the constructed pairs.
        """
        raise NotImplementedError


class SourcePairing(PairingMethod):
    """
    Construct pairs of sources (i.e. classes) from an array of instances.

    While pairing at instance level results in pairs of instances, some same-source and some different-source, pairing
    at source level results in pairing of multiple instances of source A against multiple instances of source B, where A
    and B can be same-source or different-source.

    Parameters
    ----------
    same_source_limit : int | None
        Limit for the number or fraction of same-source pairs.
    different_source_limit : int | None
        Limit for the number or fraction of different-source pairs.
    ratio_limit : float | None
        Maximum allowed ratio between same-source and different-source pairs.
    seed : Any | int
        Random seed controlling stochastic behaviour for reproducible results.
    """

    __config_attributes__ = [
        ConfigAttribute(name='same_source_limit', type=int, required=False),
        ConfigAttribute(name='different_source_limit', type=int, required=False),
        ConfigAttribute(name='ratio_limit', type=Number, required=False),
        ConfigAttribute(name='seed', type=int, required=False),
    ]

    def __init__(
        self,
        same_source_limit: int | None = None,
        different_source_limit: int | None = None,
        ratio_limit: float | None = None,
        seed: Any | int = None,
    ):
        self._ss_limit = same_source_limit
        self._ds_limit = different_source_limit
        self._ratio_limit = ratio_limit
        self._seed = seed
        self.__rng: np.random.Generator | None = None

    @property
    def rng(self) -> np.random.Generator:
        """
        Obtain a random number generator using a provided seed.

        Returns
        -------
        np.random.Generator
            Random number generator initialized from the configured seed.
        """
        if not self.__rng:
            self.__rng = np.random.default_rng(seed=self._seed)
        return self.__rng

    def _get_random_subset(self, size: int, instances: FeatureData) -> FeatureData | None:
        if len(instances) < size:
            return None  # not enough data to generate a sufficiently large subset

        idx = self.rng.choice(np.arange(len(instances)), size, replace=False)
        return instances[idx]

    def _construct_array(
        self,
        source_pairs: np.ndarray,
        instances: FeatureData,
        n_trace_instances: int,
        n_ref_instances: int,
    ) -> PairedFeatureData | None:
        result_features: list[FeatureData] = []
        source_instances: dict[Any, FeatureData] = {}

        def instances_of_source(source_id: Any) -> FeatureData:
            # Similar to instances[instances.source_ids == source_id], but caches to avoid repeated filtering of the
            # same source.
            if source_id not in source_instances:
                source_instances[source_id] = instances[instances.source_ids == source_id]
            return source_instances[source_id]

        for trace_source_id, ref_source_id in source_pairs:
            pair_source_ids = np.array([[trace_source_id, ref_source_id]])
            if trace_source_id == ref_source_id:
                # construct a same-source pair
                pair_instances = self._get_random_subset(
                    n_trace_instances + n_ref_instances,
                    instances_of_source(trace_source_id),
                )
                if pair_instances is not None:
                    pair_instances = pair_instances.replace(source_ids=None)
                    result_features.append(
                        pair_instances.apply(np.expand_dims, axis=0).replace(
                            hypothesis=np.ones(1), source_ids=pair_source_ids
                        )
                    )
            else:
                # construct a different-source pair
                trace_instances = self._get_random_subset(
                    n_trace_instances,
                    instances_of_source(trace_source_id),
                )
                ref_instances = self._get_random_subset(
                    n_ref_instances,
                    instances_of_source(ref_source_id),
                )
                if trace_instances and ref_instances:
                    pair_instances = (trace_instances + ref_instances).replace(source_ids=None)
                    result_features.append(
                        pair_instances.apply(np.expand_dims, axis=0).replace(
                            hypothesis=np.zeros(1), source_ids=pair_source_ids
                        )
                    )

        if result_features:
            paired_features = concatenate_instances(*result_features)
            return paired_features.replace_as(
                PairedFeatureData,
                n_trace_instances=n_trace_instances,
                n_ref_instances=n_ref_instances,
                feature_names=instances.feature_names,
            )
        else:
            # construct an empty set of pairs
            target_shape = (0, n_trace_instances + n_ref_instances) + instances.features.shape[1:]
            return PairedFeatureData(
                n_trace_instances=n_trace_instances,
                n_ref_instances=n_ref_instances,
                features=np.empty(target_shape),
                feature_names=instances.feature_names,
                hypothesis=np.array([]),
            )

    def pair(
        self,
        instances: InstanceData,
        n_trace_instances: int = 1,
        n_ref_instances: int = 1,
    ) -> PairedFeatureData:
        """
        Pair sources.

        Takes a FeatureData object that contains instances.
        Returns pairs as a PairedFeatureData object.

        The input is expected to have source_ids, that govern how pairs are compiled.
        The input instances may be used in a pair, either as a trace instance or as a reference instance.

        Parameters
        ----------
        instances : InstanceData
            Input instances to be processed by this method.
        n_trace_instances : int
            Number of trace instances to include in each pairing.
        n_ref_instances : int
            Number of reference instances to include in each pairing.

        Returns
        -------
        PairedFeatureData
            PairedFeatureData object containing the constructed pairs.
        """
        instances = check_type(FeatureData, instances)

        if instances.source_ids is None:
            raise ValueError('pairing requires source_ids')

        self.__rng = None
        unique_source_ids = np.unique(instances.source_ids)

        source_pairing = np.array(np.meshgrid(unique_source_ids, unique_source_ids)).T.reshape(
            -1, 2
        )  # generate all possible pairs
        rows_same = source_pairing[:, 0] == source_pairing[:, 1]
        rows_diff = source_pairing[:, 0] < source_pairing[:, 1]

        same_source_pairs = source_pairing[rows_same]
        different_source_pairs = source_pairing[rows_diff]

        # reduce the number of same source pairs, if necessary
        if self._ss_limit is not None and np.sum(rows_same) > self._ss_limit:
            same_source_pairs = self.rng.choice(same_source_pairs, self._ss_limit, replace=False)

        ss_paired_data = self._construct_array(
            same_source_pairs,
            instances,
            n_trace_instances,
            n_ref_instances,
        )

        # reduce the number of different source pairs, if necessary
        n_ds_pairs = int(
            min(
                x
                for x in [
                    len(ss_paired_data) * self._ratio_limit if ss_paired_data and self._ratio_limit else None,
                    self._ds_limit,
                    different_source_pairs.shape[0],
                ]
                if x is not None
            )
        )

        if n_ds_pairs < different_source_pairs.shape[0]:
            different_source_pairs = self.rng.choice(different_source_pairs, n_ds_pairs, replace=False)

        ds_paired_data = self._construct_array(
            different_source_pairs,
            instances,
            n_trace_instances,
            n_ref_instances,
        )

        paired_data = [subset for subset in [ss_paired_data, ds_paired_data] if subset]
        if paired_data:
            return concatenate_instances(*paired_data)
        else:
            features = np.zeros((0, n_trace_instances + n_ref_instances) + instances.features.shape[1:])
            hypothesis = np.zeros((0,))
            return PairedFeatureData(
                features=features,
                hypothesis=hypothesis,
                feature_names=instances.feature_names,
                n_trace_instances=n_trace_instances,
                n_ref_instances=n_ref_instances,
            )


class InstancePairing(PairingMethod):
    """
    Construct pairs from a set of instances.

    Note that this pairing method may cause performance problems with large datasets, even if the number of instances in
    the output is limited.

    The ratio is ``ds pairs / ss pairs``. The number of ds pairs will not exceed ``ratio_limit * ss pairs``. If both
    ``ratio_limit`` and ``same_source_limit``/``different_source_limit`` are specified, the number of pairs is chosen
    such that the ratio_limit is preserved and the limit(s) are not exceeded, while taking as many pairs as possible
    within these constraints.

    Parameters
    ----------
    same_source_limit : int | None
        Limit for the number or fraction of same-source pairs.
    different_source_limit : int | None
        Limit for the number or fraction of different-source pairs.
    ratio_limit : float | None
        Maximum allowed ratio between same-source and different-source pairs.
    seed : int | None
        Random seed controlling stochastic behaviour for reproducible results.
    """

    __config_attributes__ = [
        ConfigAttribute(name='same_source_limit', type=int, required=False),
        ConfigAttribute(name='different_source_limit', type=int, required=False),
        ConfigAttribute(name='ratio_limit', type=Number, required=False),
        ConfigAttribute(name='seed', type=int, required=False),
    ]

    def __init__(
        self,
        same_source_limit: int | None = None,
        different_source_limit: int | None = None,
        ratio_limit: float | None = None,
        seed: int | None = None,
    ) -> None:
        self._ss_limit = same_source_limit
        self._ds_limit = different_source_limit
        self._ratio_limit = ratio_limit
        self._seed = seed
        self.__rng: np.random.Generator | None = None

    @property
    def rng(self) -> np.random.Generator:
        """
        Obtain a random number generator using a provided seed.

        Returns
        -------
        np.random.Generator
            Random number generator initialized from the configured seed.
        """
        if not self.__rng:
            self.__rng = np.random.default_rng(seed=self._seed)
        return self.__rng

    def pair(
        self,
        instances: InstanceData,
        n_trace_instances: int = 1,
        n_ref_instances: int = 1,
    ) -> PairedFeatureData:
        """
        Construct pairs.

        Parameters
        ----------
        instances : InstanceData
            Input instances to be processed by this method.
        n_trace_instances : int
            Number of trace instances to include in each pairing.
        n_ref_instances : int
            Number of reference instances to include in each pairing.

        Returns
        -------
        PairedFeatureData
            PairedFeatureData object containing the constructed pairs.
        """
        instances = check_type(FeatureData, instances)
        if instances.source_ids is None:
            raise ValueError('pairing requires source_ids')

        if n_trace_instances != 1:
            raise ValueError(f'invalid values for `n_trace_instances`; expected: 1; found: {n_trace_instances}')
        if n_ref_instances != 1:
            raise ValueError(f'invalid values for `n_ref_instances`; expected: 1; found: {n_ref_instances}')

        self.__rng = None
        pairing = np.array(np.meshgrid(np.arange(len(instances)), np.arange(len(instances)))).T.reshape(
            -1, 2
        )  # generate all possible pairs
        same_source = instances.source_ids[pairing[:, 0]] == instances.source_ids[pairing[:, 1]]

        rows_same = np.where((pairing[:, 0] < pairing[:, 1]) & same_source)[
            0
        ]  # pairs with different id and same source
        rows_diff = np.where((pairing[:, 0] < pairing[:, 1]) & ~same_source)[
            0
        ]  # pairs with different id and different source

        if self._ss_limit is not None and rows_same.size > self._ss_limit:
            rows_same = self.rng.choice(rows_same, self._ss_limit, replace=False)

        n_ds_pairs = min(
            x
            for x in [
                rows_same.size * self._ratio_limit if self._ratio_limit else None,
                self._ds_limit,
                rows_diff.size,
            ]
            if x is not None
        )

        if n_ds_pairs < rows_diff.size:
            rows_diff = self.rng.choice(rows_diff, int(n_ds_pairs), replace=False)

        pairing = np.concatenate([pairing[rows_same, :], pairing[rows_diff, :]])
        pair_labels = np.concatenate([np.ones_like(rows_same), np.zeros_like(rows_diff)])

        # combine features by adding an extra dimension
        paired_data = instances[pairing[:, 0]].combine(instances[pairing[:, 1]], np.stack, axis=1)

        # apply the new labels: 1=same_source versus 0=different_source
        return paired_data.replace_as(
            PairedFeatureData,
            hypothesis=pair_labels,
            instance_indices=pairing,
            n_trace_instances=1,
            n_ref_instances=1,
            feature_names=instances.feature_names,
        )
