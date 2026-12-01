import csv
import logging
from codecs import iterdecode
from pathlib import Path

import numpy as np
import requests
from requests_cache import CachedSession

from lir.data.models import DataProvider, FeatureData
from lir.splitting_strategies import RoleAssignment


LOG = logging.getLogger(__name__)

GLASS_DATA_URL = 'https://raw.githubusercontent.com/NetherlandsForensicInstitute/elemental_composition_glass/main'


class GlassData(DataProvider):
    """
    LA-ICP-MS measurements of elemental concentration from float glass.

    The measurements are from reference glass from casework, collected in the past 10 years or so.
    For more info on the DataProvider, see: https://github.com/NetherlandsForensicInstitute/elemental_composition_glass

    This data provider has a pre-defined train/test split, with a training set of three instances per source, and a test
    set of five instances per source.

    If ``cache_dir`` is not None, data are retrieved from the web as needed and stored
    locally for later use. The class :class:`requests_cache.CachedSession` from the requests library handles caching.

    Parameters
    ----------
    cache_dir : Path | str | None
        Cache directory used for storing downloaded dataset files.
    """

    def __init__(self, cache_dir: Path | str | None = None):
        self._session: requests.Session
        if cache_dir is not None:
            self._session = CachedSession(Path(cache_dir), backend='filesystem')
            LOG.debug(f'using cache location: {cache_dir}')  # type: ignore
        else:
            self._session = requests.Session()

    def _load_data(self, file: str, role: RoleAssignment) -> FeatureData:
        """
        Return a FeatureData object with features, source_ids and instance_ids.

        The data columns are:
        - id: measurement id, unique within the file
        - Item: glass fragment id, unique within the file
        - Piece: sample or measurement id, unique per the item
        - K39 Ti49 Mn55 Rb85 Sr88 Zr90 Ba137 La139 Ce140 Pb208: measured element concentrations

        Parameters
        ----------
        file : str
            Path to the input file.
        role : RoleAssignment
            Role label assigned to rows in this split.

        Returns
        -------
        FeatureData
            FeatureData object parsed from the source.
        """
        source_ids = []
        instance_ids = []
        values = []

        with self._session.get(f'{GLASS_DATA_URL}/{file}', stream=True) as response:
            reader = csv.reader(iterdecode(response.iter_lines(), encoding='utf-8'))

            # read the header
            header = next(reader, None)
            if not header or len(header) != 13:
                raise ValueError(f'{file}: missing or bad header row')

            for i, row in enumerate(reader):
                # the first measurement is at row 2, since row 1 is the header
                row_number = i + 2

                if len(row) != 13:
                    raise ValueError(f'{file}:{row_number}: expected 13 columns; found: {len(row)}')

                try:
                    source_ids.append(f'{role.value}{row[1]}')
                    instance_ids.append(f'{file}:{row_number}')
                    measurement_values = [float(v) for v in row[3:]]
                    values.append(np.array(measurement_values))
                except Exception as e:
                    raise ValueError(f'{file}:{row_number}: parse error: {e}')

        return FeatureData(
            features=np.array(values),
            feature_names=header[3:],
            source_ids=np.array(source_ids),
            instance_ids=np.array(instance_ids),  # type: ignore
            role_assignments=np.array([role.value] * len(values)),  # type: ignore
        )

    def get_instances(self) -> FeatureData:
        """
        Return data with pre-defined assignments of training data and test data.

        The training data is read from `training.csv` and has three instances (replicates) per source.
        The test data is read from `duplo.csv` and `triplo.csv` and has a total of five instances per source.

        The features are elemental concentrations on a log_10 basis, and normalized to Si.
        The elements are: K39, Ti49, Mn55, Rb85, Sr88, Zr90, Ba137, La139, Ce140, Pb208

        The source_ids are unique identifiers of a glass particle. Each particle is from a different reference window.
        An instance is a replicate measurement on a glass particle. Source ids are prefixed with the role assignment,
        e.g. 'test123' and 'train123'. The ids 'test123' and 'train123' refer to different glass particles (and
        therefore different reference windows).

        The instance_ids values of an instance are a concatenation of the filename and a row number,
        e.g. "training.csv:22".

        The data are returned as a FeatureData object with the following properties:
        - features: an (n, 10) array of feature values
        - source_ids: a 1d array of source ids (str)
        - instance_ids: a 1d array of unique instance ids (str)
        - role_assignments: a 1d array of role assignments (values "train" or "test")

        Returns
        -------
        FeatureData
            FeatureData object parsed from the source.
        """
        training_data = self._load_data('training.csv', RoleAssignment.TRAIN)
        duplo = self._load_data('duplo.csv', RoleAssignment.TEST)
        triplo = self._load_data('triplo.csv', RoleAssignment.TEST)

        return training_data + duplo + triplo
