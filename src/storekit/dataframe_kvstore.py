from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import tensorstore as ts
from tqdm.auto import tqdm

from .base_kvstore import BaseKVStore
from .utils import (
    _interpret_path_str,
    _path_to_cloudfiles,
    choose_spec,
)


def _bytes_per_element(dtypes: Union[dict, pd.Series, pd.DataFrame]) -> dict:
    """Returns a dictionary mapping column names to the number of bytes per element."""
    if isinstance(dtypes, pd.DataFrame):
        dtypes = dtypes.dtypes
    return {col: np.dtype(dtype).itemsize for col, dtype in dtypes.items()}


def _bytes_per_row(dtypes: Union[dict, pd.Series]) -> int:
    bytes_per_element = _bytes_per_element(dtypes)
    total = 0
    for _, n_bytes in bytes_per_element.items():
        total += n_bytes
    return total


class DataFrameKVStore(BaseKVStore):
    def __init__(self, path: Union[str, Path], verbose: bool = False):
        super().__init__(path, verbose)
        self.dtypes = self._read_dtypes()
        self.columns = list(self.dtypes.keys())
        self._n_bytes_per_element = {
            col: np.dtype(dtype).itemsize for col, dtype in self.dtypes.items()
        }

    def __repr__(self):
        return f"DataFrameTensorStore(path={self.path}, n_columns={len(self.columns)})"

    def _read_dtypes(self) -> dict:
        if self.cloudfiles.exists("dtypes.json"):
            dtypes = self.cloudfiles.get_json("dtypes.json")
            dtypes = {key: np.dtype(value) for key, value in dtypes.items()}
        else:
            raise FileNotFoundError(f"Dtypes file not found at {self.path}/dtypes.json")
        return {key: np.dtype(value) for key, value in dtypes.items()}

    def write_dataframe(
        self,
        dataframe: pd.DataFrame,
    ) -> None:
        dtypes = dataframe.dtypes.to_dict()
        bytes_by_column = {
            col: np.ascontiguousarray(dataframe[col].values, dtype=dtype).tobytes()
            for col, dtype in dtypes.items()
        }
        n_bytes_per_element = {
            col: np.dtype(dtype).itemsize for col, dtype in dtypes.items()
        }

        txn = ts.Transaction()
        encoded_index = self.encode_ids(dataframe.index)

        for i, key in tqdm(
            enumerate(encoded_index),
            total=len(dataframe),
            desc="Writing dataframe rows",
            disable=not self.verbose,
        ):
            value_bytes = b""
            for col in dataframe.columns:
                n_bytes = n_bytes_per_element[col]
                value_bytes += bytes_by_column[col][i * n_bytes : (i + 1) * n_bytes]
            self.dataset.with_transaction(txn)[key] = value_bytes

        txn.commit_async().result()

    def get_by_id(self, ids: Union[int, list[int]]) -> pd.DataFrame:
        if isinstance(ids, int):
            ids = [ids]
        encoded_ids = self.encode_ids(ids)
        futures = [self.dataset.read(id_) for id_ in encoded_ids]
        all_bytes = [
            future.result().value
            for future in tqdm(futures, desc="Reading rows", disable=not self.verbose)
        ]

        anns = []
        index = []
        for i, row_bytes in enumerate(
            tqdm(all_bytes, desc="Decoding rows", disable=not self.verbose)
        ):
            if len(row_bytes) == 0:
                continue
            else:
                values = []
                offset = 0
                for col, dtype in self.dtypes.items():
                    value_size = self._n_bytes_per_element[col]
                    value_bytes = row_bytes[offset : offset + value_size]
                    value = np.frombuffer(value_bytes, dtype=dtype)[0]
                    values.append(value)
                    offset += value_size
                anns.append(values)
                index.append(ids[i])

        df = pd.DataFrame(anns, index=index, columns=self.columns)
        return df

    @classmethod
    def initialize(
        cls, path: Union[str, Path], shard_spec: dict, dtypes: dict, **kwargs
    ) -> "DataFrameKVStore":
        """Initializes a DataFrameTensorStore from an existing spec file.

        Parameters
        ----------
        path :
            The path where the TensorStore is located.


        Returns
        -------
        DataFrameTensorStore
            An instance of DataFrameTensorStore initialized with the given path.
        """
        if not isinstance(dtypes, dict):
            dtypes = dtypes.to_dict()
        path_str = _interpret_path_str(path)
        spec = {
            "driver": "neuroglancer_uint64_sharded",
            "metadata": shard_spec.to_json(),
            "base": path_str,
        }

        cloudfiles = _path_to_cloudfiles(path)
        if cloudfiles.exists("spec.json"):
            raise FileExistsError(
                f"Spec file already exists at {path_str}/spec.json.\n"
                "Choose a different path or clear the existing TensorStore."
            )

        cloudfiles.put_json("spec.json", spec)

        dtypes_strs = {key: dt.name for key, dt in dtypes.items()}
        if cloudfiles.exists("dtypes.json"):
            raise FileExistsError(
                f"Dtypes file already exists at {path_str}/dtypes.json.\n"
                "Choose a different path or clear the existing TensorStore."
            )
        cloudfiles.put_json("dtypes.json", dtypes_strs)

        return cls(path, **kwargs)

    @classmethod
    def initialize_from_sample(
        cls,
        path: Union[str, Path],
        sample_data: Union[pd.DataFrame, dict, pd.Series],
        n_rows: int,
        hashtype="murmurhash3_x86_128",
        gzip_compress=True,
        **kwargs,
    ) -> "DataFrameKVStore":
        """Initializes a DataFrameKVStore from a sample DataFrame.

        Parameters
        ----------
        path :
            The path where the TensorStore will be created.
        sample_df :
            A sample DataFrame, or dict or Series of numpy types from which to infer the
            schema.
        n_rows :
            An estimate of the number of rows expected to be stored in the entire
            TensorStore (NOT the number of rows in the sample DataFrame).
        hashtype :
            The type of hash to use for sharding. See TensorStore documentation for
            details.
        gzip_compress :
            Whether to use gzip compression for the data.

        Returns
        -------
        DataFrameTensorStore
            An instance of DataFrameTensorStore initialized with the given path and
            sample data.
        """
        if isinstance(sample_data, pd.DataFrame):
            dtypes = sample_data.dtypes.to_dict()
        if not isinstance(dtypes, dict):
            dtypes = dtypes.to_dict()
        bytes_per_row = _bytes_per_row(dtypes)
        total_expected_bytes = bytes_per_row * n_rows
        shard_spec = choose_spec(
            total_count=n_rows,
            total_bytes=total_expected_bytes,
            hashtype=hashtype,
            gzip_compress=gzip_compress,
        )
        return cls.initialize(path, shard_spec, dtypes, **kwargs)

    @classmethod
    def exists(cls, path: Union[str, Path]) -> bool:
        """Checks if a DataFrameTensorStore exists at the given path."""
        cloudfiles = _path_to_cloudfiles(path)
        return cloudfiles.exists("spec.json") and cloudfiles.exists("dtypes.json")
