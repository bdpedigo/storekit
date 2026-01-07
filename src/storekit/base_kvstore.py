from pathlib import Path
from typing import Union

import numpy as np
import tensorstore as ts

from .utils import ID_DTYPE, _path_to_cloudfiles


class BaseKVStore:
    def __init__(self, path: Union[str, Path], verbose: bool = False):
        self.cloudfiles = _path_to_cloudfiles(path)
        self.spec = self._read_spec()
        self.dataset = ts.KvStore.open(self.spec).result()
        self.verbose = verbose

    def _read_spec(self) -> dict:
        if self.cloudfiles.exists("spec.json"):
            spec = self.cloudfiles.get_json("spec.json")
        else:
            raise FileNotFoundError(f"Spec file not found at {self.path}/spec.json")
        return spec

    @property
    def path(self) -> str:
        return str(self.cloudfiles.cloudpath)

    def encode_ids(self, row_id: Union[int, list[int]]) -> list[bytes]:
        if isinstance(row_id, int):
            row_id = [row_id]
        # return [np.ascontiguousarray(id_, dtype=ID_DTYPE).tobytes() for id_ in row_id]
        return [np.array(id_, dtype=ID_DTYPE).tobytes() for id_ in row_id]

    def decode_ids(self, encoded_ids: Union[bytes, list[bytes]]) -> np.ndarray[int]:
        if isinstance(encoded_ids, bytes):
            encoded_ids = [encoded_ids]
        out = [
            np.frombuffer(encoded_id, dtype=ID_DTYPE)[0] for encoded_id in encoded_ids
        ]
        return np.array(out, dtype=ID_DTYPE)

    def get_ids(self) -> list[int]:
        all_ids_bytes = self.dataset.list().result()
        all_ids = self.decode_ids(all_ids_bytes)
        return all_ids

    @classmethod
    def exists(cls, path: Union[str, Path]) -> bool:
        """Checks if a DataFrameTensorStore exists at the given path."""
        cloudfiles = _path_to_cloudfiles(path)
        return cloudfiles.exists("spec.json")
