from pathlib import Path
from typing import Literal, NamedTuple, Union

import tensorstore as ts
from cloudfiles import CloudFiles

ID_DTYPE = ">u8"


class ShardSpec(NamedTuple):
    type: str
    hash: Literal["murmurhash3_x86_128", "identity_hash"]
    preshift_bits: int
    shard_bits: int
    minishard_bits: int
    data_encoding: Literal["raw", "gzip"]
    minishard_index_encoding: Literal["raw", "gzip"]

    def to_json(self):
        return {
            "@type": self.type,
            "hash": self.hash,
            "preshift_bits": self.preshift_bits,
            "shard_bits": self.shard_bits,
            "minishard_bits": self.minishard_bits,
            "data_encoding": str(self.data_encoding),
            "minishard_index_encoding": str(self.minishard_index_encoding),
        }


def choose_spec(
    total_count,
    total_bytes,
    hashtype: Literal["murmurhash3_x86_128", "identity_hash"] = "murmurhash3_x86_128",
    gzip_compress=True,
    minishard_target_count=1000,
    shard_target_size=50_000_000,
) -> ShardSpec:
    if total_count == 1:
        return None
    if ts is None:
        return None

    # test if hashtype is valid
    if hashtype not in ["murmurhash3_x86_128", "identity_hash"]:
        raise ValueError(
            f"Invalid hashtype {hashtype}."
            "Must be one of 'murmurhash3_x86_128' "
            "or 'identity_hash'"
        )

    total_minishard_bits = 0
    while (total_count >> total_minishard_bits) > minishard_target_count:
        total_minishard_bits += 1

    shard_bits = 0
    while (total_bytes >> shard_bits) > shard_target_size:
        shard_bits += 1

    preshift_bits = 0
    while minishard_target_count >> preshift_bits:
        preshift_bits += 1

    minishard_bits = total_minishard_bits - min(total_minishard_bits, shard_bits)
    data_encoding: Literal["raw", "gzip"] = "raw"
    minishard_index_encoding: Literal["raw", "gzip"] = "raw"

    if gzip_compress:
        data_encoding = "gzip"
        minishard_index_encoding = "gzip"

    return ShardSpec(
        type="neuroglancer_uint64_sharded_v1",
        hash=hashtype,
        preshift_bits=preshift_bits,
        shard_bits=shard_bits,
        minishard_bits=minishard_bits,
        data_encoding=data_encoding,
        minishard_index_encoding=minishard_index_encoding,
    )


def _interpret_path_str(path: Union[str, Path]) -> str:
    path_str = str(path).strip("/")
    if "gs:/" in path_str:
        path_str = path_str.replace("gs:/", "gs://")
    if "://" not in path_str and ":/" not in path_str:
        path_str = "file:///" + path_str
    return path_str


def _path_to_cloudfiles(path: Union[str, Path], **kwargs) -> CloudFiles:
    if isinstance(path, str):
        path = Path(path)

    if path.suffix == "":
        path = path
    else:
        raise ValueError("Path has a file suffix, should be a directory.")

    path_str = _interpret_path_str(path)
    cf = CloudFiles(path_str, **kwargs)

    return cf
