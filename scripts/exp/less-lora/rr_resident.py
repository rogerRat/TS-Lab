"""Read immutable uncompressed NPZ sketches without copying them into host arrays."""
import struct
from zipfile import ZIP_STORED, ZipFile

import numpy as np


def mapped_sketches(path):
    with ZipFile(path) as archive, path.open("rb") as file:
        entry = archive.getinfo("sketches.npy")
        if entry.compress_type != ZIP_STORED or entry.flag_bits & 1:
            with np.load(path, allow_pickle=False) as data:
                return data["sketches"]
        file.seek(entry.header_offset)
        local_header = file.read(30)
        if local_header[:4] != b"PK\x03\x04":
            raise ValueError(f"Invalid local ZIP header: {path}")
        name_length, extra_length = struct.unpack_from("<HH", local_header, 26)
        header_start = entry.header_offset + 30 + name_length + extra_length
        file.seek(header_start)
        version = np.lib.format.read_magic(file)
        readers = {(1, 0): np.lib.format.read_array_header_1_0,
                   (2, 0): np.lib.format.read_array_header_2_0}
        if version not in readers:
            with np.load(path, allow_pickle=False) as data:
                return data["sketches"]
        shape, fortran, dtype = readers[version](file)
        offset = file.tell()
        if dtype != np.dtype(np.float32) or fortran or offset - header_start + np.prod(shape) * 4 != entry.file_size:
            raise ValueError(f"Invalid stored gradient array: {path}")
    return np.memmap(path, mode="c", dtype=dtype, offset=offset, shape=shape)


class ResidentBlocks:
    """Hold a bounded prefix of immutable normalized candidate blocks on CUDA."""

    def __init__(self, budget):
        self.budget = budget
        self.used = 0
        self.blocks = {}

    def put(self, key, vectors, valid):
        size = sum(item.numel() * item.element_size() for item in (*vectors, valid))
        if self.used + size <= self.budget:
            self.blocks[key] = (vectors, valid)
            self.used += size

    def get(self, key):
        return self.blocks.get(key)
