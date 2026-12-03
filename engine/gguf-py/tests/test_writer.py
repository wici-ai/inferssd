# SPDX-License-Identifier: Apache-2.0

import io

import numpy as np
import pytest

from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter
from gguf.gguf_writer import TensorInfo


def test_chunked_shards_match_tensor_writes(tmp_path):
    values = (np.arange(13, dtype=np.float32), np.arange(7, dtype=np.float16))
    ordinary = tmp_path / "ordinary"
    chunked = tmp_path / "chunked"
    for directory in (ordinary, chunked):
        directory.mkdir()
        writer = GGUFWriter(directory / "model.gguf", "ergo", split_max_tensors=1)
        for index, tensor in enumerate(values):
            chunks = None
            if directory == chunked:
                chunks = lambda tensor=tensor: (tensor[:3], tensor[3:])
            writer.add_tensor(f"weight.{index}", tensor, chunks=chunks)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    references = sorted(ordinary.glob("*.gguf"))
    assert len(references) == 2
    for reference in references:
        path = chunked / reference.name
        contents = path.read_bytes()
        assert contents == reference.read_bytes()
        reader = GGUFReader(path)
        tensor, = reader.tensors
        end = tensor.data_offset + tensor.n_bytes
        assert tensor.data_offset % 32 == 0
        assert contents[end:] == bytes(-end % 32)


@pytest.mark.parametrize("rows, message", [(2, "shorter"), (6, "exceeds")])
def test_chunked_payload_rejects_wrong_length(rows, message):
    writer = GGUFWriter(None, "ergo")
    output = io.BytesIO()
    tensor = TensorInfo((4,), GGMLQuantizationType.F32, 16,
                        chunks=lambda: (np.zeros(rows, dtype=np.float32),))
    with pytest.raises(ValueError, match=message):
        writer.write_tensor_payload(output, tensor, buffered=True)


@pytest.mark.parametrize("alignment, tensor_type, row_bytes, last, unpadded", [
    (4096, GGMLQuantizationType.F8_E4M3, 32, False, False),
    (4096, GGMLQuantizationType.F8_E4M3, 32, True, False),
    (32, GGMLQuantizationType.MXFP8, 33, False, False),
    (32, GGMLQuantizationType.MXFP8, 33, True, False),
    (32, GGMLQuantizationType.MXFP8, 33, True, True),
])
def test_wire_43_uses_raw_when_extents_tie(tmp_path, alignment, tensor_type, row_bytes, last, unpadded):
    path = tmp_path / "wire-43.gguf"
    writer = GGUFWriter(path, "llama")
    writer.add_custom_alignment(alignment)
    payload = np.arange(2 * row_bytes, dtype=np.uint8).reshape(2, row_bytes)
    marker = np.array([0.5], dtype=np.float32)
    if last:
        writer.add_tensor("marker", marker)
    writer.add_tensor("weights", payload, raw_dtype=tensor_type)
    if not last:
        writer.add_tensor("marker", marker)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    if unpadded:
        with path.open("r+b") as output:
            output.truncate(path.stat().st_size - (-payload.nbytes % alignment))

    tensor = GGUFReader(path).tensors[int(last)]
    assert tensor.tensor_type == tensor_type
    assert tensor.n_bytes == payload.nbytes
    np.testing.assert_array_equal(tensor.data, payload)
