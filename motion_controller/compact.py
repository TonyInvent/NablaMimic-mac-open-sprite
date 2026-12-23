"""Specialize the original rise decoder to the 350 rows reachable before timeout."""

import hashlib
import json
from pathlib import Path
import sys

import onnx
from onnx import numpy_helper

from .core import COMPACT_DIGESTS, DIGESTS

START = 103368
COUNT = 350


def compact(source, output, expected=DIGESTS["rise.onnx"]):
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected rise export")
    model = onnx.load(source)
    tables = {"embeddings", "setpoints", "orientations"}
    for tensor in model.graph.initializer:
        if tensor.name in tables:
            rows = numpy_helper.to_array(tensor)[START : START + COUNT]
            if len(rows) != COUNT:
                raise ValueError(tensor.name)
            tables.remove(tensor.name)
            tensor.CopyFrom(numpy_helper.from_array(rows, tensor.name))
    if tables:
        raise ValueError(f"Missing decoder tables {tables}")
    onnx.checker.check_model(model, full_check=True)
    with output.open("xb") as f:
        f.write(model.SerializeToString(deterministic=True))


if __name__ == "__main__":
    # The output directory is a disposable copy of the full bundle, excluding rise.onnx.
    source, dest = map(Path, sys.argv[1:])
    compact(source, dest / "rise.onnx")
    path = dest / "manifest.json"
    manifest = json.loads(path.read_text())
    if manifest["actors"] != DIGESTS:
        raise ValueError("Expected original bundle")
    manifest["actors"] = COMPACT_DIGESTS
    manifest["rise_source"] = dict(sha256=DIGESTS["rise.onnx"], start=START, rows=COUNT)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
