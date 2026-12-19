"""Export a trained separator to one ONNX file that runs in a browser (onnxruntime-web) or anywhere else.

    uv run --with onnx --with onnxruntime --with onnxscript python benchmark/export_onnx.py best.ckpt model.onnx

The input is ``[1, samples]`` (one trace); the output is ``[1, sources, samples]``. The number of
samples is fixed at export time. The exported model is run once and compared with the original.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from sedenoss import Separator


def export(checkpoint: str, target: str, samples: int = 6000, tolerance: float = 1e-3) -> float:
    """Write ``target`` and return the largest difference from the PyTorch model on a random trace."""
    import onnx
    import onnxruntime

    module = Separator.load_from_checkpoint(checkpoint, map_location="cpu").eval()
    trace = torch.randn(1, samples)
    program = torch.onnx.export(module.model, (trace,), dynamo=True, input_names=["mixture"], output_names=["sources"])
    scratch = Path(target).with_suffix(".tmp.onnx")
    program.save(str(scratch))
    onnx.save(onnx.load(str(scratch)), target, save_as_external_data=False)  # weights inside the file
    for leftover in (scratch, Path(str(scratch) + ".data")):
        leftover.unlink(missing_ok=True)

    session = onnxruntime.InferenceSession(target)
    out = session.run(None, {session.get_inputs()[0].name: trace.numpy()})[0]
    with torch.no_grad():
        difference = float(np.abs(out - module(trace).numpy()).max())
    if difference > tolerance:
        raise RuntimeError(f"exported model differs from the original by {difference:.2e}")
    return difference


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint")
    parser.add_argument("target")
    parser.add_argument("--samples", type=int, default=6000)
    args = parser.parse_args()
    difference = export(args.checkpoint, args.target, args.samples)
    print(f"wrote {args.target}; largest difference from the original {difference:.1e}")
