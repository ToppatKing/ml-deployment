#!/usr/bin/env python
"""Export DistilBERT (SST-2) from HuggingFace to ONNX format.

This script:
1. Downloads ``distilbert-base-uncased-finetuned-sst-2-english`` from the Hub.
2. Exports it to ONNX with full graph optimisations using ``optimum``.
3. Validates the exported model by comparing logits with the PyTorch baseline.

Usage::

    python model/export_onnx.py --output-dir models/ [--opset 17]

Requirements: pip install ".[export]"
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
OPSET = 17
VALIDATION_TEXT = "The quick brown fox jumps over the lazy dog."


def export_with_optimum(output_dir: Path, opset: int) -> Path:
    """Use Optimum to export and optimise the ONNX graph.

    Optimum's ``export_to_onnx`` applies:
    - Constant folding
    - Operator fusion
    - Shape inference

    Returns the path to the exported ONNX file.
    """
    from optimum.onnxruntime import ORTModelForSequenceClassification  # type: ignore

    logger.info("Exporting %s → ONNX (opset %d)...", MODEL_NAME, opset)
    t0 = time.perf_counter()

    output_dir.mkdir(parents=True, exist_ok=True)
    model = ORTModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        export=True,
        opset=opset,
    )
    model.save_pretrained(str(output_dir))

    elapsed = time.perf_counter() - t0
    logger.info("Export complete in %.1fs", elapsed)

    onnx_path = output_dir / "model.onnx"
    size_mb = onnx_path.stat().st_size / (1024 ** 2)
    logger.info("Exported model: %s (%.1f MB)", onnx_path, size_mb)
    return onnx_path


def validate(onnx_path: Path) -> None:
    """Validate the ONNX model by comparing logits with PyTorch."""
    import torch  # type: ignore
    from transformers import AutoTokenizer, DistilBertForSequenceClassification  # type: ignore
    import onnxruntime as ort

    logger.info("Validating ONNX model against PyTorch baseline...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    pt_model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME)
    pt_model.eval()

    inputs = tokenizer(
        VALIDATION_TEXT,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=128,
    )

    with torch.no_grad():
        pt_logits = pt_model(**inputs).logits.numpy()

    session = ort.InferenceSession(str(onnx_path))
    ort_inputs = {k: v.numpy().astype(np.int64) for k, v in inputs.items()}
    [ort_logits] = session.run(None, ort_inputs)

    max_diff = float(np.abs(pt_logits - ort_logits).max())
    logger.info("Max logit difference (PyTorch vs ONNX): %.6f", max_diff)

    if max_diff > 1e-3:
        logger.warning("Logit difference exceeds tolerance (1e-3). Check export.")
    else:
        logger.info("✓ Validation passed.")


def print_model_stats(onnx_path: Path) -> None:
    """Print a brief summary of the exported model."""
    import onnx  # type: ignore

    model = onnx.load(str(onnx_path))
    nodes = len(model.graph.node)
    inputs = [i.name for i in model.graph.input]
    outputs = [o.name for o in model.graph.output]
    size_mb = onnx_path.stat().st_size / (1024 ** 2)

    logger.info("── ONNX Model Summary ────────────────────────────")
    logger.info("  Path:    %s", onnx_path)
    logger.info("  Size:    %.1f MB", size_mb)
    logger.info("  Nodes:   %d", nodes)
    logger.info("  Inputs:  %s", inputs)
    logger.info("  Outputs: %s", outputs)
    logger.info("─────────────────────────────────────────────────")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DistilBERT to ONNX")
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Directory to save the ONNX model (default: models/)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=OPSET,
        help=f"ONNX opset version (default: {OPSET})",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        default=True,
        help="Validate ONNX logits against PyTorch (requires torch)",
    )
    parser.add_argument(
        "--no-validate",
        action="store_false",
        dest="validate",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    onnx_path = export_with_optimum(output_dir, opset=args.opset)
    print_model_stats(onnx_path)

    if args.validate:
        try:
            validate(onnx_path)
        except ImportError:
            logger.warning("Skipping validation — torch not installed (pip install '.[export]')")

    logger.info("Done! Next step: python model/quantize.py --input %s", onnx_path)


if __name__ == "__main__":
    main()
