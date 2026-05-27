# This directory holds the ONNX model files (not committed to git).
# Generate them by running:
#
#   python model/export_onnx.py --output-dir models/
#   python model/quantize.py --input models/model.onnx --output models/model_quantized.onnx
#
# Or pull a pre-built image:
#   docker build --target model-exporter -t exporter .
#   docker run --rm -v $(pwd)/models:/app/models exporter
