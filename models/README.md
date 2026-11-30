# Models

Only `yolov8n_nav.pt` (the fine-tuned weights, about 6 MB) is in the repository.
To regenerate the optimised variants from it:

```bash
python scripts/optimize.py --data <dataset>/data.yaml
```

| File | What it is |
|---|---|
| `yolov8n_nav.pt` | YOLOv8n fine-tuned on cone / barrier / stop_sign (PyTorch FP32) |
| `yolov8n_nav.onnx` | ONNX FP32, 640×640 |
| `yolov8n_nav_fp16.onnx` | ONNX FP16 (GPU) |
| `yolov8n_nav_int8.onnx` | ONNX INT8, static post-training quantization (detection head kept in float) |
| `yolov8n_nav_320.onnx` | ONNX FP32, 320×320 input |
| `yolov8n_nav_prune{10,30,50}.pt` | Global L1 unstructured pruning of all conv weights |
