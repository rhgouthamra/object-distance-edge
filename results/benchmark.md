CPU: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD | GPU: NVIDIA GeForce GTX 1650 | frames timed: 200 (after 50 warm-up)

| Variant | HW | Size (MB) | mAP50 | mAP50-95 | mean ms | p95 ms | FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | CPU | 6.5 | 0.475 | 0.282 | 37.8 | 77.1 | 26.4 |
| PyTorch FP32 | GPU | 6.5 | 0.475 | 0.282 | 21.5 | 50.7 | 46.6 |
| PyTorch FP16 | GPU | 6.5 | 0.300 | 0.172 | 23.4 | 25.7 | 42.8 |
| ONNX FP32 | CPU | 12.8 | 0.477 | 0.286 | 45.6 | 47.1 | 21.9 |
| ONNX FP32 | GPU | 12.8 | 0.477 | 0.286 | 18.2 | 15.6 | 54.9 |
| ONNX FP16 | GPU | 6.4 | 0.475 | 0.284 | 30.3 | 32.3 | 33.0 |
| ONNX INT8 (static PTQ) | CPU | 6.2 | 0.488 | 0.284 | 45.8 | 48.2 | 21.8 |
| ONNX FP32 @320 | CPU | 12.6 | 0.320 | 0.172 | 13.4 | 14.2 | 74.4 |
| ONNX FP32 @320 | GPU | 12.6 | 0.320 | 0.172 | 8.2 | 11.4 | 121.9 |
| Pruned 10% (L1) | GPU | 6.5 | 0.474 | 0.281 | 14.8 | 30.3 | 67.7 |
| Pruned 30% (L1) | GPU | 6.5 | 0.460 | 0.272 | 14.8 | 21.4 | 67.8 |
| Pruned 50% (L1) | GPU | 6.5 | 0.449 | 0.256 | 19.3 | 52.7 | 51.9 |
| Pruned 30% (L1) | CPU | 6.5 | 0.460 | 0.272 | 32.2 | 33.3 | 31.1 |
