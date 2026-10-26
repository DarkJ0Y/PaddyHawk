# Models

| File | Size | Framework | Description | Used by |
| --- | --: | --- | --- | --- |
| `paddy_model.onnx` | 45 MB | ONNX | Deployed paddy-disease classifier (ResNet18, 224×224 input, 10 classes) | `paddy_mission.py`, `drone_inference.py` |
| `best_model.pth` | 45 MB | PyTorch | Training checkpoint of the multi-task ResNet18 (disease + variety + age heads) | Source of the ONNX export |
| `best.pt` | 6 MB | Ultralytics | YOLOv8n detection weights | Source of the ncnn export |
| `best_ncnn_model.zip` | 10 MB | ncnn | YOLOv8n exported for Raspberry Pi (`model.param` + `model.bin`) | `yolo_detection.py` (unzip to `best_ncnn_model/`) |

## Input pre-processing (ONNX classifier)

1. Resize frame to 224 × 224
2. BGR → RGB, scale to [0, 1]
3. Normalise with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`
4. HWC → CHW, add batch dimension → `float32[1, 3, 224, 224]`

Output: logits for the 10 classes in [`src/label_map.json`](../src/label_map.json); apply softmax for confidence.
