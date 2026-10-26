"""
drone_inference.py
==================
Run this ON the Raspberry Pi 4B during drone flight.
Reads live frames from the Pi Camera and runs paddy disease detection.

── Setup on Raspberry Pi ────────────────────────────────────────────────────
sudo apt update
sudo apt install -y python3-pip python3-opencv libopenblas-dev
pip3 install onnxruntime numpy pillow picamera2

── Required files in the same folder ────────────────────────────────────────
  paddy_model.onnx
  label_map.json
  drone_inference.py

── Run ──────────────────────────────────────────────────────────────────────
  python3 drone_inference.py

Optional flags:
  python3 drone_inference.py --display        # Show preview window (needs screen)
  python3 drone_inference.py --save-log       # Save predictions to CSV
  python3 drone_inference.py --confidence 0.7 # Only show results above 70% confidence
"""

import argparse
import json
import time
import csv
import sys
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import onnxruntime as ort


# ─── Config ──────────────────────────────────────────────────────────────────

MODEL_PATH    = "paddy_model.onnx"
LABEL_MAP_PATH = "label_map.json"
IMAGE_SIZE    = 224
FRAME_SKIP    = 2   # Run inference every N frames to keep up on RPi4 (adjust as needed)

# ImageNet normalization (must match training)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ─── Argument Parsing ────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Paddy Disease Detection — Drone Inference")
    parser.add_argument("--display",    action="store_true", help="Show live preview window (requires display)")
    parser.add_argument("--save-log",   action="store_true", help="Save predictions to a CSV log file")
    parser.add_argument("--confidence", type=float, default=0.0, help="Min confidence threshold (0.0–1.0)")
    return parser.parse_args()


# ─── Preprocessing ───────────────────────────────────────────────────────────

def preprocess(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR OpenCV frame → normalized float32 tensor (1, 3, H, W)."""
    # Resize
    img = cv2.resize(frame_bgr, (IMAGE_SIZE, IMAGE_SIZE))
    # BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # Normalize to [0, 1] then apply ImageNet mean/std
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    # HWC → CHW → add batch dim
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img


# ─── Postprocessing ──────────────────────────────────────────────────────────

def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits))
    return e / e.sum()

def get_prediction(logits: np.ndarray, label_map: dict):
    probs      = softmax(logits[0])
    class_id   = int(np.argmax(probs))
    confidence = float(probs[class_id])
    label      = label_map[str(class_id)]
    return label, confidence, probs


# ─── Camera Setup ────────────────────────────────────────────────────────────

def init_camera():
    """
    Try picamera2 first (recommended for RPi OS Bullseye+),
    fall back to OpenCV VideoCapture for USB cameras or older setups.
    """
    try:
        from picamera2 import Picamera2
        cam = Picamera2()
        cam.configure(cam.create_preview_configuration(
            main={"size": (640, 480), "format": "BGR888"}
        ))
        cam.start()
        time.sleep(0.5)  # Warm-up
        print("✓ Camera initialised via picamera2.")
        return cam, "picamera2"
    except Exception as e:
        print(f"picamera2 not available ({e}), trying OpenCV VideoCapture...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("✗ No camera found. Exiting.")
            sys.exit(1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print("✓ Camera initialised via OpenCV.")
        return cap, "opencv"


def read_frame(cam, cam_type: str):
    """Read one BGR frame from whichever camera backend is active."""
    if cam_type == "picamera2":
        return cam.capture_array()        # Already BGR888
    else:
        ret, frame = cam.read()
        if not ret:
            return None
        return frame


def release_camera(cam, cam_type: str):
    if cam_type == "picamera2":
        cam.stop()
    else:
        cam.release()


# ─── Overlay ─────────────────────────────────────────────────────────────────

ALERT_LABELS = {
    "bacterial_leaf_blight", "bacterial_leaf_streak", "bacterial_panicle_blight",
    "blast", "brown_spot", "dead_heart", "downy_mildew", "hispa", "tungro"
}

def draw_overlay(frame, label, confidence, fps):
    """Draw prediction result on frame for --display mode."""
    color = (0, 60, 255) if label in ALERT_LABELS else (0, 200, 80)  # Red if disease, green if normal
    text  = f"{label}: {confidence*100:.1f}%"
    fps_text = f"FPS: {fps:.1f}"

    # Background rectangle for readability
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (0, 0, 0), -1)
    cv2.putText(frame, text,     (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, fps_text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


# ─── CSV Logger ──────────────────────────────────────────────────────────────

def init_csv_log():
    filename = f"flight_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    f = open(filename, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(["timestamp", "label", "confidence"])
    print(f"✓ Logging predictions to: {filename}")
    return f, writer


# ─── Main Loop ───────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Load label map
    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    print(f"✓ Loaded {len(label_map)} classes from label_map.json")

    # ── Load ONNX model
    print("Loading ONNX model...")
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 4   # Use all 4 cores on RPi 4B
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        MODEL_PATH,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name
    print(f"✓ ONNX model loaded. Input: '{input_name}' {sess.get_inputs()[0].shape}")

    # ── Warmup (first inference is always slow)
    dummy = np.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    sess.run(None, {input_name: dummy})
    print("✓ Model warmed up.")

    # ── Camera
    cam, cam_type = init_camera()

    # ── Optional CSV log
    log_file, log_writer = (None, None)
    if args.save_log:
        log_file, log_writer = init_csv_log()

    print()
    print("=" * 50)
    print("  Drone inference running. Press Ctrl+C to stop.")
    print("=" * 50)

    frame_count  = 0
    last_label   = "—"
    last_conf    = 0.0
    fps          = 0.0
    t_prev       = time.time()

    try:
        while True:
            frame = read_frame(cam, cam_type)
            if frame is None:
                print("⚠ Failed to read frame.")
                continue

            frame_count += 1

            # ── Run inference every FRAME_SKIP frames to save CPU
            if frame_count % FRAME_SKIP == 0:
                t0    = time.time()
                inp   = preprocess(frame)
                logits = sess.run(None, {input_name: inp})
                label, confidence, _ = get_prediction(logits[0], label_map)
                t1    = time.time()

                # FPS based on inference time
                fps = 1.0 / max(t1 - t0, 1e-6)

                # Apply confidence threshold
                if confidence >= args.confidence:
                    last_label = label
                    last_conf  = confidence

                    # Print to terminal
                    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    alert = " ⚠ DISEASE DETECTED" if label in ALERT_LABELS else ""
                    print(f"[{ts}] {label:<35} {confidence*100:.1f}%{alert}")

                    # Log to CSV
                    if log_writer:
                        log_writer.writerow([ts, label, f"{confidence:.4f}"])
                        log_file.flush()

            # ── Optional live display
            if args.display:
                display_frame = draw_overlay(frame.copy(), last_label, last_conf, fps)
                cv2.imshow("Paddy Disease Detector", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Quit requested via display window.")
                    break

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
        release_camera(cam, cam_type)
        if args.display:
            cv2.destroyAllWindows()
        if log_file:
            log_file.close()
            print("✓ Log file saved.")
        print("Done.")


if __name__ == "__main__":
    main()
