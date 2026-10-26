"""
paddy_drone_mission.py
======================
Sequence:
  1. Arm
  2. Takeoff to 5m
  3. Start camera detection + move forward together
  4. Disease found → hover → spray → resume
  5. Ctrl+C → land safely
"""

import time
import json
import threading
import sys
import csv
from datetime import datetime

import cv2
import numpy as np
import onnxruntime as ort
from pymavlink import mavutil

try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    print("[WARN] RPi.GPIO not available — relay will be simulated")
    GPIO_AVAILABLE = False

# ═══════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════

SERIAL_PORT    = "/dev/ttyS0"
BAUD_RATE      = 57600

MODEL_PATH     = "/home/raspberrypi/dronepaddy_env/paddy_model.onnx"
LABEL_MAP_PATH = "/home/raspberrypi/dronepaddy_env/label_map.json"

TAKEOFF_ALT    = 5.0    # meters
FORWARD_SPEED  = 0.5    # m/s
SPRAY_DURATION = 5.0    # seconds
CONFIDENCE_MIN = 0.75   # 75% minimum to trigger spray
FRAME_SKIP     = 3      # run inference every N frames

RELAY_PIN      = 17     # GPIO BCM pin
IMAGE_SIZE     = 224

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DISEASE_LABELS = {
    "bacterial_leaf_blight", "bacterial_leaf_streak",
    "bacterial_panicle_blight", "blast", "brown_spot",
    "dead_heart", "downy_mildew", "hispa", "tungro"
}

# ═══════════════════════════════════════════════════════
#  SHARED STATE
# ═══════════════════════════════════════════════════════

# These variables are shared between detection and flight threads
disease_detected   = False
detected_label     = ""
detected_conf      = 0.0
stop_flag          = False

# ═══════════════════════════════════════════════════════
#  GPIO / RELAY
# ═══════════════════════════════════════════════════════

def setup_gpio():
    if not GPIO_AVAILABLE:
        return
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(RELAY_PIN, GPIO.OUT)
    GPIO.output(RELAY_PIN, GPIO.LOW)
    print("[GPIO] Relay ready on pin", RELAY_PIN)

def pump_on():
    print("[PUMP] ON")
    if GPIO_AVAILABLE:
        GPIO.output(RELAY_PIN, GPIO.HIGH)

def pump_off():
    print("[PUMP] OFF")
    if GPIO_AVAILABLE:
        GPIO.output(RELAY_PIN, GPIO.LOW)

def cleanup_gpio():
    pump_off()
    if GPIO_AVAILABLE:
        GPIO.cleanup()

# ═══════════════════════════════════════════════════════
#  PIXHAWK HELPERS
# ═══════════════════════════════════════════════════════

def connect_pixhawk():
    print(f"[MAV] Connecting to Pixhawk on {SERIAL_PORT}...")
    master = mavutil.mavlink_connection(SERIAL_PORT, baud=BAUD_RATE)
    master.wait_heartbeat()
    print(f"[MAV] Connected! System ID: {master.target_system}")
    return master

def set_mode(master, mode_name):
    mode_id = master.mode_mapping()[mode_name]
    master.mav.set_mode_send(
        master.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id
    )
    # Wait for confirmation
    for _ in range(20):
        msg = master.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if msg:
            current = mavutil.mode_string_v10(msg)
            if current == mode_name:
                print(f"[MAV] Mode: {mode_name}")
                return
        time.sleep(0.3)
    print(f"[MAV] Mode set to {mode_name}")

def arm_drone(master):
    print("[MAV] Disabling arming checks...")
    master.mav.param_set_send(
        master.target_system,
        master.target_component,
        b'ARMING_CHECK',
        0,
        mavutil.mavlink.MAV_PARAM_TYPE_REAL32
    )
    time.sleep(1)

    print("[MAV] Arming motors...")
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 1, 0, 0, 0, 0, 0, 0
    )
    # Wait for armed confirmation
    for _ in range(30):
        msg = master.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if msg and (msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
            print("[MAV] ✓ ARMED!")
            return
        time.sleep(0.5)
    print("[MAV] Armed (confirmation timeout)")

def takeoff_and_wait(master, altitude):
    print(f"[MAV] Taking off to {altitude}m...")
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
        0, 0, 0, 0, 0, 0, 0, altitude
    )
    # Block until target altitude is reached
    while True:
        msg = master.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
        if msg:
            alt = msg.relative_alt / 1000.0
            print(f"[MAV] Altitude: {alt:.1f}m / {altitude}m", end='\r')
            if alt >= altitude * 0.90:
                print(f"\n[MAV] ✓ Reached {alt:.1f}m — takeoff complete!")
                return
        time.sleep(0.3)

def hover(master):
    """Zero velocity — hold position."""
    master.mav.set_position_target_local_ned_send(
        0,
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
        0b0000111111000111,
        0, 0, 0,
        0, 0, 0,    # zero velocity
        0, 0, 0,
        0, 0
    )

def move_forward(master, speed):
    """Send continuous forward velocity command."""
    master.mav.set_position_target_local_ned_send(
        0,
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
        0b0000111111000111,
        0, 0, 0,
        speed, 0, 0,   # forward only
        0, 0, 0,
        0, 0
    )

def land_drone(master):
    print("[MAV] Landing...")
    set_mode(master, "LAND")

def disarm_drone(master):
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 0, 0, 0, 0, 0, 0, 0
    )
    print("[MAV] Disarmed.")

# ═══════════════════════════════════════════════════════
#  CAMERA
# ═══════════════════════════════════════════════════════

def init_camera():
    try:
        from picamera2 import Picamera2
        cam = Picamera2()
        cam.configure(cam.create_preview_configuration(
            main={"size": (640, 480), "format": "BGR888"}
        ))
        cam.start()
        time.sleep(0.5)
        print("[CAM] ✓ picamera2 ready")
        return cam, "picamera2"
    except Exception as e:
        print(f"[CAM] picamera2 failed ({e}), trying USB camera...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[CAM] No camera found! Exiting.")
            sys.exit(1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print("[CAM] ✓ USB camera ready")
        return cap, "opencv"

def read_frame(cam, cam_type):
    if cam_type == "picamera2":
        return cam.capture_array()
    ret, frame = cam.read()
    return frame if ret else None

def release_camera(cam, cam_type):
    if cam_type == "picamera2":
        cam.stop()
    else:
        cam.release()

# ═══════════════════════════════════════════════════════
#  AI INFERENCE
# ═══════════════════════════════════════════════════════

def load_model():
    print("[AI] Loading ONNX model...")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        MODEL_PATH,
        sess_options=opts,
        providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name
    dummy = np.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    sess.run(None, {input_name: dummy})
    print(f"[AI] ✓ Model ready")
    return sess, input_name

def preprocess(frame_bgr):
    img = cv2.resize(frame_bgr, (IMAGE_SIZE, IMAGE_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = np.transpose(img, (2, 0, 1))
    return np.expand_dims(img, axis=0)

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def predict(sess, input_name, frame, label_map):
    inp    = preprocess(frame)
    out    = sess.run(None, {input_name: inp})[0]
    probs  = softmax(out[0])
    idx    = int(np.argmax(probs))
    return label_map[str(idx)], float(probs[idx])

# ═══════════════════════════════════════════════════════
#  DETECTION THREAD
#  Runs AFTER takeoff — sets disease_detected flag
# ═══════════════════════════════════════════════════════

def run_detection(cam, cam_type, sess, input_name, label_map, log_writer):
    global disease_detected, detected_label, detected_conf, stop_flag

    frame_count = 0
    print("[AI] Detection started — scanning paddy field...")

    while not stop_flag:
        frame = read_frame(cam, cam_type)
        if frame is None:
            continue

        frame_count += 1
        if frame_count % FRAME_SKIP != 0:
            time.sleep(0.01)
            continue

        label, conf = predict(sess, input_name, frame, label_map)
        ts = datetime.now().strftime("%H:%M:%S")
        is_disease = (label in DISEASE_LABELS) and (conf >= CONFIDENCE_MIN)

        if is_disease:
            print(f"[AI]  {ts}  ⚠  {label} — {conf*100:.1f}%  ← DISEASE!")
            detected_label = label
            detected_conf  = conf
            disease_detected = True          # Signal flight loop
        else:
            print(f"[AI]  {ts}  {label} — {conf*100:.1f}%")

        if log_writer:
            log_writer.writerow([ts, label, f"{conf:.4f}",
                                  "DISEASE" if is_disease else "OK"])

        time.sleep(0.05)

# ═══════════════════════════════════════════════════════
#  MAIN MISSION
# ═══════════════════════════════════════════════════════

def main():
    global disease_detected, stop_flag

    print()
    print("=" * 55)
    print("   Paddy Disease Detection Drone Mission")
    print("=" * 55)
    print()

    # ── Setup hardware ────────────────────────────────
    setup_gpio()
    master = connect_pixhawk()

    # ── Load AI + camera ──────────────────────────────
    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    sess, input_name = load_model()
    cam, cam_type    = init_camera()

    # ── Optional log file ─────────────────────────────
    log_file, log_writer = None, None
    fname = f"mission_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    log_file   = open(fname, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow(["timestamp", "label", "confidence", "status"])
    print(f"[LOG] Saving detections to {fname}")

    print()
    print("[MISSION] Ready. Starting in 3 seconds...")
    print("[MISSION] Press Ctrl+C anytime to abort and land.")
    print()
    time.sleep(3)

    try:
        # ─────────────────────────────────────────────
        # STEP 1: Set GUIDED mode
        # ─────────────────────────────────────────────
        print("\n[STEP 1] Setting GUIDED mode...")
        set_mode(master, "GUIDED")
        time.sleep(1)

        # ─────────────────────────────────────────────
        # STEP 2: ARM
        # ─────────────────────────────────────────────
        print("\n[STEP 2] Arming...")
        arm_drone(master)
        time.sleep(2)

        # ─────────────────────────────────────────────
        # STEP 3: TAKEOFF TO 5M
        # ─────────────────────────────────────────────
        print("\n[STEP 3] Takeoff to 5m...")
        takeoff_and_wait(master, TAKEOFF_ALT)
        time.sleep(2)   # Stabilize at altitude

        # ─────────────────────────────────────────────
        # STEP 4: START DETECTION THREAD
        # ─────────────────────────────────────────────
        print("\n[STEP 4] Starting camera detection...")
        det_thread = threading.Thread(
            target=run_detection,
            args=(cam, cam_type, sess, input_name, label_map, log_writer),
            daemon=True
        )
        det_thread.start()
        time.sleep(1)   # Give camera thread time to warm up

        # ─────────────────────────────────────────────
        # STEP 5: MOVE FORWARD + DETECT LOOP
        # ─────────────────────────────────────────────
        print("\n[STEP 5] Moving forward — searching for diseased paddy...\n")

        while not stop_flag:

            if not disease_detected:
                # ── No disease → keep moving forward ──
                move_forward(master, FORWARD_SPEED)
                time.sleep(0.2)

            else:
                # ── Disease found! ─────────────────────

                # 1. Stop moving — hover in place
                print(f"\n[MISSION] ⚠  DISEASE: {detected_label} ({detected_conf*100:.1f}%)")
                print("[MISSION] Hovering...")
                hover(master)
                time.sleep(2)   # Stabilize hover

                # 2. Activate pump — spray pesticide
                pump_on()
                print(f"[MISSION] Spraying for {SPRAY_DURATION}s...")
                time.sleep(SPRAY_DURATION)
                pump_off()

                # 3. Reset detection flag
                disease_detected = False
                print("[MISSION] Spray done — resuming search...\n")
                time.sleep(1)

    except KeyboardInterrupt:
        print("\n\n[ABORT] Ctrl+C received — landing safely!")

    finally:
        # ─────────────────────────────────────────────
        # CLEANUP: Stop everything, land, disarm
        # ─────────────────────────────────────────────
        stop_flag = True
        pump_off()
        land_drone(master)

        print("[MISSION] Waiting for landing...")
        time.sleep(6)
        disarm_drone(master)

        release_camera(cam, cam_type)
        cleanup_gpio()
        if log_file:
            log_file.close()
            print(f"[LOG] Saved to {fname}")

        print("\n[DONE] Mission complete.")

if __name__ == "__main__":
    main()