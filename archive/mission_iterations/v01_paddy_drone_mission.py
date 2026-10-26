"""
paddy_drone_mission.py
======================
Full autonomous paddy disease detection + spray mission.

Flow:
  1. Arm → takeoff to 5m
  2. Move forward searching for diseased paddy
  3. Disease detected → hover → activate pump via GPIO relay
  4. Spray done → resume forward search
  5. Ctrl+C → land safely

Hardware:
  - Pixhawk via /dev/ttyS0 (UART)
  - Pi Camera (picamera2) or USB camera
  - Relay on GPIO 17
"""

import time
import json
import threading
import sys
import argparse
from datetime import datetime
import csv

import cv2
import numpy as np
import onnxruntime as ort

try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    print("[WARN] RPi.GPIO not available — relay will be simulated")
    GPIO_AVAILABLE = False

from pymavlink import mavutil

# ═══════════════════════════════════════════════════════
#  CONFIG — Edit these values
# ═══════════════════════════════════════════════════════

SERIAL_PORT     = "/dev/ttyS0"
BAUD_RATE       = 57600

MODEL_PATH      = "/home/raspberrypi/dronepaddy_env/paddy_model.onnx"
LABEL_MAP_PATH  = "/home/raspberrypi/dronepaddy_env/label_map.json"

TAKEOFF_ALT     = 5.0        # meters
FORWARD_SPEED   = 0.5        # m/s (slow search speed)
SPRAY_DURATION  = 5.0        # seconds to spray per detection
CONFIDENCE_MIN  = 0.75       # minimum confidence to trigger spray
FRAME_SKIP      = 3          # run inference every N frames

RELAY_PIN       = 17         # GPIO BCM pin for relay
IMAGE_SIZE      = 224

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DISEASE_LABELS = {
    "bacterial_leaf_blight", "bacterial_leaf_streak",
    "bacterial_panicle_blight", "blast", "brown_spot",
    "dead_heart", "downy_mildew", "hispa", "tungro"
}

# ═══════════════════════════════════════════════════════
#  GPIO / RELAY
# ═══════════════════════════════════════════════════════

def setup_gpio():
    if not GPIO_AVAILABLE:
        return
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(RELAY_PIN, GPIO.OUT)
    GPIO.output(RELAY_PIN, GPIO.LOW)   # Pump OFF at start
    print("[GPIO] Relay pin configured on GPIO", RELAY_PIN)

def pump_on():
    print("[PUMP] ON — spraying pesticide")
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
#  MAVLINK HELPERS
# ═══════════════════════════════════════════════════════

def connect_pixhawk():
    print(f"[MAV] Connecting to Pixhawk on {SERIAL_PORT}...")
    master = mavutil.mavlink_connection(SERIAL_PORT, baud=BAUD_RATE)
    master.wait_heartbeat()
    print(f"[MAV] Heartbeat received! System {master.target_system}")
    return master

def set_mode(master, mode_name):
    mode_id = master.mode_mapping()[mode_name]
    master.mav.set_mode_send(
        master.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id
    )
    # Wait for mode confirmation
    for _ in range(10):
        msg = master.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if msg:
            current = mavutil.mode_string_v10(msg)
            if current == mode_name:
                print(f"[MAV] Mode confirmed: {mode_name}")
                return True
        time.sleep(0.5)
    print(f"[MAV] Mode set to {mode_name} (unconfirmed)")
    return True

def arm_drone(master):
    print("[MAV] Arming...")
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 1, 0, 0, 0, 0, 0, 0
    )
    # Wait for armed confirmation
    for _ in range(20):
        msg = master.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if msg and msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
            print("[MAV] Armed!")
            return True
        time.sleep(0.5)
    print("[MAV] Armed (unconfirmed)")
    return True

def disarm_drone(master):
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 0, 0, 0, 0, 0, 0, 0
    )
    print("[MAV] Disarmed")

def takeoff(master, altitude):
    print(f"[MAV] Taking off to {altitude}m...")
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
        0, 0, 0, 0, 0, 0, 0, altitude
    )
    # Wait until altitude reached
    print(f"[MAV] Climbing to {altitude}m...")
    while True:
        msg = master.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
        if msg:
            current_alt = msg.relative_alt / 1000.0  # mm to meters
            print(f"[MAV] Altitude: {current_alt:.1f}m", end='\r')
            if current_alt >= altitude * 0.90:        # 90% of target
                print(f"\n[MAV] Reached {current_alt:.1f}m — takeoff complete")
                break
        time.sleep(0.5)

def land(master):
    print("[MAV] Landing...")
    set_mode(master, "LAND")

def hover(master):
    """Stop all movement — hold current position."""
    master.mav.set_position_target_local_ned_send(
        0,
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_FRAME_LOCAL_NED,
        0b0000111111000111,  # velocity control, ignore position
        0, 0, 0,             # position (ignored)
        0, 0, 0,             # velocity = 0 (hover)
        0, 0, 0,
        0, 0
    )

def move_forward(master, speed=FORWARD_SPEED):
    """Move forward (North in local NED frame) at given speed m/s."""
    master.mav.set_position_target_local_ned_send(
        0,
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
        0b0000111111000111,  # velocity only
        0, 0, 0,
        speed, 0, 0,         # vx = forward, vy = 0, vz = 0
        0, 0, 0,
        0, 0
    )

def get_altitude(master):
    msg = master.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=1)
    if msg:
        return msg.relative_alt / 1000.0
    return 0.0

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
        print("[CAM] Initialised via picamera2")
        return cam, "picamera2"
    except Exception as e:
        print(f"[CAM] picamera2 failed ({e}), trying OpenCV...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[CAM] No camera found!")
            sys.exit(1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print("[CAM] Initialised via OpenCV")
        return cap, "opencv"

def read_frame(cam, cam_type):
    if cam_type == "picamera2":
        return cam.capture_array()
    else:
        ret, frame = cam.read()
        return frame if ret else None

def release_camera(cam, cam_type):
    if cam_type == "picamera2":
        cam.stop()
    else:
        cam.release()

# ═══════════════════════════════════════════════════════
#  INFERENCE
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
    # Warmup
    dummy = np.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    sess.run(None, {input_name: dummy})
    print(f"[AI] Model ready. Input: '{input_name}'")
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
    logits = sess.run(None, {input_name: inp})[0]
    probs  = softmax(logits[0])
    idx    = int(np.argmax(probs))
    return label_map[str(idx)], float(probs[idx])

# ═══════════════════════════════════════════════════════
#  MISSION STATE MACHINE
# ═══════════════════════════════════════════════════════

class MissionState:
    IDLE      = "IDLE"
    TAKEOFF   = "TAKEOFF"
    SEARCHING = "SEARCHING"
    HOVERING  = "HOVERING"
    SPRAYING  = "SPRAYING"
    LANDING   = "LANDING"

# Shared state between threads
state        = MissionState.IDLE
detection_label    = None
detection_confidence = 0.0
stop_flag    = False

# ═══════════════════════════════════════════════════════
#  DETECTION THREAD
# ═══════════════════════════════════════════════════════

def detection_thread(cam, cam_type, sess, input_name, label_map, log_writer=None):
    global state, detection_label, detection_confidence, stop_flag

    frame_count = 0
    print("[CAM] Detection thread started")

    while not stop_flag:
        frame = read_frame(cam, cam_type)
        if frame is None:
            continue

        frame_count += 1
        if frame_count % FRAME_SKIP != 0:
            continue

        label, confidence = predict(sess, input_name, frame, label_map)
        ts = datetime.now().strftime("%H:%M:%S")

        is_disease = label in DISEASE_LABELS and confidence >= CONFIDENCE_MIN

        if is_disease:
            print(f"[AI]  {ts}  *** {label} ({confidence*100:.1f}%) *** DISEASE DETECTED")
        else:
            print(f"[AI]  {ts}  {label} ({confidence*100:.1f}%)")

        if log_writer:
            log_writer.writerow([ts, label, f"{confidence:.4f}", "DISEASE" if is_disease else "OK"])

        # Update shared detection state
        if is_disease and state == MissionState.SEARCHING:
            detection_label      = label
            detection_confidence = confidence
            state = MissionState.HOVERING   # Signal flight thread

        time.sleep(0.05)

# ═══════════════════════════════════════════════════════
#  FLIGHT THREAD
# ═══════════════════════════════════════════════════════

def flight_thread(master):
    global state, stop_flag

    # ── 1. Arm and takeoff ────────────────────────────
    state = MissionState.TAKEOFF
    master.parameters = {}
    master.mav.param_set_send(
        master.target_system,
        master.target_component,
        b'ARMING_CHECK',
        0,
        mavutil.mavlink.MAV_PARAM_TYPE_REAL32
    )
    time.sleep(1)

    set_mode(master, "GUIDED")
    time.sleep(1)
    arm_drone(master)
    time.sleep(2)
    takeoff(master, TAKEOFF_ALT)
    time.sleep(2)

    # ── 2. Start searching ────────────────────────────
    state = MissionState.SEARCHING
    print("[MISSION] Searching for diseased paddy...")

    while not stop_flag:

        # ── SEARCHING: move forward ───────────────────
        if state == MissionState.SEARCHING:
            move_forward(master, FORWARD_SPEED)
            time.sleep(0.2)

        # ── HOVERING: stop and prepare to spray ───────
        elif state == MissionState.HOVERING:
            print(f"[MISSION] Hovering — {detection_label} ({detection_confidence*100:.1f}%)")
            hover(master)
            time.sleep(1.0)   # Stabilize for 1 second
            state = MissionState.SPRAYING

        # ── SPRAYING: activate pump ───────────────────
        elif state == MissionState.SPRAYING:
            pump_on()
            print(f"[MISSION] Spraying for {SPRAY_DURATION}s...")
            time.sleep(SPRAY_DURATION)
            pump_off()
            print("[MISSION] Spray complete — resuming search")
            time.sleep(1.0)
            state = MissionState.SEARCHING

        # ── LANDING ───────────────────────────────────
        elif state == MissionState.LANDING:
            break

    # ── 3. Land ───────────────────────────────────────
    print("[MISSION] Landing...")
    land(master)
    time.sleep(5)
    disarm_drone(master)

# ═══════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════

def main():
    global stop_flag, state

    parser = argparse.ArgumentParser()
    parser.add_argument("--save-log",   action="store_true")
    parser.add_argument("--display",    action="store_true")
    args = parser.parse_args()

    print("=" * 55)
    print("   Paddy Disease Detection Drone Mission")
    print("=" * 55)

    # ── Setup GPIO
    setup_gpio()

    # ── Connect Pixhawk
    master = connect_pixhawk()

    # ── Load AI model
    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    sess, input_name = load_model()

    # ── Init camera
    cam, cam_type = init_camera()

    # ── Optional CSV log
    log_file, log_writer = None, None
    if args.save_log:
        fname = f"mission_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        log_file = open(fname, "w", newline="")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["timestamp", "label", "confidence", "status"])
        print(f"[LOG] Saving to {fname}")

    print("\n[MISSION] Starting in 3 seconds... (Ctrl+C to abort)\n")
    time.sleep(3)

    # ── Start threads
    det_thread = threading.Thread(
        target=detection_thread,
        args=(cam, cam_type, sess, input_name, label_map, log_writer),
        daemon=True
    )
    flt_thread = threading.Thread(
        target=flight_thread,
        args=(master,),
        daemon=True
    )

    det_thread.start()
    flt_thread.start()

    # ── Main thread waits for Ctrl+C
    try:
        while flt_thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[ABORT] Ctrl+C — landing now!")
        stop_flag = True
        state = MissionState.LANDING
        pump_off()
        land(master)
        time.sleep(5)
        disarm_drone(master)

    finally:
        stop_flag = True
        pump_off()
        cleanup_gpio()
        release_camera(cam, cam_type)
        if log_file:
            log_file.close()
        print("[DONE] Mission ended.")

if __name__ == "__main__":
    main()