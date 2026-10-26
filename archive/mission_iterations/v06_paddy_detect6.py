"""
paddy_drone_mission.py
======================
Fixed version with working motor control:
  - Uses GUIDED mode for direct control
  - Proper takeoff command instead of throttle override
  - Fixed altitude reading
  - Active LOW relay support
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
    print("[WARN] RPi.GPIO not available — relay simulated")
    GPIO_AVAILABLE = False

# ═══════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════

SERIAL_PORT    = "/dev/ttyS0"
BAUD_RATE      = 57600

MODEL_PATH     = "/home/raspberrypi/dronepaddy_env/paddy_model.onnx"
LABEL_MAP_PATH = "/home/raspberrypi/dronepaddy_env/label_map.json"

TAKEOFF_ALT    = 5.0
FORWARD_SPEED  = 0.5  # m/s
SPRAY_DURATION = 5.0
CONFIDENCE_MIN = 0.75
FRAME_SKIP     = 3

RELAY_PIN      = 17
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

disease_detected = False
detected_label   = ""
detected_conf    = 0.0
stop_flag        = False
is_spraying      = False

# ═══════════════════════════════════════════════════════
#  GPIO (Active LOW Relay)
# ═══════════════════════════════════════════════════════

def setup_gpio():
    """Initialize GPIO for active LOW relay (LOW=ON, HIGH=OFF)"""
    if not GPIO_AVAILABLE:
        return
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(RELAY_PIN, GPIO.OUT)
    GPIO.output(RELAY_PIN, GPIO.HIGH)  # HIGH = OFF
    print(f"[GPIO] Relay ready on pin {RELAY_PIN} (Active LOW)")

def pump_on():
    """Turn pump ON - sets GPIO LOW"""
    print("[PUMP] ON - Spraying started")
    if GPIO_AVAILABLE:
        GPIO.output(RELAY_PIN, GPIO.LOW)

def pump_off():
    """Turn pump OFF - sets GPIO HIGH"""
    print("[PUMP] OFF - Spraying stopped")
    if GPIO_AVAILABLE:
        GPIO.output(RELAY_PIN, GPIO.HIGH)

def cleanup_gpio():
    pump_off()
    if GPIO_AVAILABLE:
        GPIO.cleanup()

# ═══════════════════════════════════════════════════════
#  PIXHAWK - FIXED FOR MOTOR CONTROL
# ═══════════════════════════════════════════════════════

def connect_pixhawk():
    print(f"[MAV] Connecting on {SERIAL_PORT}...")
    master = mavutil.mavlink_connection(SERIAL_PORT, baud=BAUD_RATE)
    master.wait_heartbeat()
    print(f"[MAV] Heartbeat from system {master.target_system}")
    
    # Request all data streams
    master.mav.request_data_stream_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_ALL,
        10, 1
    )
    time.sleep(1)
    return master

def set_mode(master, mode_name):
    """Set flight mode"""
    if mode_name not in master.mode_mapping():
        print(f"[MAV] Mode {mode_name} not available")
        return False
    
    mode_id = master.mode_mapping()[mode_name]
    master.mav.set_mode_send(
        master.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id
    )
    
    # Wait for mode change confirmation
    start = time.time()
    while time.time() - start < 5:
        msg = master.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if msg and msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED:
            if mavutil.mode_string_v10(msg) == mode_name:
                print(f"[MAV] Mode: {mode_name}")
                return True
    return False

def arm_drone(master):
    """Arm the drone"""
    print("[MAV] Arming...")
    master.arducopter_arm()
    
    # Wait for arming
    start = time.time()
    while time.time() - start < 10:
        master.mav.param_request_read_send(
            master.target_system, master.target_component,
            b'ARMING_CHECK', -1
        )
        time.sleep(1)
        
        msg = master.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if msg and msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
            print("[MAV] Armed!")
            return True
    
    print("[MAV] Arming failed - check pre-arm checks")
    return False

def takeoff_guided(master, altitude):
    """Takeoff using GUIDED mode command (reliable)"""
    print(f"\n[TAKEOFF] Taking off to {altitude}m using GUIDED mode...")
    
    # Ensure we're in GUIDED mode
    set_mode(master, "GUIDED")
    time.sleep(1)
    
    # Send takeoff command
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
        0, 0, 0, 0, 0, 0, 0, altitude
    )
    
    # Monitor altitude until target reached
    timeout = time.time() + 30
    last_alt = 0
    
    while time.time() < timeout:
        alt = get_altitude(master)
        print(f"[TAKEOFF] Altitude: {alt:.1f}m / {altitude}m", end='\r')
        
        if alt >= altitude * 0.85:
            print(f"\n[TAKEOFF] Reached {alt:.1f}m!")
            return True
        
        time.sleep(0.5)
    
    print(f"\n[TAKEOFF] Timeout at {last_alt:.1f}m")
    return False

def get_altitude(master):
    """Get current altitude"""
    # Try GLOBAL_POSITION_INT first
    msg = master.recv_match(type='GLOBAL_POSITION_INT', blocking=False, timeout=0.5)
    if msg:
        return msg.relative_alt / 1000.0
    
    # Fallback to VFR_HUD
    msg = master.recv_match(type='VFR_HUD', blocking=False, timeout=0.5)
    if msg:
        return msg.alt
    
    return 0.0

def move_forward(master, speed):
    """Move forward at specified speed (m/s) in GUIDED mode"""
    # Get current position
    msg = master.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=1)
    if not msg:
        return
    
    # Send velocity command in body frame
    master.mav.set_position_target_local_ned_send(
        0, master.target_system, master.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_NED,  # Body frame
        0b0000111111000111,  # Type mask: use velocity
        0, 0, 0,  # position
        speed, 0, 0,  # velocity forward
        0, 0, 0,  # acceleration
        0, 0  # yaw, yaw_rate
    )

def hover_in_place(master):
    """Stop all movement and hover"""
    master.mav.set_position_target_local_ned_send(
        0, master.target_system, master.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_NED,
        0b0000111111000111,
        0, 0, 0,  # position
        0, 0, 0,  # zero velocity
        0, 0, 0,  # acceleration
        0, 0
    )

def land_drone(master):
    """Land the drone"""
    print("[MAV] Landing...")
    set_mode(master, "LAND")
    
    # Wait for landing
    timeout = time.time() + 30
    while time.time() < timeout:
        alt = get_altitude(master)
        print(f"[LAND] Altitude: {alt:.1f}m", end='\r')
        if alt < 0.3:
            print("\n[LAND] Landed!")
            break
        time.sleep(1)

def disarm_drone(master):
    """Disarm motors"""
    print("[MAV] Disarming...")
    master.mav.command_long_send(
        master.target_system, master.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 0, 0, 0, 0, 0, 0, 0
    )
    time.sleep(2)
    print("[MAV] Disarmed")

# ═══════════════════════════════════════════════════════
#  CAMERA
# ═══════════════════════════════════════════════════════

def init_camera():
    """Initialize camera (USB fallback)"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[CAM] No camera found!")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("[CAM] USB camera ready")
    return cap, "opencv"

def read_frame(cam, cam_type):
    ret, frame = cam.read()
    return frame if ret else None

def release_camera(cam, cam_type):
    cam.release()

# ═══════════════════════════════════════════════════════
#  AI INFERENCE
# ═══════════════════════════════════════════════════════

def load_model():
    print("[AI] Loading ONNX model...")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    print("[AI] Model ready")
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
    inp = preprocess(frame)
    out = sess.run(None, {input_name: inp})[0]
    probs = softmax(out[0])
    idx = int(np.argmax(probs))
    return label_map[str(idx)], float(probs[idx])

# ═══════════════════════════════════════════════════════
#  DETECTION THREAD
# ═══════════════════════════════════════════════════════

def run_detection(cam, cam_type, sess, input_name, label_map, log_writer):
    global disease_detected, detected_label, detected_conf, stop_flag, is_spraying
    
    frame_count = 0
    print("[AI] Detection started...")
    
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
        
        if is_disease and not disease_detected and not is_spraying:
            print(f"\n[AI] *** {label} ({conf*100:.1f}%) *** DISEASE DETECTED!")
            detected_label = label
            detected_conf = conf
            disease_detected = True
        elif not is_disease and not is_spraying:
            print(f"[AI] {label} ({conf*100:.1f}%)", end='\r')
        
        if log_writer:
            log_writer.writerow([ts, label, f"{conf:.4f}", "DISEASE" if is_disease else "OK"])
        
        time.sleep(0.05)

# ═══════════════════════════════════════════════════════
#  SPRAY FUNCTION
# ═══════════════════════════════════════════════════════

def spray_and_wait(master):
    global disease_detected, is_spraying
    
    is_spraying = True
    
    print(f"\n[SPRAY] Stopping for {SPRAY_DURATION} seconds...")
    hover_in_place(master)
    time.sleep(1)
    
    print(f"[SPRAY] Activating pump...")
    pump_on()
    
    # Spray for duration
    spray_start = time.time()
    while time.time() - spray_start < SPRAY_DURATION:
        hover_in_place(master)  # Maintain position
        remaining = SPRAY_DURATION - (time.time() - spray_start)
        print(f"[SPRAY] {remaining:.1f}s remaining", end='\r')
        time.sleep(0.1)
    
    print(f"\n[SPRAY] Complete!")
    pump_off()
    
    disease_detected = False
    is_spraying = False
    time.sleep(1)

# ═══════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════

def main():
    global disease_detected, stop_flag, is_spraying
    
    print("=" * 55)
    print("   Paddy Disease Detection Drone Mission")
    print("   Using GUIDED mode for reliable control")
    print("=" * 55)
    
    setup_gpio()
    
    # Connect to Pixhawk
    master = connect_pixhawk()
    
    # Load model and labels
    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    sess, input_name = load_model()
    
    # Initialize camera
    cam, cam_type = init_camera()
    
    # Setup logging
    fname = f"mission_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    log_file = open(fname, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow(["timestamp", "label", "confidence", "status"])
    print(f"[LOG] Saving to {fname}")
    
    print("\n[MISSION] Starting in 3 seconds... Ctrl+C to abort")
    print("[MISSION] REMOVE PROPS for bench testing!\n")
    time.sleep(3)
    
    try:
        # Arm the drone
        print("\n[STEP 1] Arming...")
        if not arm_drone(master):
            print("[ERROR] Failed to arm - check Pixhawk")
            return
        
        # Takeoff
        print("\n[STEP 2] Takeoff...")
        if not takeoff_guided(master, TAKEOFF_ALT):
            print("[ERROR] Takeoff failed")
            land_drone(master)
            return
        
        # Start detection thread
        print("\n[STEP 3] Starting detection...")
        det_thread = threading.Thread(
            target=run_detection,
            args=(cam, cam_type, sess, input_name, label_map, log_writer),
            daemon=True
        )
        det_thread.start()
        time.sleep(2)
        
        # Main mission loop
        print("\n[STEP 4] Searching field...\n")
        
        while not stop_flag:
            if disease_detected and not is_spraying:
                print(f"\n[MISSION] Disease: {detected_label}")
                spray_and_wait(master)
                print("[MISSION] Resuming search...\n")
            elif not is_spraying:
                move_forward(master, FORWARD_SPEED)
                time.sleep(0.2)
            else:
                time.sleep(0.1)
    
    except KeyboardInterrupt:
        print("\n[ABORT] User interrupted")
    
    finally:
        stop_flag = True
        pump_off()
        land_drone(master)
        time.sleep(3)
        disarm_drone(master)
        release_camera(cam, cam_type)
        cleanup_gpio()
        log_file.close()
        print(f"[LOG] Saved to {fname}")
        print("[DONE] Mission complete")

if __name__ == "__main__":
    main()