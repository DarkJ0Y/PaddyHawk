"""
paddy_drone_mission.py
======================
Fixed version:
  - Disables RC failsafe via MAVLink params
  - Fixes altitude reading (GLOBAL_POSITION_INT)
  - Disables ARMING_CHECK properly
  - Takeoff at 60% throttle
  - Drone hovers in place during 5-second spray, then resumes forward movement
  - Fixed for active LOW relay (LOW=ON, HIGH=OFF)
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

TAKEOFF_ALT    = 1.0
FORWARD_SPEED  = 0.5
SPRAY_DURATION = 5.0
CONFIDENCE_MIN = 0.75
FRAME_SKIP     = 3

RELAY_PIN      = 17
IMAGE_SIZE     = 224

# PWM throttle values
PWM_MIN      = 1000   # 0%   motors off
PWM_ARM      = 1100   # 10%  idle after arm
PWM_TAKEOFF  = 1600   # 60%  takeoff speed
PWM_HOVER    = 1500   # 50%  hover
PWM_LAND     = 1300   # 30%  slow descent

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
is_spraying      = False  # Track spraying state

# ═══════════════════════════════════════════════════════
#  GPIO (Active LOW Relay)
# ═══════════════════════════════════════════════════════

def setup_gpio():
    """Initialize GPIO for active LOW relay (LOW=ON, HIGH=OFF)"""
    if not GPIO_AVAILABLE:
        return
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(RELAY_PIN, GPIO.OUT)
    GPIO.output(RELAY_PIN, GPIO.HIGH)  # HIGH = OFF for active LOW relay
    print(f"[GPIO] Relay ready on pin {RELAY_PIN}")
    print("[GPIO] Relay type: Active LOW (LOW=ON, HIGH=OFF)")
    
    # Verify initial state
    current_state = GPIO.input(RELAY_PIN)
    if current_state == 1:
        print("[GPIO] Relay is OFF (correct initial state)")
    else:
        print("[GPIO] WARNING: Relay is ON at startup - forcing OFF")
        GPIO.output(RELAY_PIN, GPIO.HIGH)

def pump_on():
    """Turn pump ON - sets GPIO LOW for active LOW relay"""
    print("[PUMP] ON - Spraying started")
    if GPIO_AVAILABLE:
        GPIO.output(RELAY_PIN, GPIO.LOW)  # LOW turns relay ON
        print(f"[PUMP] GPIO {RELAY_PIN} = LOW (Relay ON)")

def pump_off():
    """Turn pump OFF - sets GPIO HIGH for active LOW relay"""
    print("[PUMP] OFF - Spraying stopped")
    if GPIO_AVAILABLE:
        GPIO.output(RELAY_PIN, GPIO.HIGH)  # HIGH turns relay OFF
        print(f"[PUMP] GPIO {RELAY_PIN} = HIGH (Relay OFF)")

def cleanup_gpio():
    """Clean up GPIO and ensure pump is off"""
    pump_off()  # This will set GPIO.HIGH (OFF)
    if GPIO_AVAILABLE:
        GPIO.cleanup()
        print("[GPIO] Cleanup complete")

# ═══════════════════════════════════════════════════════
#  PIXHAWK
# ═══════════════════════════════════════════════════════

def connect_pixhawk():
    print(f"[MAV] Connecting on {SERIAL_PORT}...")
    master = mavutil.mavlink_connection(SERIAL_PORT, baud=BAUD_RATE)
    master.wait_heartbeat()
    print("[MAV] Heartbeat received!")
    return master

def send_param(master, param_name, value):
    """Set a Pixhawk parameter via MAVLink."""
    master.mav.param_set_send(
        master.target_system,
        master.target_component,
        param_name.encode('utf-8'),
        float(value),
        mavutil.mavlink.MAV_PARAM_TYPE_REAL32
    )
    time.sleep(0.3)

def disable_failsafes(master):
    """
    Disable RC failsafe and arming checks.
    This is the fix for motors not spinning when
    FlySky transmitter is off or disconnected.
    """
    print("[MAV] Disabling failsafes and arming checks...")
    send_param(master, 'ARMING_CHECK',  0)   # no arming checks
    send_param(master, 'FS_THR_ENABLE', 0)   # no RC throttle failsafe
    send_param(master, 'FS_GCS_ENABLE', 0)   # no GCS failsafe
    send_param(master, 'MOT_SPIN_ARM',  0.10) # spin on arm
    send_param(master, 'MOT_SPIN_MIN',  0.15) # minimum spin
    time.sleep(1)
    print("[MAV] Failsafes disabled.")

def set_mode(master, mode_name):
    mode_id = master.mode_mapping()[mode_name]
    master.mav.set_mode_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id
    )
    time.sleep(2)
    print(f"[MAV] Mode: {mode_name}")

def arm_drone(master):
    print("[MAV] Arming motors...")
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 1, 0, 0, 0, 0, 0, 0
    )
    time.sleep(2)
    print("[MAV] Armed!")

def disarm_drone(master):
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 0, 0, 0, 0, 0, 0, 0
    )
    time.sleep(1)
    print("[MAV] Disarmed. Done.")

def set_throttle(master, pwm):
    """
    RC channel 3 override = throttle.
    Sends PWM directly to Pixhawk.
    """
    master.mav.rc_channels_override_send(
        master.target_system,
        master.target_component,
        0,    # ch1 roll
        0,    # ch2 pitch
        pwm,  # ch3 throttle ← this controls motor speed
        0,    # ch4 yaw
        0, 0, 0, 0
    )

def get_altitude(master):
    """
    Fixed altitude reading using GLOBAL_POSITION_INT.
    VFR_HUD was returning 0.0 — this is more reliable.
    """
    # Try GLOBAL_POSITION_INT first
    msg = master.recv_match(
        type='GLOBAL_POSITION_INT',
        blocking=True,
        timeout=1
    )
    if msg:
        alt = msg.relative_alt / 1000.0   # mm to meters
        if alt > 0:
            return alt

    # Fallback to VFR_HUD
    msg = master.recv_match(
        type='VFR_HUD',
        blocking=True,
        timeout=1
    )
    if msg:
        return msg.alt

    return 0.0

def print_alt_debug(master):
    """
    Debug function — checks which altitude messages
    are available from your Pixhawk.
    """
    print("[DEBUG] Checking altitude message sources...")
    for msg_type in ['VFR_HUD', 'GLOBAL_POSITION_INT',
                     'LOCAL_POSITION_NED', 'RAW_IMU']:
        msg = master.recv_match(type=msg_type, blocking=True, timeout=2)
        if msg:
            print(f"[DEBUG] {msg_type} received: {msg}")
        else:
            print(f"[DEBUG] {msg_type} — not available")

def takeoff_60_percent(master, target_alt):
    """
    Takeoff at exactly 60% throttle (PWM 1600).
    Uses STABILIZE mode for direct throttle control.
    """
    print(f"\n[TAKEOFF] 60% throttle (PWM {PWM_TAKEOFF})")
    print(f"[TAKEOFF] Target: {target_alt}m")

    # ── Phase 1: Smooth ramp 1100 → 1600 ─────────────
    print("[TAKEOFF] Ramping up to 60%...")
    for pwm in range(PWM_ARM, PWM_TAKEOFF + 1, 20):
        set_throttle(master, pwm)
        pct = ((pwm - 1000) / 1000) * 100
        print(f"[TAKEOFF] Ramp: {pwm} PWM ({pct:.0f}%)", end='\r')
        time.sleep(0.08)
    print(f"\n[TAKEOFF] Reached 60% — climbing...")

    # ── Phase 2: Hold 60% until target altitude ───────
    timeout   = time.time() + 30
    last_alt  = 0.0

    while time.time() < timeout:
        set_throttle(master, PWM_TAKEOFF)

        alt = get_altitude(master)

        # If altitude still 0, check if motors are spinning
        if alt == 0.0 and (time.time() - (timeout - 30)) > 5:
            print(f"\n[TAKEOFF] Alt still 0.0m after 5s — "
                  f"motors may not be spinning")
            print("[TAKEOFF] Check: ESC powered? Props removed? "
                  f"Battery connected?")

        print(f"[TAKEOFF] Alt: {alt:.2f}m / {target_alt}m  "
              f"PWM: {PWM_TAKEOFF}", end='\r')

        if alt >= target_alt * 0.85:
            print(f"\n[TAKEOFF] Reached {alt:.2f}m — target hit!")
            break

        last_alt = alt
        time.sleep(0.1)
    else:
        print(f"\n[TAKEOFF] Timeout at {last_alt:.2f}m")
        print("[TAKEOFF] Possible causes:")
        print("          1. FlySky transmitter OFF → FS_THR_ENABLE still on")
        print("          2. Battery not connected to ESC")
        print("          3. Barometer not calibrated")
        print("          4. MOT_SPIN_MIN too high")

    # ── Phase 3: Smooth reduce to hover ──────────────
    print("[TAKEOFF] Reducing to hover throttle...")
    for pwm in range(PWM_TAKEOFF, PWM_HOVER - 1, -10):
        set_throttle(master, pwm)
        time.sleep(0.05)

    set_throttle(master, PWM_HOVER)
    alt = get_altitude(master)
    print(f"[TAKEOFF] Hovering at {alt:.2f}m (PWM {PWM_HOVER} = 50%)")

def hover_in_place(master):
    """Command drone to maintain position (hover)"""
    master.mav.set_position_target_local_ned_send(
        0,
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
        0b0000111111000111,
        0, 0, 0,        # position (x,y,z)
        0, 0, 0,        # velocity (vx,vy,vz)
        0, 0, 0,        # acceleration (afx, afy, afz)
        0, 0            # yaw, yaw_rate
    )

def move_forward(master, speed):
    """Command drone to move forward at specified speed"""
    master.mav.set_position_target_local_ned_send(
        0,
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
        0b0000111111000111,
        0, 0, 0,        # position (x,y,z)
        speed, 0, 0,    # velocity (vx,vy,vz) - forward in body x-axis
        0, 0, 0,        # acceleration
        0, 0            # yaw, yaw_rate
    )

def stop_movement(master):
    """Stop all movement - maintain hover"""
    master.mav.set_position_target_local_ned_send(
        0,
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
        0b0000111111000111,
        0, 0, 0,        # position
        0, 0, 0,        # zero velocity
        0, 0, 0,        # zero acceleration
        0, 0
    )

def land_drone(master):
    print("[MAV] Landing...")
    # Gradual descent before LAND mode
    for pwm in range(PWM_HOVER, PWM_LAND - 1, -10):
        set_throttle(master, pwm)
        time.sleep(0.05)
    set_mode(master, "LAND")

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
        print("[CAM] picamera2 ready")
        return cam, "picamera2"
    except Exception as e:
        print(f"[CAM] picamera2 failed ({e}), trying USB...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[CAM] No camera found!")
            sys.exit(1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print("[CAM] USB camera ready")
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
    inp   = preprocess(frame)
    out   = sess.run(None, {input_name: inp})[0]
    probs = softmax(out[0])
    idx   = int(np.argmax(probs))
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

        # Only trigger if not already spraying and not already detected
        if is_disease and not disease_detected and not is_spraying:
            print(f"\n[AI]  {ts}  *** {label} ({conf*100:.1f}%) *** DISEASE DETECTED!")
            detected_label   = label
            detected_conf    = conf
            disease_detected = True
        elif not is_disease:
            # Only print if not spraying to avoid clutter
            if not is_spraying:
                print(f"[AI]  {ts}  {label} ({conf*100:.1f}%) - No disease", end='\r')

        if log_writer:
            log_writer.writerow([ts, label, f"{conf:.4f}",
                                  "DISEASE" if is_disease else "OK"])
        time.sleep(0.05)

# ═══════════════════════════════════════════════════════
#  SPRAY THREAD
# ═══════════════════════════════════════════════════════

def spray_and_wait(master):
    """Handle spraying sequence with drone hovering"""
    global disease_detected, is_spraying
    
    is_spraying = True
    
    print(f"\n[SPRAY] Stopping drone movement for {SPRAY_DURATION} seconds...")
    stop_movement(master)  # Stop all movement
    
    # Wait 1 second to ensure drone is stable
    time.sleep(1)
    
    print(f"[SPRAY] Activating pump for {SPRAY_DURATION} seconds...")
    pump_on()  # This now sets GPIO LOW for active LOW relay
    
    # Spray for the specified duration while hovering
    spray_start = time.time()
    while time.time() - spray_start < SPRAY_DURATION:
        # Continuously send hover commands to maintain position
        hover_in_place(master)
        time.sleep(0.1)  # Send hover command frequently
        
        # Show countdown
        remaining = SPRAY_DURATION - (time.time() - spray_start)
        print(f"[SPRAY] Spraying... {remaining:.1f}s remaining", end='\r')
    
    print(f"\n[SPRAY] Spraying complete!")
    pump_off()  # This now sets GPIO HIGH for active LOW relay
    
    # Reset detection flag
    disease_detected = False
    is_spraying = False
    
    print("[SPRAY] Resuming forward movement...")
    time.sleep(1)  # Brief pause before resuming

# ═══════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════

def main():
    global disease_detected, stop_flag, is_spraying

    print()
    print("=" * 55)
    print("   Paddy Disease Detection Drone Mission")
    print("   Takeoff Speed: 60% throttle (PWM 1600)")
    print("   Spray Duration: 5 seconds with hover hold")
    print("   Relay Type: Active LOW (LOW=ON, HIGH=OFF)")
    print("=" * 55)
    print()

    setup_gpio()
    master = connect_pixhawk()

    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    sess, input_name = load_model()
    cam, cam_type    = init_camera()

    fname      = f"mission_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    log_file   = open(fname, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow(["timestamp", "label", "confidence", "status"])
    print(f"[LOG] Saving to {fname}")

    print("\n[MISSION] Starting in 3 seconds... Ctrl+C to abort")
    print("[MISSION] REMOVE PROPS if bench testing!\n")
    time.sleep(3)

    try:
        # ─────────────────────────────────────────────
        # STEP 0: DISABLE FAILSAFES
        # ─────────────────────────────────────────────
        print("[STEP 0] Disabling failsafes...")
        disable_failsafes(master)

        # ─────────────────────────────────────────────
        # STEP 1: STABILIZE MODE + ARM
        # ─────────────────────────────────────────────
        print("\n[STEP 1] Setting STABILIZE mode...")
        set_mode(master, "STABILIZE")

        print("\n[STEP 2] Arming...")
        arm_drone(master)
        time.sleep(1)

        # ─────────────────────────────────────────────
        # DEBUG: Check altitude messages
        # ─────────────────────────────────────────────
        print("\n[DEBUG] Checking altitude sensors...")
        print_alt_debug(master)

        # ─────────────────────────────────────────────
        # STEP 3: TAKEOFF AT 60%
        # ─────────────────────────────────────────────
        print("\n[STEP 3] Takeoff at 60% throttle...")
        takeoff_60_percent(master, TAKEOFF_ALT)
        time.sleep(2)

        # ─────────────────────────────────────────────
        # STEP 4: GUIDED MODE FOR AUTONOMOUS FLIGHT
        # ─────────────────────────────────────────────
        print("\n[STEP 4] Switching to GUIDED...")
        set_mode(master, "GUIDED")
        time.sleep(1)

        # ─────────────────────────────────────────────
        # STEP 5: START DETECTION
        # ─────────────────────────────────────────────
        print("\n[STEP 5] Starting camera detection...")
        det_thread = threading.Thread(
            target=run_detection,
            args=(cam, cam_type, sess, input_name, label_map, log_writer),
            daemon=True
        )
        det_thread.start()
        time.sleep(1)

        # ─────────────────────────────────────────────
        # STEP 6: SEARCH AND SPRAY LOOP
        # ─────────────────────────────────────────────
        print("\n[STEP 6] Searching paddy field...\n")

        while not stop_flag:
            if disease_detected and not is_spraying:
                # Disease detected - stop and spray
                print(f"\n[MISSION] DISEASE DETECTED: {detected_label} "
                      f"({detected_conf*100:.1f}%)")
                print(f"[MISSION] Stopping drone and initiating spray sequence...")
                
                # Perform spray sequence (drone will hover during this)
                spray_and_wait(master)
                
                print("[MISSION] Spray sequence complete. Continuing search...\n")
                
                # Small delay before resuming forward movement
                time.sleep(1)
            
            elif not is_spraying:
                # No disease detected and not spraying - move forward
                move_forward(master, FORWARD_SPEED)
                time.sleep(0.2)
            else:
                # Currently spraying - just maintain hover (already handled in spray_and_wait)
                time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n[ABORT] Landing safely!")

    finally:
        stop_flag = True
        if is_spraying:
            pump_off()  # Ensure pump is off if interrupted during spray
        land_drone(master)
        print("[MISSION] Waiting for landing...")
        time.sleep(6)
        disarm_drone(master)
        release_camera(cam, cam_type)
        cleanup_gpio()
        log_file.close()
        print(f"[LOG] Saved to {fname}")
        print("[DONE] Mission complete.")

#!/usr/bin/env python3
from pymavlink import mavutil
import time

def diagnose():
    ports = ['/dev/ttyS0', '/dev/ttyAMA0', '/dev/serial0']
    bauds = [57600, 115200]
    
    for port in ports:
        for baud in bauds:
            print(f"\n=== Testing {port} at {baud} ===")
            try:
                master = mavutil.mavlink_connection(port, baud=baud)
                print("Waiting for heartbeat...")
                master.wait_heartbeat(timeout=3)
                print(f"✓ Heartbeat received! System: {master.target_system}")
                
                # Request data
                master.mav.request_data_stream_send(
                    master.target_system,
                    master.target_component,
                    mavutil.mavlink.MAV_DATA_STREAM_ALL,
                    10, 1
                )
                
                # Listen for 5 seconds
                print("Listening for messages...")
                messages = {}
                start = time.time()
                while time.time() - start < 5:
                    msg = master.recv_match(blocking=False)
                    if msg:
                        t = msg.get_type()
                        messages[t] = messages.get(t, 0) + 1
                        print(f"  Received: {t}")
                
                print(f"\nSummary: {len(messages)} message types")
                if 'GLOBAL_POSITION_INT' in messages:
                    print("✓ POSITION DATA AVAILABLE!")
                    return True
                    
            except Exception as e:
                print(f"✗ Failed: {e}")
    
    print("\n❌ Could not establish data link with Pixhawk!")
    return False


if __name__ == "__main__":
    diagnose()
    main()