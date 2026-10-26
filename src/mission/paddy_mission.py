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
  - UPDATED: Drone moves 3 meters forward, then stops and lands

FIXES IN THIS VERSION:
  - RC override channels 1,2,4 now send 1500 (center) instead of 0
    Sending 0 means "release to RC input" which is undefined when
    transmitter is off, causing Pixhawk to reject throttle commands.
  - RC override released cleanly before switching to GUIDED mode
  - Added request_data_stream so altitude telemetry actually arrives
  - Added COMMAND_ACK checking for arm
  - Fixed time_boot_ms in velocity commands (was 0)
"""

import time
import json
import threading
import sys
import csv
from datetime import datetime
from math import radians, sin, cos, sqrt, atan2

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
FORWARD_DISTANCE = 3.0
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
PWM_NEUTRAL  = 1500   # center stick for roll/pitch/yaw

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
mission_complete = False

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
        GPIO.output(RELAY_PIN, GPIO.LOW)
        print(f"[PUMP] GPIO {RELAY_PIN} = LOW (Relay ON)")

def pump_off():
    """Turn pump OFF - sets GPIO HIGH for active LOW relay"""
    print("[PUMP] OFF - Spraying stopped")
    if GPIO_AVAILABLE:
        GPIO.output(RELAY_PIN, GPIO.HIGH)
        print(f"[PUMP] GPIO {RELAY_PIN} = HIGH (Relay OFF)")

def cleanup_gpio():
    """Clean up GPIO and ensure pump is off"""
    pump_off()
    if GPIO_AVAILABLE:
        GPIO.cleanup()
        print("[GPIO] Cleanup complete")

# ═══════════════════════════════════════════════════════
#  PIXHAWK
# ═══════════════════════════════════════════════════════

def get_time_boot_ms():
    """Return a proper time_boot_ms value instead of hardcoded 0."""
    return int(time.time() * 1000) & 0xFFFFFFFF

def connect_pixhawk():
    print(f"[MAV] Connecting on {SERIAL_PORT}...")
    master = mavutil.mavlink_connection(SERIAL_PORT, baud=BAUD_RATE)
    master.wait_heartbeat()
    print("[MAV] Heartbeat received!")
    return master

def request_telemetry(master):
    """
    Request data streams from Pixhawk.
    Without this, GLOBAL_POSITION_INT and VFR_HUD may never arrive.
    """
    print("[MAV] Requesting telemetry streams...")
    master.mav.request_data_stream_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_POSITION,
        10, 1   # 10 Hz, start
    )
    master.mav.request_data_stream_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_EXTRA1,
        10, 1
    )
    master.mav.request_data_stream_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_EXTENDED_STATUS,
        5, 1
    )
    master.mav.request_data_stream_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_RC_CHANNELS,
        5, 1
    )
    time.sleep(1)
    print("[MAV] Telemetry streams active.")

def send_param(master, param_name, value):
    """Set a Pixhawk parameter via MAVLink and verify."""
    master.mav.param_set_send(
        master.target_system,
        master.target_component,
        param_name.encode('utf-8'),
        float(value),
        mavutil.mavlink.MAV_PARAM_TYPE_REAL32
    )
    # Wait for confirmation
    ack = master.recv_match(type='PARAM_VALUE', blocking=True, timeout=3)
    if ack and ack.param_id.rstrip('\x00') == param_name:
        print(f"[MAV]   {param_name} = {ack.param_value} (confirmed)")
    else:
        print(f"[MAV]   {param_name} = {value} (NOT confirmed — proceeding anyway)")
    time.sleep(0.3)

def disable_failsafes(master):
    """
    Disable RC failsafe and arming checks.
    Required when FlySky transmitter is off or disconnected.
    """
    print("[MAV] Disabling failsafes and arming checks...")
    send_param(master, 'ARMING_CHECK',  0)
    send_param(master, 'FS_THR_ENABLE', 0)
    send_param(master, 'FS_GCS_ENABLE', 0)
    send_param(master, 'MOT_SPIN_ARM',  0.10)
    send_param(master, 'MOT_SPIN_MIN',  0.15)
    time.sleep(1)
    print("[MAV] Failsafes disabled.")

def set_mode(master, mode_name):
    mode_id = master.mode_mapping()[mode_name]
    master.mav.set_mode_send(
        master.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id
    )
    # Verify mode change
    for _ in range(20):
        msg = master.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if msg:
            current = mavutil.mode_string_v10(msg)
            if current == mode_name:
                print(f"[MAV] Mode: {mode_name} (confirmed)")
                return True
        time.sleep(0.3)
    print(f"[MAV] Mode: {mode_name} (NOT confirmed — proceeding)")
    return False

def arm_drone(master):
    print("[MAV] Arming motors...")
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 1, 0, 0, 0, 0, 0, 0
    )

    # Check COMMAND_ACK
    ack = master.recv_match(type='COMMAND_ACK', blocking=True, timeout=5)
    if ack and ack.command == mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM:
        if ack.result == mavutil.mavlink.MAV_RESULT_ACCEPTED:
            print("[MAV] Arm command ACCEPTED!")
        else:
            print(f"[MAV] Arm command REJECTED (result={ack.result})")
            print("[MAV]   Check: battery? GPS? pre-arm failures?")
            sys.exit(1)
    else:
        print("[MAV] No ACK received for arm — proceeding with caution")

    # Verify armed flag
    for _ in range(30):
        msg = master.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if msg and (msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
            print("[MAV] ARMED confirmed via heartbeat!")
            return
        time.sleep(0.5)
    print("[MAV] Armed flag not seen — motors may not spin")

def disarm_drone(master):
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 0, 0, 0, 0, 0, 0, 0
    )
    time.sleep(1)
    print("[MAV] Disarmed.")

def set_throttle(master, pwm):
    """
    RC channel 3 override = throttle.

    FIX: Channels 1,2,4 are set to 1500 (center/neutral) instead of 0.
    Sending 0 means "release override to RC input." When the transmitter
    is off, there IS no RC input, so the Pixhawk sees undefined values
    on those channels and may refuse to spin motors or behave erratically.

    Sending 1500 = center stick = level flight, no yaw.
    """
    master.mav.rc_channels_override_send(
        master.target_system,
        master.target_component,
        PWM_NEUTRAL,  # ch1 roll      — center (was 0)
        PWM_NEUTRAL,  # ch2 pitch     — center (was 0)
        pwm,          # ch3 throttle  — actual throttle value
        PWM_NEUTRAL,  # ch4 yaw       — center (was 0)
        0, 0, 0, 0    # ch5-8 unused
    )

def release_rc_override(master):
    """
    Release ALL RC overrides before switching to GUIDED mode.
    In ArduPilot 4.1+, sending 0 releases the channel.
    This prevents RC override from conflicting with GUIDED mode commands.
    """
    print("[MAV] Releasing RC overrides...")
    master.mav.rc_channels_override_send(
        master.target_system,
        master.target_component,
        0, 0, 0, 0,   # release all channels
        0, 0, 0, 0
    )
    time.sleep(0.5)
    print("[MAV] RC overrides released.")

def get_altitude(master):
    """
    Get altitude from GLOBAL_POSITION_INT with VFR_HUD fallback.
    """
    msg = master.recv_match(
        type='GLOBAL_POSITION_INT',
        blocking=True,
        timeout=1
    )
    if msg:
        alt = msg.relative_alt / 1000.0
        if alt > 0:
            return alt

    msg = master.recv_match(
        type='VFR_HUD',
        blocking=True,
        timeout=1
    )
    if msg:
        return msg.alt

    return 0.0

def get_position(master):
    """
    Get current drone position (latitude, longitude, altitude).
    Returns: (lat, lon, alt) or None if not available.
    """
    msg = master.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=1)
    if msg:
        lat = msg.lat / 1e7
        lon = msg.lon / 1e7
        alt = msg.relative_alt / 1000.0
        return (lat, lon, alt)
    return None

def get_distance_meters(lat1, lon1, lat2, lon2):
    """Calculate distance between two GPS coordinates in meters."""
    R = 6371000
    lat1_r = radians(lat1)
    lat2_r = radians(lat2)
    delta_lat = radians(lat2 - lat1)
    delta_lon = radians(lon2 - lon1)
    a = sin(delta_lat / 2)**2 + cos(lat1_r) * cos(lat2_r) * sin(delta_lon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c

def stop_movement(master):
    """Stop all movement — send zero velocity in GUIDED mode."""
    master.mav.set_position_target_local_ned_send(
        get_time_boot_ms(),
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
        0b0000111111000111,
        0, 0, 0,
        0, 0, 0,
        0, 0, 0,
        0, 0
    )

def print_alt_debug(master):
    """Debug function — checks which altitude messages are available."""
    print("[DEBUG] Checking altitude message sources...")
    for msg_type in ['VFR_HUD', 'GLOBAL_POSITION_INT',
                     'LOCAL_POSITION_NED', 'RAW_IMU']:
        msg = master.recv_match(type=msg_type, blocking=True, timeout=2)
        if msg:
            if msg_type == 'VFR_HUD':
                print(f"[DEBUG] VFR_HUD: alt={msg.alt:.2f}m, throttle={msg.throttle}%")
            elif msg_type == 'GLOBAL_POSITION_INT':
                print(f"[DEBUG] GLOBAL_POSITION_INT: relative_alt={msg.relative_alt/1000.0:.2f}m")
            elif msg_type == 'LOCAL_POSITION_NED':
                print(f"[DEBUG] LOCAL_POSITION_NED: z={msg.z:.2f}m")
            else:
                print(f"[DEBUG] {msg_type}: received")
        else:
            print(f"[DEBUG] {msg_type} — not available")

def takeoff_60_percent(master, target_alt):
    """
    Controlled takeoff with proportional throttle management.

    Phase 1 — Slow ramp:    1100 → 1450 PWM (motors spin up gently)
    Phase 2 — Proportional climb: Throttle reduces automatically as the
                            drone approaches target altitude, preventing
                            overshoot and sudden speed spikes.
    Phase 3 — Altitude hold: Fine P-loop holds 1m ±0.05m using small
                            PWM corrections around PWM_HOVER.

    Proportional controller formula:
        error      = target_alt - current_alt
        p_gain     = 120  (PWM units per metre of error)
        throttle   = PWM_HOVER + clamp(p_gain * error, -150, +150)

    At 1.0m below target → 1500 + 120 = 1620 PWM  (strong climb, capped)
    At 0.5m below target → 1500 +  60 = 1560 PWM  (gentle climb)
    At 0.0m error        → 1500 +   0 = 1500 PWM  (perfect hover)
    At 0.1m above target → 1500 -  12 = 1488 PWM  (slight descent)
    """
    print(f"\n[TAKEOFF] Proportional throttle control")
    print(f"[TAKEOFF] Target altitude: {target_alt}m")

    # ── Tuning knobs ──────────────────────────────────
    P_GAIN            = 120   # PWM per metre of altitude error
    MAX_DELTA         = 150   # Maximum ±PWM correction from hover
    PWM_SLOW_RAMP_TOP = 1450  # End of initial ramp (~45%)
    HOLD_BAND         = 0.05  # ±metres — band that counts as "stable"
    HOLD_CYCLES       = 30    # 3 s at stable altitude before Phase 3

    # ── Phase 1: Gentle ramp 1100 → 1450 ─────────────
    print("[TAKEOFF] Phase 1 — Slow motor ramp (1100 → 1450 PWM)...")
    for pwm in range(PWM_ARM, PWM_SLOW_RAMP_TOP + 1, 10):
        set_throttle(master, pwm)
        pct = ((pwm - 1000) / 1000) * 100
        print(f"[TAKEOFF]   Ramp: {pwm} PWM ({pct:.0f}%)", end='\r')
        time.sleep(0.10)   # 100 ms per step → ~3.5 s total ramp
    print(f"\n[TAKEOFF] Ramp complete — starting proportional climb.")

    # ── Phase 2: Proportional climb ───────────────────
    print("[TAKEOFF] Phase 2 — Proportional climb (throttle auto-reduces near target)...")
    start_time   = time.time()
    timeout      = start_time + 35   # 35 s max climb window
    stable_count = 0

    while time.time() < timeout:
        alt = get_altitude(master)

        # Positive error = below target → increase throttle
        # Negative error = above target → decrease throttle
        error      = target_alt - alt
        correction = max(-MAX_DELTA, min(MAX_DELTA, int(P_GAIN * error)))
        pwm        = PWM_HOVER + correction
        pwm        = max(PWM_ARM, min(PWM_TAKEOFF, pwm))  # hard safety limits

        set_throttle(master, pwm)

        pct = ((pwm - 1000) / 1000) * 100
        print(f"[TAKEOFF]   Alt: {alt:.2f}m / {target_alt}m  "
              f"err: {error:+.2f}m  PWM: {pwm} ({pct:.0f}%)   ", end='\r')

        # Warn if still on the ground after 6 s
        if alt < 0.05 and (time.time() - start_time) > 6:
            print(f"\n[TAKEOFF] WARNING: Still at ground level after 6 s.")
            print("[TAKEOFF] Check: ESC calibration? Props fitted? Battery voltage?")

        # Count consecutive cycles inside the stable band
        if abs(error) <= HOLD_BAND:
            stable_count += 1
            if stable_count >= HOLD_CYCLES:
                print(f"\n[TAKEOFF] Stable at {alt:.2f}m for "
                      f"{HOLD_CYCLES * 0.1:.1f}s — entering hold phase.")
                break
        else:
            stable_count = 0  # reset counter if altitude drifts out of band

        time.sleep(0.1)   # 10 Hz control loop

    else:
        alt = get_altitude(master)
        print(f"\n[TAKEOFF] Timeout — current altitude: {alt:.2f}m")
        if alt < target_alt * 0.5:
            print("[TAKEOFF] Possible causes:")
            print("          1. Battery not connected to ESC")
            print("          2. ESCs not calibrated for this PWM range")
            print("          3. Props not generating enough thrust")

    # ── Phase 3: Active fine altitude hold ────────────
    print(f"[TAKEOFF] Phase 3 — Fine altitude hold at {target_alt}m...")
    hold_start    = time.time()
    hold_duration = 3.0   # hold for 3 s before returning to caller

    while time.time() - hold_start < hold_duration:
        alt   = get_altitude(master)
        error = target_alt - alt

        # Tighter gain and narrower clamp for fine corrections only
        correction = max(-80, min(80, int(80 * error)))
        pwm        = PWM_HOVER + correction
        pwm        = max(1420, min(1580, pwm))  # never stray far from hover

        set_throttle(master, pwm)

        remaining = hold_duration - (time.time() - hold_start)
        print(f"[TAKEOFF]   Hold: {alt:.2f}m  err: {error:+.2f}m  "
              f"PWM: {pwm}  ({remaining:.1f}s left)   ", end='\r')
        time.sleep(0.1)

    # Settle on a clean hover value before returning
    set_throttle(master, PWM_HOVER)
    alt = get_altitude(master)
    print(f"\n[TAKEOFF] Hovering at {alt:.2f}m (PWM {PWM_HOVER} = 50%)")

def land_drone(master):
    """Land the drone safely."""
    print("\n[MAV] Landing...")
    # Gradual descent via throttle before switching to LAND mode
    current_pwm = PWM_HOVER
    for pwm in range(current_pwm, PWM_LAND - 1, -10):
        set_throttle(master, pwm)
        time.sleep(0.05)
    set_mode(master, "LAND")
    print("[MAV] Landing sequence initiated")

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

        if is_disease and not disease_detected and not is_spraying:
            print(f"\n[AI]  {ts}  *** {label} ({conf*100:.1f}%) *** DISEASE DETECTED!")
            detected_label   = label
            detected_conf    = conf
            disease_detected = True
        elif not is_disease:
            if not is_spraying:
                print(f"[AI]  {ts}  {label} ({conf*100:.1f}%) - No disease", end='\r')

        if log_writer:
            log_writer.writerow([ts, label, f"{conf:.4f}",
                                  "DISEASE" if is_disease else "OK"])
        time.sleep(0.05)

# ═══════════════════════════════════════════════════════
#  SPRAY FUNCTION
# ═══════════════════════════════════════════════════════

def spray_at_location(master):
    """Handle spraying sequence at current location (hover in place)."""
    global disease_detected, is_spraying

    is_spraying = True

    print(f"\n[SPRAY] Stopping at current location for {SPRAY_DURATION} seconds...")
    stop_movement(master)
    time.sleep(1)

    print(f"[SPRAY] Activating pump for {SPRAY_DURATION} seconds...")
    pump_on()

    spray_start = time.time()
    while time.time() - spray_start < SPRAY_DURATION:
        stop_movement(master)
        time.sleep(0.1)
        remaining = SPRAY_DURATION - (time.time() - spray_start)
        print(f"[SPRAY] Spraying... {remaining:.1f}s remaining", end='\r')

    print(f"\n[SPRAY] Spraying complete!")
    pump_off()

    disease_detected = False
    is_spraying = False
    print("[SPRAY] Spray sequence finished.")

# ═══════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════

def main():
    global disease_detected, stop_flag, is_spraying, mission_complete

    print()
    print("=" * 55)
    print("   Paddy Disease Detection Drone Mission")
    print("   Takeoff Speed: 60% throttle (PWM 1600)")
    print(f"   Mission: Fly forward {FORWARD_DISTANCE}m")
    print("   Spray on detection (5 seconds at location)")
    print("   Then land safely")
    print("   Relay Type: Active LOW (LOW=ON, HIGH=OFF)")
    print("=" * 55)
    print()
    print("   KEY FIX: RC override ch1/2/4 = 1500 (neutral)")
    print("   instead of 0 (release to nonexistent TX)")
    print()

    setup_gpio()
    master = connect_pixhawk()

    # FIX: Request telemetry streams so altitude data arrives
    request_telemetry(master)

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
        # STEP 4: RELEASE RC OVERRIDES + SWITCH TO GUIDED
        # ─────────────────────────────────────────────
        print("\n[STEP 4] Switching to GUIDED for autonomous flight...")

        # FIX: Release RC overrides BEFORE switching to GUIDED.
        # If RC overrides are still active, they conflict with
        # GUIDED mode's internal throttle/position control.
        release_rc_override(master)

        if not set_mode(master, "GUIDED"):
            print("[MAV] WARNING: GUIDED mode not confirmed")
            print("[MAV] GUIDED requires GPS lock — is GPS connected?")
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
        # STEP 6: MOVE FORWARD AND SEARCH
        # ─────────────────────────────────────────────
        print(f"\n[STEP 6] Moving forward {FORWARD_DISTANCE}m while searching...")

        # Get starting position for distance tracking
        start_pos = None
        for _ in range(10):
            start_pos = get_position(master)
            if start_pos is not None:
                break
            print("[MISSION] Waiting for GPS fix...")
            time.sleep(1)

        if start_pos is None:
            print("[MISSION] No GPS fix — cannot track distance")
            print("[MISSION] Will fly forward for estimated time instead")
            start_lat, start_lon, start_alt = 0, 0, 0
        else:
            start_lat, start_lon, start_alt = start_pos
            print(f"[MISSION] Start position: ({start_lat:.6f}, {start_lon:.6f})")

        # Monitor position and disease detection
        start_time = time.time()
        timeout = start_time + (FORWARD_DISTANCE / FORWARD_SPEED) + 15

        while time.time() < timeout and not mission_complete:
            # Check if disease detected
            if disease_detected and not is_spraying:
                print(f"\n[MISSION] DISEASE DETECTED: {detected_label} "
                      f"({detected_conf*100:.1f}%)")
                print(f"[MISSION] Stopping drone at current location...")

                stop_movement(master)
                spray_at_location(master)

                print("\n[MISSION] Spraying complete. Landing drone...")
                mission_complete = True
                break

            # FIX: Send velocity command continuously at ~10 Hz
            # instead of a single position target command
            master.mav.set_position_target_local_ned_send(
                get_time_boot_ms(),
                master.target_system,
                master.target_component,
                mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
                0b0000111111000111,
                0, 0, 0,
                FORWARD_SPEED, 0, 0,
                0, 0, 0,
                0, 0
            )

            # Monitor distance traveled (every ~0.5s)
            if start_pos is not None and int((time.time() - start_time) * 10) % 5 == 0:
                current_pos = get_position(master)
                if current_pos:
                    current_lat, current_lon, current_alt = current_pos
                    traveled = get_distance_meters(
                        start_lat, start_lon, current_lat, current_lon
                    )
                    remaining = FORWARD_DISTANCE - traveled

                    print(f"[MISSION] Progress: {traveled:.2f}m / "
                          f"{FORWARD_DISTANCE:.2f}m "
                          f"(remaining: {remaining:.2f}m)", end='\r')

                    if traveled >= FORWARD_DISTANCE * 0.95:
                        print(f"\n[MISSION] Reached destination at {traveled:.2f}m")
                        mission_complete = True
                        break

            time.sleep(0.1)   # 10 Hz send rate

        # Stop movement when mission is complete
        stop_movement(master)

        if not mission_complete:
            print(f"\n[MISSION] Timeout or reached {FORWARD_DISTANCE}m — "
                  f"no disease detected")
        else:
            print(f"\n[MISSION] Mission complete — preparing to land")

    except KeyboardInterrupt:
        print("\n[ABORT] Landing safely!")

    finally:
        stop_flag = True

        if is_spraying:
            pump_off()

        time.sleep(1)

        # Release any lingering RC overrides
        release_rc_override(master)

        land_drone(master)

        print("[MISSION] Waiting for landing...")
        time.sleep(8)

        disarm_drone(master)

        release_camera(cam, cam_type)
        cleanup_gpio()
        log_file.close()

        print(f"[LOG] Saved to {fname}")
        print("[DONE] Mission complete.")

if __name__ == "__main__":
    main()
