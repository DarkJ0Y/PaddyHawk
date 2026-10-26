from pymavlink import mavutil
import time
import threading

# ─── Connect ────────────────────────────────────────────
master = mavutil.mavlink_connection('/dev/ttyS0', baud=57600)
master.wait_heartbeat()
print("Connected to Pixhawk!")

# ─── Helper: Set Flight Mode ─────────────────────────────
def set_mode(mode_name):
    mode_id = master.mode_mapping()[mode_name]
    master.mav.set_mode_send(
        master.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id
    )
    print(f"Mode set to: {mode_name}")

# ─── Helper: Arm/Disarm ──────────────────────────────────
def arm(state=True):
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0,
        1 if state else 0,
        0, 0, 0, 0, 0, 0
    )
    time.sleep(2)
    print("Armed!" if state else "Disarmed!")

# ─── Helper: Run Motor ───────────────────────────────────
def run_motor(motor_num, throttle_pct, duration):
    """
    motor_num    : 1-4 or 0 for all
    throttle_pct : 0-100
    duration     : seconds
    """
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_DO_MOTOR_TEST,
        0,
        motor_num,
        0,               # type: percent
        throttle_pct,
        duration,
        0, 0, 0
    )
    time.sleep(duration + 0.3)

# ─── Get Current Flight Mode ─────────────────────────────
def get_current_mode():
    msg = master.recv_match(type='HEARTBEAT', blocking=True, timeout=2)
    if msg:
        mode = mavutil.mode_string_v10(msg)
        return mode
    return None

# ─── Monitor RC Switch in Background ────────────────────
rc_override_active = False

def monitor_rc():
    global rc_override_active
    while True:
        msg = master.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if msg:
            mode = mavutil.mode_string_v10(msg)
            if mode == "GUIDED":
                if rc_override_active:
                    print("\n[SWITCH] Python control ACTIVE")
                rc_override_active = False
            else:
                if not rc_override_active:
                    print(f"\n[SWITCH] FlySky control ACTIVE (mode: {mode})")
                rc_override_active = True
        time.sleep(0.5)

# Start RC monitor in background thread
rc_thread = threading.Thread(target=monitor_rc, daemon=True)
rc_thread.start()

# ─── Python Motor Control Function ───────────────────────
def python_control():
    """Only runs motors if in GUIDED mode (Python in control)"""
    global rc_override_active

    if rc_override_active:
        print("FlySky is in control — skipping Python command")
        return

    print("Python running motor sequence...")

    # ── Change these speed values ──
    M1, M2, M3, M4 = 10, 10, 10, 10  # throttle %
    DURATION = 3                       # seconds

    for motor, speed in [(1, M1), (2, M2), (3, M3), (4, M4)]:
        if rc_override_active:
            print("FlySky took over — stopping Python sequence")
            return
        print(f"  Motor {motor} at {speed}%")
        run_motor(motor, speed, DURATION)

    print("Python sequence complete.")

# ─── Main ────────────────────────────────────────────────
arm(True)
set_mode("GUIDED")
time.sleep(1)

print("\nReady. Flip FlySky switch to take manual control anytime.\n")

try:
    while True:
        mode = get_current_mode()
        if mode == "GUIDED":
            python_control()
            time.sleep(2)       # Wait before next Python command cycle
        else:
            print(f"Waiting... FlySky active ({mode})")
            time.sleep(1)

except KeyboardInterrupt:
    print("\nStopping...")
    arm(False)
    print("Disarmed. Done.")