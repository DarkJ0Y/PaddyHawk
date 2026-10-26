from dronekit import connect, VehicleMode
from pymavlink import mavutil
import time

# ─── Connect ────────────────────────────────────────────
vehicle = connect('/dev/ttyS0', baud=57600, wait_ready=True)
print(f"Connected | Mode: {vehicle.mode.name} | Battery: {vehicle.battery}")

# ─── Motor Test Function ─────────────────────────────────
def test_motor(vehicle, motor_num, throttle_pct, duration):
    """
    motor_num    : 1=Front Right, 2=Back Left, 3=Front Left, 4=Back Right, 0=All
    throttle_pct : 0–100 (use 5–20 for safe bench testing)
    duration     : seconds to run
    """
    print(f"  Motor {motor_num} → {throttle_pct}% for {duration}s")
    msg = vehicle.message_factory.command_long_encode(
        0, 0,
        mavutil.mavlink.MAV_CMD_DO_MOTOR_TEST,
        0,
        motor_num,       # Motor number
        0,               # Type: 0 = percent
        throttle_pct,    # Throttle %
        duration,        # Duration seconds
        0, 0, 0
    )
    vehicle.send_mavlink(msg)
    time.sleep(duration + 0.5)

# ─── Setup ───────────────────────────────────────────────
vehicle.parameters['ARMING_CHECK'] = 0
time.sleep(0.5)
vehicle.mode = VehicleMode("STABILIZE")
time.sleep(1)
vehicle.armed = True
time.sleep(2)

if not vehicle.armed:
    print("Failed to arm! Check connections.")
    vehicle.close()
    exit()

print("Armed successfully!")

# ─── Set Your Motor Speeds Here ──────────────────────────
M1 = 10   # Front Right (CW)  — change this value
M2 = 10   # Back Left   (CW)  — change this value
M3 = 10   # Front Left  (CCW) — change this value
M4 = 10   # Back Right  (CCW) — change this value
DURATION = 3  # seconds each motor runs

# ─── Run Motors ──────────────────────────────────────────
print("\n--- Testing motors individually ---")
test_motor(vehicle, 1, M1, DURATION)
test_motor(vehicle, 2, M2, DURATION)
test_motor(vehicle, 3, M3, DURATION)
test_motor(vehicle, 4, M4, DURATION)

print("\n--- Running all motors together ---")
test_motor(vehicle, 0, 10, DURATION)

# ─── Disarm & Close ──────────────────────────────────────
vehicle.armed = False
vehicle.close()
print("Done. Disarmed.")