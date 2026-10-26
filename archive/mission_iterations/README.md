# Mission Script Iterations

These are the earlier versions of the flight mission, kept to show how the system evolved through testing.
The current version is [`src/mission/paddy_mission.py`](../../src/mission/paddy_mission.py) (v10).

| Version | File | What changed |
| :-: | --- | --- |
| v01 | `v01_paddy_drone_mission.py` | First full mission: arm → takeoff to 5 m → fly forward searching → hover and spray via GPIO relay → Ctrl+C to land |
| v02 | `v02_paddy_detect2.py` | Camera detection runs in parallel with forward movement |
| v03 | `v03_paddy_detect3.py` | Disable RC failsafe and `ARMING_CHECK` over MAVLink; altitude from `GLOBAL_POSITION_INT`; 60 % throttle takeoff |
| v04 | `v04_paddy_detect4.py` | Drone hovers in place during the 5 s spray, then resumes forward movement |
| v05 | `v05_paddy_detect5.py` | Support for active-LOW relay (LOW = ON, HIGH = OFF) |
| v06 | `v06_paddy_detect6.py` | Experiment: GUIDED mode with a proper takeoff command instead of throttle override |
| v07 | `v07_paddy_detect7.py` | Fixed 3 m forward leg, then stop and land |
| v08 | `v08_paddy_detect8.py` | 80 % throttle takeoff (1800 PWM), tuned for 20 A ESC and 4200 mAh battery |
| v09 | `v09_paddy_detect9.py` | RC override roll/pitch/yaw sent as 1500 (neutral) instead of 0; overrides released before GUIDED; telemetry stream requests; `COMMAND_ACK` check on arm; correct `time_boot_ms` |
| v10 | [`paddy_mission.py`](../../src/mission/paddy_mission.py) | 3-phase proportional takeoff (ramp → P-climb → fine hold) at 1 m |
