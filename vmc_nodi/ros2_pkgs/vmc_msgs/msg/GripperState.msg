# [NEW 24/11/2026] State of the hand (/gripper/state, card 20). The ONLY interpretation of the Robotiq registers,
# computed in the gripper driver; pwhere reads state, the vmc reads width (and width_cmd).
uint8 MOVING=0                # fingers moving, or status not valid yet for the last command: no new information
uint8 OPEN=1                  # opening command, fingers arrived (|width - width_cmd| <= open_tol) or gOBJ 1/3
uint8 HOLDING=2               # closing command, gOBJ 2 and object_width_min < width < object_width_max
uint8 CLOSED_EMPTY=3          # closing command finished without holding the object
uint8 FAULT=255               # watchdog, gFLT != 0

std_msgs/Header header        # stamp = time of the Modbus read
uint8 state                   # one of the constants above
float32 width                 # measured opening [m]
float32 width_cmd             # last command APPLIED by the gripper (rPR echo) [m]; close = ~0
uint8 current                 # gCU (raw)
