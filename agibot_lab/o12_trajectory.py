"""CSV interchange and official right-hand O12 joint order.

The simulator exports active joint angles. The ROS 2 player validates this
same order and the SDK angular/velocity limits before sending any command.
"""

import csv
import math


# SDK API_CPP_O12.md, "Joint Angle I/O Order (Right Hand)".
# Each row is (joint name, lower/upper limit in degrees, velocity limit in rad/s).
JOINT_SPECS = (
    ("thumb_roll", 0.0, 54.0, 2.38),
    ("thumb_abad", -79.5, 0.0, 2.33),
    ("thumb_mcp", -47.4, 0.0, 1.35),
    ("thumb_pip", -74.0, 0.0, 1.87),
    ("index_abad", -15.0, 15.0, 2.16),
    ("index_mcp", 0.0, 77.5, 2.22),
    ("index_pip", 0.0, 87.7, 2.49),
    ("middle_abad", -15.0, 15.0, 2.16),
    ("middle_mcp", 0.0, 77.8, 2.22),
    ("middle_pip", 0.0, 104.0, 2.16),
    ("ring_mcp", 0.0, 88.0, 2.54),
    ("pinky_mcp", 0.0, 88.0, 2.54),
)
MOTOR_NAMES = tuple(f"R_{name}_actuator" for name, *_ in JOINT_SPECS)
JOINT_NAMES = tuple(f"R_{name}_joint" for name, *_ in JOINT_SPECS)
ANGLE_LIMITS = tuple((math.radians(lo), math.radians(hi)) for _, lo, hi, _ in JOINT_SPECS)
VELOCITY_LIMITS = tuple(velocity for _, _, _, velocity in JOINT_SPECS)
CSV_HEADER = ("time_s", *JOINT_NAMES)


def write_trajectory(path, samples):
    """Write joint angles in radians and return the largest limit correction."""
    # MuJoCo's soft limits can permit small overshoots. Keep the exported
    # references inside the hardware ranges and report the largest correction.
    rows = []
    max_correction = 0.0
    for time_s, positions in samples:
        bounded = tuple(max(lo, min(hi, q)) for q, (lo, hi) in zip(positions, ANGLE_LIMITS))
        max_correction = max(max_correction, *(abs(a - b) for a, b in zip(positions, bounded)))
        rows.append((time_s, *bounded))
    if len(rows) < 2:
        raise ValueError("A trajectory needs at least two samples. Increase the simulation duration.")
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)
    return max_correction


def read_trajectory(path, speed):
    """Validate the format, joint ranges and velocity at the requested playback speed."""
    samples = []
    with path.open(newline="", encoding="utf-8") as file:
        rows = csv.reader(file)
        if tuple(next(rows, ())) != CSV_HEADER:
            raise ValueError("Expected time_s and the 12 right-hand joints in SDK order.")
        for line, row in enumerate(rows, start=2):
            if len(row) != len(CSV_HEADER):
                raise ValueError(f"Line {line}: expected a timestamp and 12 angles.")
            values = tuple(map(float, row))
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Line {line}: timestamp and angles must be finite.")
            time_s, *positions = values
            for name, angle, (lo, hi) in zip(JOINT_NAMES, positions, ANGLE_LIMITS):
                if not lo <= angle <= hi:
                    raise ValueError(f"Line {line}: {name} is outside its SDK angle range.")
            if not samples:
                if time_s != 0.0:
                    raise ValueError("The trajectory must start at time 0.")
            else:
                previous_time, previous = samples[-1]
                interval = time_s - previous_time
                if interval <= 0:
                    raise ValueError(f"Line {line}: timestamps must increase.")
                for name, angle, last, limit in zip(JOINT_NAMES, positions, previous, VELOCITY_LIMITS):
                    if speed * abs(angle - last) / interval > limit:
                        raise ValueError(f"Line {line}: {name} exceeds its SDK velocity limit. Reduce --speed.")
            samples.append((time_s, positions))
    if len(samples) < 2:
        raise ValueError("The trajectory needs at least two samples.")
    return samples
