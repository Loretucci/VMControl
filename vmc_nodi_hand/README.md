# mujoco-vmc

Standalone, real-time **Virtual Model Control (VMC)** library for the MuJoCo physics engine in Python.

Provides intuitive virtual force abstractions (saturating springs, dampers, virtual sliders, and dynamic virtual mechanisms) to synthesize Cartesian and joint torques directly on robot models without requiring inverse dynamics or inverse kinematics solvers.

---

## Table of Contents
- [Package Architecture](#package-architecture)
- [Installation from Scratch](#installation-from-scratch)
- [Core Concepts & Main Functions](#core-concepts--main-functions)
  - [1. Virtual Mechanism & Components](#1-virtual-mechanism--components)
  - [2. Robot State Synchronization](#2-robot-state-synchronization)
  - [3. ROS 2 Bridge & Telemetry](#3-ros-2-bridge--telemetry)
  - [4. Environment & Model Loader](#4-environment--model-loader)
- [Tutorial: Dynamic Waypoints & Virtual Slider](#tutorial-dynamic-waypoints--virtual-slider)
  - [Overview](#overview)
  - [Running the Waypoint Follower](#running-the-waypoint-follower)
  - [Dynamically Updating Path Endpoints via ROS 2](#dynamically-updating-path-endpoints-via-ros-2)
  - [Interactive Viewer Dragging](#interactive-viewer-dragging)
- [Tutorial: Virtual Prismatic Constraints & Guides](#tutorial-virtual-prismatic-constraints--guides)
  - [1. 1D Prismatic Constraint (X-Axis)](#1-1d-prismatic-constraint-x-axis)
  - [2. 2D Planar Prismatic Constraint (XY-Plane)](#2-2d-planar-prismatic-constraint-xy-plane)
  - [3. End-Effector Rigid Link Prismatic Constraint (Local +Z Axis)](#3-end-effector-rigid-link-prismatic-constraint-local-z-axis)
  - [Controlling Prismatic Joint Positions via ROS 2](#controlling-prismatic-joint-positions-via-ros-2)
- [Running Tests](#running-tests)

---

## Package Architecture

The package is organized into three clean layers:

```
mujoco-vmc/
├── mujoco_vmc/
│   ├── components/       # Physical force elements
│   │   ├── base.py       # VMCComponent base class
│   │   ├── storage.py    # LinearSpring, TanhSpring (saturating)
│   │   └── damping.py    # LinearDamper, TanhDamper
│   ├── core/             # Core VMC math & mechanisms
│   │   ├── mechanisms.py # VirtualMechanism, VirtualConnection
│   │   ├── state.py      # ObjectState, MuJoCoBody, MuJoCoSite, MuJoCoMocap, StaticObject
│   │   └── frames.py     # FrameReference (WORLD vs SOURCE) & transformations
│   ├── utils/            # High-level robotics utilities & ROS 2 bridges
│   │   ├── slider.py     # VirtualSlider with path projection & ONCE mode
│   │   ├── sync.py       # RobotStateSynchronizer (selective joint state injection)
│   │   ├── ros.py        # RobotROSBridge, State/Torque/Waypoint/JointCmd Publishers & Subscribers
│   │   └── env.py        # load_env (resolves Menagerie & packaged custom envs)
│   └── custom_envs/      # Pre-packaged XML environments
│       ├── scene_waypoints.xml
│       ├── scene_robot_and_masses.xml
│       └── scene_mocap.xml
├── custom_envs/          # Root repository environment definitions
├── examples/             # Executable reference scripts
│   ├── fr3_example.py
│   ├── fr3_slider_waypoints.py
│   ├── fr3_ros_state_sync.py
│   ├── fr3_prismatic_1d_x.py      # 1D X-axis prismatic constraint
│   ├── fr3_prismatic_2d_xy.py     # 2D XY-plane planar constraint
│   └── fr3_prismatic_link_z.py    # Local +Z rigid link dual-spring constraint
├── scripts/              # Helper setup utilities
│   └── setup_menagerie.sh
└── tests/                # Automated pytest suite
```

All public classes are re-exported at the top level: `from mujoco_vmc import ...`

---

## Installation from Scratch

### 1. Prerequisites
- Linux / macOS (Python 3.10+)
- MuJoCo 3.0+
- Optional: ROS 2 (e.g. Humble, Iron, or Rolling)

### 2. Clone the Repository
```bash
git clone https://github.com/<username>/mujoco-vmc.git
cd mujoco-vmc
```

### 3. Setup Virtual Environment
```bash
python3 -m venv --system-site-packages venv
source venv/bin/activate
```

> [!TIP]
> The `--system-site-packages` flag enables your virtual environment to see system ROS 2 packages (`rclpy`, `sensor_msgs`, `std_msgs`) if installed at `/opt/ros/...`.

### 4. Install `mujoco-vmc` in Editable Mode
```bash
pip install -e ".[dev,docs]"
```

### 5. Setup Robot Models (MuJoCo Menagerie)
The package uses robot models from Google DeepMind's [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Run the automated setup script to clone Menagerie and link the custom environments:
```bash
./scripts/setup_menagerie.sh
```

---

## Core Concepts & Main Functions

### 1. Force Network & Virtual Components

Define force-producing elements between physical bodies or points in space:

```python
import mujoco
from mujoco_vmc import (
    LinearDamper,
    MuJoCoBody,
    ObjectState,
    StaticObject,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
)

model = mujoco.MjModel.from_xml_path("path/to/scene.xml")
data = mujoco.MjData(model)

# 1. Wrap MuJoCo body and target
robot_ee = MuJoCoBody(body_id=model.body("fr3_hand").id, name="robot_ee")
target = StaticObject(ObjectState([0.5, 0.0, 0.4]), name="target")

# 2. Define virtual compliant connection (saturating spring + damper)
connection = VirtualConnection(
    source=robot_ee,
    target=target,
    components=[
        TanhSpring(stiffness=650.0, max_force=75.0), # Saturates safely at 75 N
        LinearDamper(damping=40.0),                  # Damps oscillation
    ],
    name="ee_to_target",
)
mechanism = VirtualMechanism([connection])

# 3. Inside the simulation loop:
data.qfrc_applied[:] = 0.0
mechanism.apply(model, data)          # Computes Cartesian force & applies via J^T
data.qfrc_applied[:] += data.qfrc_bias  # Add gravity / Coriolis compensation
mujoco.mj_step(model, data)
```

### 2. Robot State Synchronization

When integrating with real hardware, you often want to reset the robot's joint state while leaving surrounding simulated objects (masses, pendulums, obstacles) continuing their physics without interruption:

```python
from mujoco_vmc import RobotStateSynchronizer

sync = RobotStateSynchronizer(model)  # Auto-discovers robot joints

# Injects new robot joint positions and velocities without touching other bodies
sync.set_state(data, qpos=incoming_qpos, qvel=incoming_qvel, forward=True)
```

### 3. ROS 2 Bridge & Telemetry

`mujoco_vmc` provides unified, non-blocking background ROS 2 communications:

```python
from mujoco_vmc import RobotROSBridge, RobotStateSynchronizer

sync = RobotStateSynchronizer(model)
bridge = RobotROSBridge(
    synchronizer=sync,
    sub_topic="/robot/joint_states",              # Receive real robot joint state
    pub_state_topic="/mujoco/robot/joint_states", # Publish MuJoCo state (JointState @ 50 Hz)
    pub_torque_topic="/mujoco/robot/torques",     # Publish computed joint torques
    waypoint_topic="/vmc/waypoints",              # Receive 3D waypoints
    pub_rate_hz=50.0,
)
bridge.start()

# Inside simulation loop:
bridge.apply_incoming_state(data)  # Selectively updates robot if new ROS state arrived
bridge.publish(data)               # Buffers state & torques for outgoing ROS topics
```

### 4. Environment & Model Loader

Loads packaged custom environments and resolves Menagerie assets automatically:

```python
from mujoco_vmc import load_env

model = load_env("scene_waypoints.xml")        # Waypoints scene
model = load_env("scene_robot_and_masses.xml") # Dynamic masses scene
model = load_env("scene_mocap.xml")            # Interactive mocap scene
```

---

## Tutorial: Dynamic Waypoints & Virtual Slider

### Overview
The `examples/fr3_slider_waypoints.py` script demonstrates **Virtual Slider** tracking:
- A virtual carriage (gold marker) glides along straight line segments connecting 3D spheres.
- The robot end-effector is coupled to the slider using a `TanhSpring` and `LinearDamper`.
- **Non-looping by default (`--order once`)**: The slider begins at the first sphere, traverses each segment, and halts at the final sphere.
- **Dynamic ROS 2 Updates**: When new endpoints are received from ROS, the slider **projects onto the closest point on the new path** and smoothly continues forward without force spikes or position jumps.
- **Robot State Publishing**: By default, publishes current robot state to `/mujoco/robot/joint_states`.

### Running the Waypoint Follower
Launch the interactive simulation:

```bash
python examples/fr3_slider_waypoints.py
```

Optional CLI flags:
- `--order {once,loop,ping_pong}`: Progression mode (default: `once`).
- `--speed <m/s>`: Linear speed of the slider (default: `0.12`).
- `--state-pub-topic <topic>`: Topic to publish robot joint states (default: `/mujoco/robot/joint_states`).
- `--waypoint-topic <topic>`: Topic to receive waypoint updates (default: `/vmc/waypoints`).
- `--perturb`: Adds smooth periodic oscillation to demonstrate dynamic path deformation.

### Dynamically Updating Path Endpoints via ROS 2
In another terminal (with your ROS 2 environment sourced):

#### 1. Update Start and Goal Endpoints (6 floats)
Provide 6 floats `[start_x, start_y, start_z, goal_x, goal_y, goal_z]`:
```bash
ros2 topic pub --once /vmc/waypoints std_msgs/msg/Float64MultiArray \
  "{data: [0.40, -0.30, 0.35,  0.50, 0.25, 0.45]}"
```
*Effect:*
- The first sphere moves to `[0.40, -0.30, 0.35]`.
- The final sphere moves to `[0.50, 0.25, 0.45]`.
- The slider snaps to the **closest point on the newly formed path** and continues motion towards the goal.

#### 2. Update Full Waypoint Path (3N floats)
Pass 4 waypoints (12 floats):
```bash
ros2 topic pub --once /vmc/waypoints std_msgs/msg/Float64MultiArray \
  "{data: [0.45, -0.20, 0.40,  0.55, 0.00, 0.48,  0.45, 0.20, 0.38,  0.35, 0.00, 0.30]}"
```

#### 3. Update an Individual Waypoint by Index (4 floats)
Pass `[index, x, y, z]` to update waypoint 2:
```bash
ros2 topic pub --once /vmc/waypoints std_msgs/msg/Float64MultiArray \
  "{data: [2, 0.50, 0.15, 0.42]}"
```

### Interactive Viewer Dragging
In the MuJoCo viewer:
- **Right-click and drag** any waypoint sphere to reposition it in 3D space.
- The virtual line segments and slider dynamically adjust to your mouse movements in real time!

---

## Tutorial: Virtual Prismatic Constraints & Guides

Three dedicated examples showcase how to dynamically synthesize virtual prismatic kinematics using MuJoCo's programmatic model builder (`mujoco.MjSpec`) and Virtual Model Control.

In all three examples:
- The script **waits until real robot joint telemetry is received** from ROS 2 (`/robot/joint_states` or `--mock-stream`) before constructing the constraints.
- MuJoCo evaluates forward kinematics at the incoming robot state to extract the initial end-effector position $p_0 = [x_0, y_0, z_0]$ (and orientation $R_0$).
- The virtual prismatic slider or link is instantiated exactly at $p_0$.
- The robot is coupled to the virtual slider using saturating springs (`TanhSpring`) and dampers (`LinearDamper`).
- The slider's position along its unconstrained axis/plane can be updated in real-time via ROS 2 (`/vmc/joint_cmd`).

### 1. 1D Prismatic Constraint (X-Axis)
The robot end-effector is constrained to move **strictly along the world X-axis**:
- **Script**: `examples/fr3_prismatic_1d_x.py`
- **Mechanics**: A virtual slider body is spawned at $p_0$ with a single prismatic slide joint along `[1, 0, 0]`. Y and Z motions are rigidly constrained by the joint kinematics.
- **Run Standalone**:
  ```bash
  python examples/fr3_prismatic_1d_x.py --mock-stream
  ```
- **Run with Live Robot Telemetry**:
  ```bash
  python examples/fr3_prismatic_1d_x.py
  ```

### 2. 2D Planar Prismatic Constraint (XY-Plane)
The robot end-effector is constrained to move **strictly within the horizontal XY plane**:
- **Script**: `examples/fr3_prismatic_2d_xy.py`
- **Mechanics**: A virtual planar carriage is spawned at $p_0$ with two orthogonal prismatic joints along `[1, 0, 0]` and `[0, 1, 0]`. Vertical motion along Z is rigidly locked at $z = z_0$.
- **Run Standalone**:
  ```bash
  python examples/fr3_prismatic_2d_xy.py --mock-stream
  ```
- **Run with Live Robot Telemetry**:
  ```bash
  python examples/fr3_prismatic_2d_xy.py
  ```

### 3. End-Effector Rigid Link Prismatic Constraint (Local +Z Axis)
The robot end-effector is constrained to translate **strictly along its own local $+z$ axis**:
- **Script**: `examples/fr3_prismatic_link_z.py`
- **Mechanics**:
  1. A rigid link of length $L$ (default $0.20\,\text{m}$) is extended directly out of the robot end-effector (`fr3_link7`) along its local $+z$ axis ($u_z = R_0 \hat{z}$), defining Base and Tip sites.
  2. A virtual rigid link of length $L$ is created on a prismatic slide joint aligned with $u_z$, defining virtual Base and Tip sites.
  3. **Dual-Spring Coupling**: Base-to-Base and Tip-to-Tip are coupled with independent spring-dampers. Pure translation along $u_z$ allows both springs to move in unison. Any lateral or rotational deviation causes differential extension, exerting strong restoring forces and torques.
- **Run Standalone**:
  ```bash
  python examples/fr3_prismatic_link_z.py --mock-stream
  ```
- **Run with Live Robot Telemetry**:
  ```bash
  python examples/fr3_prismatic_link_z.py
  ```

### Controlling Prismatic Joint Positions via ROS 2
In another terminal, publish displacement commands to `/vmc/joint_cmd`:

- **For 1D X-Axis Slider** (1 float: $q_x$ displacement in meters):
  ```bash
  ros2 topic pub --once /vmc/joint_cmd std_msgs/msg/Float64MultiArray "{data: [0.15]}"
  ```
- **For 2D XY Planar Slider** (2 floats: $[q_x, q_y]$ displacement in meters):
  ```bash
  ros2 topic pub --once /vmc/joint_cmd std_msgs/msg/Float64MultiArray "{data: [0.10, -0.12]}"
  ```
- **For Local +Z Link Slider** (1 float: $q_z$ displacement along $+z$ link axis):
  ```bash
  ros2 topic pub --once /vmc/joint_cmd std_msgs/msg/Float64MultiArray "{data: [0.08]}"
  ```

### Testing on the Real Robot (Hardware-in-the-Loop)

When connected to a physical robot running in torque-control mode:

1. **State Receiving & Scene Synchronization**:
   - The script continuously receives real joint telemetry ($\boldsymbol{q}, \dot{\boldsymbol{q}}$) from `/robot/joint_states`.
   - The MuJoCo simulation updates the robot configuration (`data.qpos`, `data.qvel`) and recomputes forward kinematics without disturbing the virtual prismatic slider.
2. **Torque Computation & ROS 2 Publishing**:
   - The virtual mechanism calculates the Cartesian spring-damper restoring forces between the robot end-effector and the prismatic carriage.
   - Using the Jacobian transpose $\boldsymbol{\tau}_{\text{VMC}} = \boldsymbol{J}^T \boldsymbol{F}$, joint torques are synthesized and published at 50 Hz to `/mujoco/robot/torques` (or your robot's command topic):
     ```bash
     # Mode 'total' publishes VMC torques + robot gravity compensation:
     python examples/fr3_prismatic_1d_x.py --torque-pub-topic /mujoco/robot/torques --torque-mode total

     # Mode 'vmc' publishes pure interaction torques (if robot controller computes gravity internally):
     python examples/fr3_prismatic_1d_x.py --torque-pub-topic /mujoco/robot/torques --torque-mode vmc
     ```
3. **Physical Effect (Virtual Guide Rail)**:
   - If a human pushes the real robot **along the allowed prismatic direction**, the virtual carriage slides with minimal resistance $\rightarrow$ near-zero restoring torque $\rightarrow$ the human feels the robot glide freely.
   - If the human pushes **off the allowed axis/plane**, the virtual carriage cannot move $\rightarrow$ high restoring torque $\boldsymbol{\tau}_{\text{VMC}}$ is generated and sent to the robot's physical motors $\rightarrow$ the robot physically resists and locks the motion to the prismatic path!

---

## Running Tests

Run the complete test suite:
```bash
pytest tests/ -v
```

All 21 automated tests cover:
- Core virtual mechanism & component physics
- Virtual slider path projection & endpoint snapping
- Selective state synchronizer & isolated dynamics
- ROS 2 bridge buffering, subscriptions, and publication
- Automatic environment and model loading
- 1D, 2D, and Local +Z prismatic constraints and guide mechanics
