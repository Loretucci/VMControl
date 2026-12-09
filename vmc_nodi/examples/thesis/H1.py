#!/usr/bin/env python3
"""H1: VMC that drives a custom end-effector point (EEc), not the flange (EE),
to a static target r*. Runs in pure simulation or on the real FR3 via ROS 2."""

# Make the mujoco_vmc library importable without installing it (no pip install / venv on our PCs).
from pathlib import Path
import sys

# This file is in <repo>/examples/thesis/H1.py: three .parent go up to the repo root,
# the folder that contains mujoco_vmc/ (.parent -> thesis, .parent.parent -> examples, .parent.parent.parent -> repo root)
project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)  # Python searches for modules in sys.path, starting from index 0
                                     # From here we take: mujoco_vmc file . Inide this file we find all the mechanism e utils

import argparse
import time

import mujoco
from mujoco import viewer
import numpy as np

from mujoco_vmc import (
    LinearDamper,
    LinearSpring,
    MuJoCoSite,
    ObjectState,
    RobotROSBridge,
    RobotStateSynchronizer,
    StaticObject,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
    resolve_menagerie_path,
    load_env,
)


def main():
    parser = argparse.ArgumentParser(description="Franka FR3 - EEc to static target (H1)")

    # Simulation
    parser.add_argument("--timestep", type=float, default=0.001,
                        help="Physics timestep in s (default 0.001 = 1 kHz, like Franka FCI)")
    parser.add_argument("--headless", action="store_true",
                        help="Run without the MuJoCo viewer (mandatory on the real robot)")
    parser.add_argument("--duration", type=float, default=20.0,
                        help="Duration in s when headless (<= 0 runs indefinitely)")

    # Control (virtual spring-damper on EEc)
    parser.add_argument("--stiffness", type=float, default=300.0,
                        help="Spring stiffness in N/m")
    parser.add_argument("--damping", type=float, default=30.0,
                        help="Damper coefficient in N*s/m")
    parser.add_argument("--max-force", type=float, default=15.0,
                        help="Spring force saturation in N (TanhSpring)")

    # EEc
    parser.add_argument("--offset", type=float, default=0.1034, # I put the standard TCP of the Franka Hand; if we change gripper/EEc we have to measure this value and put it also in the Desk interface
                        help="EE -> EEc distance along the flange z axis, in m")

    # ROS 2 (real robot)
    parser.add_argument("--update-state", action="store_true",                                  # --update-state in terminal == args.update_state in code
                        help="Read the real robot joint state from ROS")
    parser.add_argument("--publish-torques", action="store_true",                               # --publish-torques in terminal == args.publish_torques in code
                        help="Publish computed joint torques to ROS")
    parser.add_argument("--sub-topic", type=str, default="/robot/joint_states",
                        help="Topic with the real robot JointState")
    parser.add_argument("--torque-pub-topic", type=str, default="/mujoco/robot/torques",   # --torque-pub-topic == args.torque_pub_topic
                        help="Topic where torques are published")
    parser.add_argument("--torque-mode", type=str, default="vmc", choices=["total", "vmc"],     # --torque-mode == args.torque_mode
                        help="'vmc' = VMC torques only, 'total' = VMC + gravity/Coriolis")
    parser.add_argument("--pub-rate", type=float, default= 50.0,                               # --pub-rate == args.pub_rate
                        help="Torque publishing rate in Hz")
    

    args = parser.parse_args()
    print(args)   # summary of the parameters used in this run


    
# .XML modification through Python using MuJoCo functions
    # Load the original menagerie FR3 scene
    scene_xml = resolve_menagerie_path() / "franka_fr3" / "scene.xml"

    # Build the site for EEc
    spec = mujoco.MjSpec.from_file(str(scene_xml))        # Difference with MjModel: MjSpec reads the .xml file but doesn't compile it -> we can modify the menagerie model (the original one) adding the site
                                                          # MjSpec creates an in-memory representation of the model, so the original .xml file remains identical as before the modification
    link7 = spec.body("fr3_link7")
    link7.add_site(name="eec", pos=[0, 0, 0.107 + args.offset], size=[0.01, 0, 0], rgba=[0, 1, 0, 1])  # It corresponds to <site name="eec" pos="0 0 z" quat="1 0 0 0" size="0.01" rgba="0 1 0 1"/> in the xml file.
  


    # Compile the modified model and create its data
    model = spec.compile()
    model.opt.timestep= args.timestep               #Integration step used by MjStep (1kHZ == 0,001 s)
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION  # Deactivation of the menagerie actuators (the menagerie model has them actuated); we decide the torque using qfrc_applied
    
    data=mujoco.MjData(model)                     # Creates the default arrays of qpos and qvel with unusual values (this is the reason why we use mj_resetDataKeyframe)

    mujoco.mj_resetDataKeyframe(model, data, 0)   # Pose "home": 0 = chosen index among the possible keyframe indexes. 0 corresponds to home <key name="home" qpos="0 0 0 -1.57079 0 1.57079 -0.7853" ctrl="..."/>
    mujoco.mj_forward(model, data)                # Compute the position of the sites

    

    # Find the site ids
    ee_id=model.site("attachment_site").id
    eec_id= model.site("eec").id

    pos_ee= data.site_xpos[ee_id]
    pos_eec=data.site_xpos[eec_id]

    distance = np.linalg.norm(pos_ee - pos_eec)

    print(f"EE site position: {pos_ee}, EEc site position: {pos_eec}")
    print(f"Distance between EE and EEc sites: {distance}")


# Creation of spring and damper between target (desired pos) and source. Target as a StaticObject
    r_star = np.array([0.50, 0.10, 0.40])   # Desired point x, y, z in meters, world ref frame
    source = MuJoCoSite(eec_id, "eec")
    target = StaticObject(ObjectState(r_star), name="target") # we associate the r_star position with the target

    components= [TanhSpring(stiffness= args.stiffness , max_force = args.max_force),
                  LinearDamper(damping=  args.damping)]
    
    connections= VirtualConnection( source=source ,
                                    target=target ,
                                    components=components ,
                                    name = "eec_to_target")

    mechanism =  VirtualMechanism(connections=[connections])
    forces = mechanism.compute_forces(model,data)        #verify that the force is computed. We don't apply this force
    print(f"Forces between target and source: {forces}")
   
# BRIDGE with ROS

    use_ros = args.update_state or args.publish_torques     # If one of the two flags is true, I need ROS 2: if I receive the state or if I publish the torques

    if use_ros:
        synchronizer = RobotStateSynchronizer(model)   # joint_names not defined, because if None it searches the fr3 joints in the model automatically

        bridge = RobotROSBridge(
            synchronizer=synchronizer,
            sub_topic=args.sub_topic if args.update_state else None,    # with sub_topic this script subscribes to the joint state of the robot
            pub_torque_topic=args.torque_pub_topic if args.publish_torques else None,
            pub_rate_hz=args.pub_rate
        )
        bridge.start()

        print(f"Found joints (joint_names=None): {synchronizer.joint_names}, found qvel indices: {synchronizer.qvel_indices}")



    def step_iteration():


        if args.update_state:                       # You set them to True from the terminal: fase1/avvia.sh fase3/H1.py --update-state --publish-torques 
            bridge.apply_incoming_state(data)       # If a message arrives from the bridge ROS->MuJoCo, put it (q and q dot) in data
        
        data.qfrc_applied[:]= 0.0                   # Set all the joint torques to zero
        mechanism.apply(model, data)              # Compute qfrc_applied = J_EEcᵀ f, but it's not applied yet at each dt=0,001 s

        # Reading the 7 torques computed by .apply
        if args.publish_torques:
            tau = data.qfrc_applied[synchronizer.qvel_indices].copy() # copy because here we are considering two different robots: the real one and the MuJoCo one

            # g(q) and Coriolis to the REAL robot if necessary
            if args.torque_mode == "total":
                tau += data.qfrc_bias[synchronizer.qvel_indices]  
        
            bridge.publish(data, torques=tau)        # Publishing through the ROS bridge from MuJoCo to the real Franka

        data.qfrc_applied[:] += data.qfrc_bias    # + gravity/Coriolis (only in the MuJoCo simulation, always necessary)
        mujoco.mj_step(model,data)


    #SAFETY CHECK: wait the first real status and then apply force. 
        #We want to avoid that the home robot status at the beginning is different wrt the home code status: creating force. If the status don't arrive->fault
       # Wait for the first real robot state before starting the controller:
    # until then data contains the simulated home pose, not the real one
    if args.update_state:
        t0 = time.perf_counter()
        while not bridge.apply_incoming_state(data):   # exits as soon as the first state arrives
            if time.perf_counter() - t0 > 5.0:          # no state within 5 s: wrong topic or robot off
                print(f"No robot state received on {args.sub_topic} within 5 s: stopping.")
                bridge.stop()
                return
            time.sleep(0.01)                            # avoid using 100% CPU while waiting

        # Here the while ended by itself: the real state is in data
        print(f"Received robot state. Real EEc position: {data.site_xpos[eec_id]}")

        # Safety check: the target must not be too far from the real EEc position
        dist0 = np.linalg.norm(r_star - data.site_xpos[eec_id])
        if dist0 > 0.20:
            print(f"Target too far from EEc ({dist0:.3f} m > 0.20 m): stopping.")
            bridge.stop()
            return
    


    # Starting loop  

    # Loop in real time with the simulation 
    dt = model.opt.timestep
    t_start = time.perf_counter()  
    sim_time = 0.0

    try:
        while args.duration <= 0 or sim_time < args.duration: # the loop continues if duration is infinite or if the simulation has not reached the desired duration
            wall_time = time.perf_counter() - t_start         # count how much time has passed from the start
            if wall_time - sim_time > 0.1:                    # if the simulation falls behind
                sim_time = wall_time                          # we bring it back to real time
            while sim_time < wall_time:
                step_iteration()
                sim_time += dt
            time.sleep(0.0002)
    except KeyboardInterrupt:

        print("\n[INFO] Interrupted by user (Ctrl+C).")
    print(f"Final distance between target and source: {np.linalg.norm(r_star - data.site_xpos[eec_id])}")
    
    if use_ros:
        bridge.stop()



          
if __name__ == "__main__":
    main()
