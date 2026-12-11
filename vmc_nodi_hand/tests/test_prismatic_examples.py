import mujoco
import numpy as np
import pytest

from mujoco_vmc import (
    LinearDamper,
    MuJoCoBody,
    MuJoCoSite,
    RobotStateSynchronizer,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
    resolve_menagerie_path,
)
from examples.fr3_prismatic_1d_x import build_prismatic_1d_model
from examples.fr3_prismatic_2d_xy import build_prismatic_2d_model
from examples.fr3_prismatic_link_z import build_dual_link_model


@pytest.fixture
def menagerie_path():
    return resolve_menagerie_path()


def test_1d_prismatic_x_constraint(menagerie_path):
    """Verify that the 1D prismatic mechanism allows X motion while strictly constraining Y and Z."""
    scene_xml = menagerie_path / "franka_fr3" / "scene.xml"
    base_model = mujoco.MjModel.from_xml_path(str(scene_xml))
    base_data = mujoco.MjData(base_model)

    initial_qpos = np.array([0.0, -0.4, 0.0, -2.1, 0.0, 1.7, 0.78])
    base_data.qpos[:7] = initial_qpos
    mujoco.mj_forward(base_model, base_data)

    ee_id_base = base_model.site("attachment_site").id
    p_init = base_data.site_xpos[ee_id_base].copy()

    # Build model with 1D slide joint at p_init
    model = build_prismatic_1d_model(menagerie_path, p_init)
    data = mujoco.MjData(model)

    sync = RobotStateSynchronizer(model)
    sync.set_state(data, initial_qpos, forward=True)

    ee_id = model.site("attachment_site").id
    slider_id = model.body("prismatic_x_slider").id
    slide_jnt_id = model.joint("x_slide_joint").id
    slide_qpos_adr = model.jnt_qposadr[slide_jnt_id]
    slide_dof_adr = model.jnt_dofadr[slide_jnt_id]

    conn = VirtualConnection(
        MuJoCoSite(ee_id, "attachment_site"),
        MuJoCoBody(slider_id, "slider"),
        [TanhSpring(1200.0, 150.0), LinearDamper(50.0)],
    )
    mechanism = VirtualMechanism([conn])

    # Command +0.08 m along X
    q_target = 0.08
    for _ in range(800):
        tau = 2500.0 * (q_target - data.qpos[slide_qpos_adr]) - 80.0 * data.qvel[slide_dof_adr]
        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)
        data.qfrc_applied[:] += data.qfrc_bias[:]
        data.qfrc_applied[slide_dof_adr] += tau
        mujoco.mj_step(model, data)

    delta = data.site_xpos[ee_id] - p_init
    assert delta[0] > 0.06, f"Expected significant X motion, got {delta[0]}"
    assert abs(delta[1]) < 0.005, f"Expected Y constraint, got {delta[1]}"
    assert abs(delta[2]) < 0.005, f"Expected Z constraint, got {delta[2]}"


def test_2d_prismatic_xy_constraint(menagerie_path):
    """Verify that the 2D planar prismatic mechanism allows XY motion while strictly constraining Z."""
    scene_xml = menagerie_path / "franka_fr3" / "scene.xml"
    base_model = mujoco.MjModel.from_xml_path(str(scene_xml))
    base_data = mujoco.MjData(base_model)

    initial_qpos = np.array([0.0, -0.4, 0.0, -2.1, 0.0, 1.7, 0.78])
    base_data.qpos[:7] = initial_qpos
    mujoco.mj_forward(base_model, base_data)

    ee_id_base = base_model.site("attachment_site").id
    p_init = base_data.site_xpos[ee_id_base].copy()

    # Build model with 2D planar slide joints at p_init
    model = build_prismatic_2d_model(menagerie_path, p_init)
    data = mujoco.MjData(model)

    sync = RobotStateSynchronizer(model)
    sync.set_state(data, initial_qpos, forward=True)

    ee_id = model.site("attachment_site").id
    slider_id = model.body("prismatic_xy_slider").id
    adr_x = model.jnt_qposadr[model.joint("slide_x_joint").id]
    adr_y = model.jnt_qposadr[model.joint("slide_y_joint").id]
    dof_x = model.jnt_dofadr[model.joint("slide_x_joint").id]
    dof_y = model.jnt_dofadr[model.joint("slide_y_joint").id]

    conn = VirtualConnection(
        MuJoCoSite(ee_id, "attachment_site"),
        MuJoCoBody(slider_id, "slider"),
        [TanhSpring(1200.0, 150.0), LinearDamper(50.0)],
    )
    mechanism = VirtualMechanism([conn])

    # Command +0.06 m in X, -0.05 m in Y
    cmd_x, cmd_y = 0.06, -0.05
    for _ in range(800):
        tau_x = 2500.0 * (cmd_x - data.qpos[adr_x]) - 80.0 * data.qvel[dof_x]
        tau_y = 2500.0 * (cmd_y - data.qpos[adr_y]) - 80.0 * data.qvel[dof_y]
        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)
        data.qfrc_applied[:] += data.qfrc_bias[:]
        data.qfrc_applied[dof_x] += tau_x
        data.qfrc_applied[dof_y] += tau_y
        mujoco.mj_step(model, data)

    delta = data.site_xpos[ee_id] - p_init
    assert delta[0] > 0.04, f"Expected X motion, got {delta[0]}"
    assert delta[1] < -0.03, f"Expected Y motion, got {delta[1]}"
    assert abs(delta[2]) < 0.005, f"Expected Z constraint, got {delta[2]}"


def test_dual_link_local_z_constraint(menagerie_path):
    """Verify that the dual-link mechanism constrains robot motion along local +Z axis."""
    scene_xml = menagerie_path / "franka_fr3" / "scene.xml"
    base_model = mujoco.MjModel.from_xml_path(str(scene_xml))
    base_data = mujoco.MjData(base_model)

    initial_qpos = np.array([0.0, -0.4, 0.0, -2.1, 0.0, 1.7, 0.78])
    base_data.qpos[:7] = initial_qpos
    mujoco.mj_forward(base_model, base_data)

    ee_id_base = base_model.site("attachment_site").id
    p_init = base_data.site_xpos[ee_id_base].copy()
    R_init = base_data.site_xmat[ee_id_base].reshape(3, 3).copy()
    u_z = R_init[:, 2].copy()
    u_z /= np.linalg.norm(u_z)

    model, _ = build_dual_link_model(menagerie_path, p_init, u_z, link_length=0.20)
    data = mujoco.MjData(model)

    sync = RobotStateSynchronizer(model)
    sync.set_state(data, initial_qpos, forward=True)

    r_base_site = MuJoCoSite(model.site("attachment_site").id, "attachment_site")
    r_tip_site = MuJoCoSite(model.site("ee_link_tip").id, "robot_ee_tip")
    v_base_site = MuJoCoSite(model.site("v_link_base").id, "v_link_base")
    v_tip_site = MuJoCoSite(model.site("v_link_tip").id, "v_link_tip")

    c1 = VirtualConnection(r_base_site, v_base_site, [TanhSpring(1200.0, 150.0), LinearDamper(50.0)])
    c2 = VirtualConnection(r_tip_site, v_tip_site, [TanhSpring(1200.0, 150.0), LinearDamper(50.0)])
    mechanism = VirtualMechanism([c1, c2])

    slide_jnt_id = model.joint("z_slide_joint").id
    slide_qpos_adr = model.jnt_qposadr[slide_jnt_id]
    slide_dof_adr = model.jnt_dofadr[slide_jnt_id]

    # Command +0.07 m along the link axis
    q_target = 0.07
    for _ in range(1000):
        tau = 3000.0 * (q_target - data.qpos[slide_qpos_adr]) - 90.0 * data.qvel[slide_dof_adr]
        data.qfrc_applied[:] = 0.0
        mechanism.apply(model, data)
        data.qfrc_applied[:] += data.qfrc_bias[:]
        data.qfrc_applied[slide_dof_adr] += tau
        mujoco.mj_step(model, data)

    ee_id = model.site("attachment_site").id
    delta = data.site_xpos[ee_id] - p_init
    delta_along = np.dot(delta, u_z)
    delta_perp = delta - delta_along * u_z

    assert delta_along > 0.05, f"Expected motion along link axis, got {delta_along}"
    assert np.linalg.norm(delta_perp) < 0.012, f"Expected transverse constraint, got {np.linalg.norm(delta_perp)}"
