# [NEW 24/11/2026] Where the TCP must go, and why (/target, card 20). pwhere -> pgripper, vmc.
# kind travels TOGETHER with the pose: pgripper and the vmc never see one without the other.
uint8 BALL=1                  # grasp the ball
uint8 DROP=2                  # carry the object to the drop point and release it
uint8 HOME=3                  # nothing to do: go home

std_msgs/Header header        # stamp = time pwhere computed it, frame_id = fr3_link0
uint8 kind                    # one of the constants above
geometry_msgs/Pose tcp        # TCP pose already resolved by pwhere (orientation included), fr3_link0, m
