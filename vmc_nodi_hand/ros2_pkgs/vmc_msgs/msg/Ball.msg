# [NEW 24/11/2026] One ball seen by the camera (contract: card 20). camera -> pgoal inside a BallArray,
# pgoal -> pwhere on /goal_object. Python twin: examples/thesis/nodes/interfaces.py (Ball).
std_msgs/Header header        # stamp = CAPTURE time, frame_id = fr3_link0
bool valid                    # false = "no ball" (on /goal_object when pgoal has nothing to choose)
geometry_msgs/Point center    # ball centre [m], fr3_link0
float32 radius                # [m]
float32 confidence            # detector confidence [0, 1]
float32 fit_rms               # RMS of the sphere fit [m]
# future (chat 4): grasp pose (position + orientation) for non-symmetric objects
