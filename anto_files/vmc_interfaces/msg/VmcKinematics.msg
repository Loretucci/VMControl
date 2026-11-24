std_msgs/Header header
uint64 reference_id
bool robot_valid
bool reference_valid
geometry_msgs/Point tcp
# Fixed virtual PAD point, 0.262 m from the flange; independent of finger aperture.
geometry_msgs/Point fingertips
geometry_msgs/Point target
float64 tcp_speed
geometry_msgs/Point[] source_points
geometry_msgs/Point[] target_points
string reason
bool simulated
