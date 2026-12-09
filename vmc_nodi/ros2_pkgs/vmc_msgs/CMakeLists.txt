cmake_minimum_required(VERSION 3.8)
project(vmc_msgs)

# [NEW 24/11/2026] Messages of the node architecture (card 20). Interfaces only: no code.
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Ball.msg"
  "msg/BallArray.msg"
  "msg/GripperState.msg"
  "msg/Target.msg"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
