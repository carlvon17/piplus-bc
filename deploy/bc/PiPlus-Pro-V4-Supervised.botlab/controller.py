"""Pi Plus Pro · V4 监督策略。观测只取自机载传感器与起点相对目标。"""

import math

from botlab import (
    Model,
    PolicyController,
    Robot,
    Sensor,
    constant,
    norm,
    project,
    read_config,
    take,
)

cfg = read_config("config/runtime.yaml")
project(
    cfg["name"],
    control_hz=cfg["control_hz"],
    physics_hz=cfg["physics_hz"],
    panels={
        "metrics": read_config("config/metrics.yaml"),
        "watch": read_config("config/watch.yaml"),
    },
)
robot = Robot(
    "assets/robot/scene.xml", preset="config/robot.preset.yaml", name="Pi Plus Pro"
)
camera = Sensor(robot, preset="config/camera.preset.yaml", name="头部 RGB-D")
projector = Model("assets/models/rgbd.onnx", provider="wasm", name="高度图与白线")
policy = Model("assets/models/supervised.onnx", provider="wasm", name="V4 监督策略")


def create_controller(sim):
    gravity = robot.projected_gravity()
    joints = robot.joint_position(order="native")
    # 相机与颈部姿态同步采样。投影器每两步更新一次，其间保持上次的高度图。
    features = projector(
        gravity,
        take(joints, [20, 21]),
        camera.rgb(max_age=0),
        camera.depth(max_age=0),
        input_name="frame",
        output_name="features",
        control_decimation=cfg["camera_decimation"],
    )
    # state / next_state 由 BotLab 回传，包含里程计、白线滤波和 10 帧历史。
    target = policy(
        gravity,
        robot.base_angular_velocity(),
        joints,
        robot.joint_velocity(order="native"),
        constant(cfg["relative_goal"]),
        features,
        input_name="obs",
        output_name="target_rad",
    ).action()
    # 世界坐标和速度只用于面板显示，不进入上面两个模型。
    metrics = {
        "goal_cm": 100 * norm(robot.qpos([0, 1]) - constant(cfg["display_goal_xy"])),
        "speed": norm(robot.qvel([0, 1, 2])),
        "head_yaw": joints.at(20) * (180 / math.pi),
        "head_pitch": joints.at(21) * (180 / math.pi),
    }
    # 输出为绝对关节角，BotLab 在每个 1 ms 物理子步执行位置 PD。
    return PolicyController(
        robot, target=target, metrics=metrics, end_after_steps=cfg["steps"]
    )
