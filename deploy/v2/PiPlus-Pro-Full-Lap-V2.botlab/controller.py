"""Pi Plus Pro · 机载 RGB-D 巡线和 V4 避障。"""

from botlab import (
    Model,
    PolicyController,
    Robot,
    Sensor,
    compute,
    project,
    read_config,
    take,
)
from navigation import Driver

cfg = read_config("config/runtime.yaml")
project(
    cfg["name"],
    control_hz=50,
    physics_hz=1000,
    panels={
        "metrics": read_config("config/metrics.yaml"),
        "watch": read_config("config/watch.yaml"),
    },
)
robot = Robot(
    "assets/robot/scene.xml", preset="config/robot.preset.yaml", name="Pi Plus Pro"
)
camera = Sensor(robot, preset="config/camera.preset.yaml", name="头部 RGB-D")
lanes = Model("assets/models/lanes.onnx", provider="wasm", name="白线和障碍物测量")
amp = Model("assets/models/amp.onnx", provider="wasm", name="原厂 AMP")
projector = Model("assets/models/rgbd.onnx", provider="wasm", name="V4 高度图和白线")
policy = Model("assets/models/supervised.onnx", provider="wasm", name="V4 监督避障")


def create_controller(sim):
    nav = Driver(cfg)
    down = robot.projected_gravity()
    gyro = robot.base_angular_velocity()
    q = robot.joint_position(order="native")
    dq = robot.joint_velocity(order="native")
    frame = [down, take(q, [20, 21]), camera.rgb(max_age=0), camera.depth(max_age=0)]
    pixels = lanes(
        *frame, input_name="frame", output_name="lanes", control_decimation=2
    )
    features = projector(
        *frame, input_name="frame", output_name="features", control_decimation=2
    )
    steer = compute(
        "steer",
        inputs={"pixels": pixels, "gravity": down, "gyro": gyro, "q": q, "dq": dq},
        outputs={"amp": 345, "goal": 3, "mode": 1, "info": 12},
        run=nav.observe,
        reset=nav.reset,
    )
    raw = amp(steer["amp"], input_name="observation", output_name="action")
    # One ordinary recurrent session. Inactive steps return empty memory.
    avoid = policy(
        down,
        gyro,
        q,
        dq,
        steer["goal"],
        features,
        steer["mode"],
        input_name="input",
        output_name="target_rad",
    )
    target = compute(
        "motor_targets",
        inputs={"raw": raw, "v4": avoid},
        outputs={"target": 22},
        run=nav.choose,
    )
    info = steer["info"]
    return PolicyController(
        robot,
        target=target["target"].action(),
        metrics={
            "mode": steer["mode"],
            "offset": info.at(0) * 100,
            "visible": info.at(3),
            "gap": info.at(2),
            "clear": info.at(4),
            "raised": info.at(8),
            "valid": info.at(9),
            "shift": info.at(10),
            "yaw_error": info.at(11),
            "vx": info.at(5),
            "turn": info.at(7),
        },
        end_after_steps=cfg["steps"],
    )
