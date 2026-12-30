"""Pi Plus adaptation of SuperVisualMimic cf889b3, models.py and
representations.py. Apache 2.0, see upstream/{LICENSE,NOTICE}.
Changes: fixed physical scales, matrix rotation, Pi PD residual, two-channel
height image and the native motor mapping.
"""

import torch
from torch import nn

from piplus_bc.robot.model import EFFORT, JOINT_NAMES, KD, KP, LIMITS, Q0

ACTION_MODE = "mjcf_radian_residual_v1"


def motor_spec():
    return {
        "mode": ACTION_MODE,
        "names": list(JOINT_NAMES),
        "standing_rad": Q0.tolist(),
        "joint_limits_rad": LIMITS.tolist(),
        "effort_max_nm": EFFORT.tolist(),
        "kp": KP.tolist(),
        "kd": KD.tolist(),
    }


class Motors(nn.Module):
    """One policy unit is one radian. Only MJCF bounds clip the setpoint."""

    def __init__(self):
        super().__init__()
        # Rest and actuator parameters always come from the current assets.
        # A checkpoint cannot overwrite them when the model is restored.
        for name, values in (
            ("rest", Q0),
            ("limits", LIMITS),
            ("effort", EFFORT),
            ("kp", KP),
            ("kd", KD),
        ):
            self.register_buffer(
                name, torch.tensor(values, dtype=torch.float32), persistent=False
            )
        if not (
            (self.rest >= self.limits[:, 0]) & (self.rest <= self.limits[:, 1])
        ).all():
            raise ValueError("Standing pose outside MJCF joint ranges")

    def forward(self, action):
        return (self.rest + action).clamp(self.limits[:, 0], self.limits[:, 1])

    def torque(self, q, dq, target):
        return (self.kp * (target - q) - self.kd * dq).clamp(-self.effort, self.effort)
