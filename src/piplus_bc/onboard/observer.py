"""White-line measurements shared by training and export."""

import torch


class Observer:
    @torch.no_grad()
    def update_lines(self, lines, velocity, gyro):
        # Each line has independent confidence and time since last observation.
        # Account for local displacement and rotation during short occlusions.
        y, angle, conf, _, age = self.lines.unbind(-1)
        yaw = 0.02 * gyro[:, 2:3]
        y = y + 0.02 * (velocity[:, :1] * angle.tan() - velocity[:, 1:2]) - 0.40 * yaw
        angle = (angle - yaw).clamp(-1.0, 1.0)
        age = (age + 1 / 12).clamp_max(1.0)
        conf = conf * 0.85
        if lines is not None:
            ny, na, nc, valid = lines.unbind(-1)
            accept = (valid > 0.5) & (
                (age >= 0.65) | ((ny - y).abs() < 0.06 + 0.07 * age)
            )
            y = torch.where(accept, ny, y)
            angle = torch.where(accept, na, angle)
            conf = torch.where(accept, nc, conf)
            age = torch.where(accept, 0.0, age)
        mask = (age < 1.0) & (conf > 0.03)
        self.lines = torch.stack(
            (y * mask, angle * mask, conf * mask, mask.float(), age), -1
        )
