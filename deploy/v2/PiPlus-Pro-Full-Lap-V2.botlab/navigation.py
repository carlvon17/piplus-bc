"""Vision navigation in the robot's level frame, x forward and y left."""

import math

from calibration import AMP, DEFAULT, LIMITS, POLICY_ORDER

PITCH = 0.6383716464042664
TRACK, ALIGN, AVOID, RECOVER = range(4)
HZ = 50
CAMERA_PERIOD = 2
NO_RANGE = 2.0


def clip(x, a, b):
    return max(a, min(b, x))


def lane(bins, previous=None):
    """Find a centre at each lookahead. The two markings are nominally 50 cm apart."""
    centers = []
    singles = {}
    for k, x in enumerate((0.32, 0.42, 0.53, 0.67, 0.84, 1.02)):
        vals = bins[k * 80 : k * 80 + 80]
        groups = []
        for j, count in enumerate(vals):
            if count < 1:
                continue
            if not groups or j > groups[-1][0] + 2:
                groups.append([j, 0.0, 0.0])
            g = groups[-1]
            g[0] = j
            g[1] += count
            g[2] += (j - 39.5) * count * 0.025
        # Allow perspective at bends. At a junction prefer the candidate in front.
        edges = [s / n for _, n, s in groups if n >= 2]
        pairs = [
            (a + b) * 0.5
            for i, a in enumerate(edges)
            for b in edges[i + 1 :]
            if 0.385 < b - a < 0.76
        ]
        if pairs:
            centers.append((x, min(pairs, key=abs), 2))
        elif len(edges) == 1:
            singles[x] = edges[0]
            centers.append((x, edges[0] - math.copysign(0.25, edges[0]), 1))
    # On the exit bend the same single stripe can cross the optical axis.
    # Follow that stripe spatially and temporally instead of swapping its side.
    if centers and all(n == 1 for _, _, n in centers):
        fixed = []
        for x, y, n in centers:
            edge = singles[x]
            ref = fixed[-1][1] if fixed else 0.0
            if not fixed and previous:
                prior = min(previous, key=lambda v: abs(v[0] - x))
                if abs(x - prior[0]) < 0.14:
                    ref = prior[1]
            y = min([edge - 0.25, edge + 0.25], key=lambda c: abs(c - ref))
            fixed.append((x, y, n))
        return fixed
    return centers


class Driver:
    def __init__(self, config):
        self.cfg = config
        self.clear_seconds = config["clear_seconds"]
        self.lost_ticks = round(HZ * config["lost_line_seconds"])
        self.reset()

    def reset(self):
        self.t = 0
        self.mode = TRACK
        self.enter = 0
        self.last_lane = -100
        self.count = 0
        self.clear = 0
        self.range = 2.0
        self.y = self.angle = 0.0
        self.lanes = []
        self.goal = self.cfg["relative_goal"]
        self.cmd = [0.0] * 3
        self.history = [0.0] * 345
        self.action = [0.0] * 20
        self.last = DEFAULT + [0.0, PITCH]
        self.visible = False
        self.raised = 0.0
        self.valid = False
        self.last_frame = -1
        self.ready = 0
        self.shift = 0.0
        self.align = 0.0
        self.align_t = -100

    def switch(self, mode):
        self.mode = mode
        self.enter = self.t
        self.count = 0
        self.ready = 0
        self.anchor = self.last[:]
        if mode == RECOVER:
            self.action = [0.0] * 20
            self.history = [0.0] * 345
            self.last_lane = -100
            self.y = self.angle = 0.0

    def watch(self, pixels):
        # Count new images only. Side boxes keep avoidance active even when the
        # central corridor is clear. The ONNX depth sentinel is not a detection.
        num, inside, near, floor_pixels = pixels[-4:]
        self.raised = inside
        self.valid = floor_pixels >= 64 or inside >= self.cfg["obstacle_pixels"]
        if not self.valid:
            # Unknown is not clear. Never use a lost depth image to resume AMP.
            self.visible = False
            self.range = NO_RANGE
            self.count = 0
            self.clear = 0
            return
        threshold = self.cfg["obstacle_pixels"]
        self.visible = num >= threshold
        self.clear = 0 if self.visible else self.clear + CAMERA_PERIOD
        self.range = near if inside >= threshold else NO_RANGE
        self.lanes = lane(pixels, self.lanes if self.t - self.last_lane < 10 else None)
        if self.lanes:
            self.last_lane = self.t
            y = min(self.lanes, key=lambda v: abs(v[0] - 0.48))[1]
            a, b = self.lanes[0], self.lanes[-1]
            angle = math.atan2(b[1] - a[1], b[0] - a[0]) if b[0] - a[0] > 0.12 else 0.0
            self.y += 0.32 * (y - self.y)
            self.angle += 0.32 * (angle - self.angle)
        # Fit only the near, paired edges for the V4 starting pose. A far bend
        # or a single visible stripe should not be used to estimate this pose.
        # Keep slices in front of the nearest obstacle. Its bright base may
        # otherwise be mistaken for pavement paint in the handoff pose.
        limit = min(0.67, self.range - 0.075)
        pairs = [v for v in self.lanes if v[2] == 2 and v[0] <= limit]
        if len(pairs) >= 2:
            a, b = pairs[0], pairs[-1]
            slope = (b[1] - a[1]) / (b[0] - a[0])
            if abs(slope) < 0.65:
                self.shift += 0.25 * (a[1] - a[0] * slope - self.shift)
                self.align += 0.25 * (math.atan(slope) - self.align)
                self.align_t = self.t
        if self.mode == TRACK:
            self.count = self.count + 1 if self.range < self.cfg["trigger_m"] else 0
            if self.count >= self.cfg["confirm_frames"]:
                self.switch(ALIGN)
        elif self.mode == ALIGN:
            if self.clear >= 30:
                # The apparent obstacle disappeared before the handoff.
                self.switch(TRACK)
            elif self.ready:
                if self.t - self.ready >= 30 and (
                    abs(self.align) > 0.086
                    or abs(self.shift) > 0.065
                    or abs(self.range - self.cfg["handoff_m"]) > 0.10
                    or self.t - self.align_t > 12
                ):
                    self.ready = 0
                elif self.t - self.ready >= 50 and self.visible:
                    self.switch(AVOID)
            elif (
                self.t - self.enter >= 35
                and self.t - self.align_t <= 12
                and abs(self.shift) < 0.045
                and abs(self.align) < 0.052
                and abs(self.range - self.cfg["handoff_m"]) < 0.06
            ):
                self.ready = self.t
        elif self.mode == AVOID and self.clear / HZ >= self.clear_seconds:
            self.switch(RECOVER)
        elif self.mode == RECOVER and self.t - self.enter >= 64:
            self.switch(TRACK)

    def follow(self):
        if not self.valid:
            return [0.0, 0.0, 0.0]
        if self.mode == ALIGN and not self.ready:
            if self.range == NO_RANGE or self.t - self.align_t > 12:
                return [0.0, 0.0, 0.0]
            error = self.range - self.cfg["handoff_m"]
            y = self.shift
            a = self.align
            return [
                0.12 if error > 0.042 else (-0.11 if error < -0.05 else 0.0),
                clip(1.55 * y, -0.2, 0.2)
                if abs(y) > 0.067
                else (math.copysign(0.1, y) if abs(y) > 0.028 else 0.0),
                math.copysign(clip(1.6 * abs(a), 0.34, 0.60), a)
                if abs(a) > 0.041
                else 0.0,
            ]
        if (
            self.mode != TRACK
            or self.t < 30
            or self.t - self.last_lane > self.lost_ticks
        ):
            return [0.0, 0.0, 0.0]
        vy = clip(1.5 * self.y, -0.28, 0.28)
        yaw = clip(1.25 * self.angle + 1.1 * self.y, -0.85, 0.85)
        return [
            self.cfg["track_speed_mps"],
            math.copysign(max(0.11, abs(vy)), vy) if abs(vy) > 0.045 else 0.0,
            math.copysign(max(0.22, abs(yaw)), yaw) if abs(yaw) > 0.09 else 0.0,
        ]

    def observe(self, v, frame):
        # Some editor versions rewind the frame clock on replay before reset().
        if frame is not None:
            if frame.index < self.last_frame:
                self.reset()
            self.last_frame = frame.index
        if self.t % CAMERA_PERIOD == 0:
            self.watch(v["pixels"])
        # Map body-frame commands into the factory filtered velocity channels.
        desired = self.follow()
        alpha = AMP["cmd_vel_filter_scale_soccer"]
        for i, (val, lim, dead) in enumerate(
            zip(desired, (0.4, 0.4, 1.0), (0.08, 0.08, 0.17))
        ):
            old = (1 - alpha) * self.cmd[i]
            raw = clip((val - old) / alpha, -lim, lim) if val else 0.0
            filtered = alpha * raw + old
            self.cmd[i] = filtered if abs(filtered) >= dead else 0.0
        q, dq = v["q"], v["dq"]
        # 5 x 69, oldest first. Neck motors are controlled independently.
        row = (
            list(v["gyro"])
            + list(v["gravity"])
            + self.cmd
            + [q[j] - DEFAULT[j] for j in POLICY_ORDER]
            + [dq[j] for j in POLICY_ORDER]
            + self.action
        )
        self.history = self.history[69:] + [clip(x, -18.0, 18.0) for x in row]
        return {
            "amp": self.history,
            "goal": self.goal,
            "mode": [self.mode],
            "info": [
                self.y,
                self.angle,
                self.range if self.range != NO_RANGE else -1.0,
                float(self.visible),
                self.clear / HZ,
                *self.cmd,
                self.raised,
                float(self.valid),
                self.shift * 100.0,
                math.degrees(self.align),
            ],
        }

    def choose(self, v, frame):
        if self.mode == AVOID:
            target = list(v["v4"])
            self.action = [0.0] * 20
        else:
            target = DEFAULT + [0.0, PITCH]
            for i, j in enumerate(POLICY_ORDER):
                self.action[i] = clip(v["raw"][i], -10.0, 10.0)
                target[j] += (
                    AMP["action_scale"] * AMP["action_scales"][i] * self.action[i]
                )
        if self.mode == ALIGN and self.ready:
            # AMP holds both shoulders down at rest. Begin the supervised
            # policy's arm lift over 0.30 s so it can initiate the first step.
            lift = 0.015 * clip(self.t - self.ready - 35, 0, 15)
            target[13] -= lift
            target[17] += lift
        if self.mode == RECOVER:
            alpha = clip((self.t - self.enter + 1) / 20, 0.0, 1.0)
            target = [a + (b - a) * alpha for a, b in zip(self.anchor, target)]
        self.t += 1
        target = [clip(x, *bound) for x, bound in zip(target, LIMITS)]
        self.last = target
        return {"target": target}
