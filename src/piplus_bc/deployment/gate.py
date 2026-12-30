"""Enclose the unmodified V4 inference graph in a mode check for Web and native ORT."""

import onnx
from onnx import TensorProto as T
from onnx import helper as h

from ..paths import BC_PROJECT

SOURCE = BC_PROJECT / "assets/models/supervised.onnx"


def tensor(name, shape):
    return h.make_tensor_value_info(name, T.FLOAT, shape)


def export(output):
    model = onnx.load(SOURCE)
    active = model.graph
    assert [v.name for v in active.input] == ["obs", "state"]
    assert [v.name for v in active.output] == ["target_rad", "next_state"]
    # If branches refer to outer scope for the original observation and memory.
    del active.input[:]
    idle = h.make_graph(
        [
            h.make_node(
                "Constant",
                [],
                [name],
                value=h.make_tensor(name + "_const", T.FLOAT, [1, n], [0.0] * n),
            )
            for name, n in (("idle_target", 22), ("idle_memory", 779))
        ],
        "reset_when_inactive",
        [],
        [tensor("idle_target", [1, 22]), tensor("idle_memory", [1, 779])],
    )
    outer = h.make_graph(
        [
            h.make_node("Split", ["input", "sizes"], ["obs", "mode"], axis=1),
            h.make_node("Equal", ["mode", "avoid_mode"], ["is_avoid"]),
            h.make_node("Squeeze", ["is_avoid"], ["enabled"]),
            h.make_node(
                "If",
                ["enabled"],
                ["angles", "memory"],
                then_branch=active,
                else_branch=idle,
            ),
            h.make_node("Identity", ["angles"], ["target_rad"]),
            h.make_node("Identity", ["memory"], ["next_state"]),
        ],
        "supervised_with_reset",
        [tensor("input", [1, 2462]), tensor("state", [1, 779])],
        [tensor("target_rad", [1, 22]), tensor("next_state", [1, 779])],
        [
            h.make_tensor("sizes", T.INT64, [2], [2461, 1]),
            h.make_tensor("avoid_mode", T.FLOAT, [], [2.0]),
        ],
    )
    model.graph.CopyFrom(outer)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, output)
