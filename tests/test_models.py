"""Check the exported model boundary against the original supervised model."""

import unittest
from importlib.util import find_spec
from zipfile import ZipFile

from piplus_bc.paths import BC_PROJECT, V2_PROJECT


def load(project, name):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    with ZipFile(project.with_suffix(".botlab.zip")) as bundle:
        return ort.InferenceSession(
            bundle.read(f"assets/models/{name}.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )


@unittest.skipUnless(find_spec("onnxruntime"), "requires ONNX Runtime")
class WebModelTest(unittest.TestCase):
    def test_gated_v4(self):
        import numpy as np

        model = load(V2_PROJECT, "supervised")
        original = load(BC_PROJECT, "supervised")
        rng = np.random.default_rng(241230)
        state = np.zeros((1, 779), np.float32)
        for mode in [0, 1, 2, 2, 2, 3, 0, 2, 2, 3]:
            obs = rng.normal(0, 0.05, (1, 2461)).astype(np.float32)
            obs[0, 2] = -1.0
            obs[0, 50] = 2.635
            data = np.concatenate((obs, np.array([[mode]], dtype=np.float32)), axis=1)
            a, b = model.run(None, {"input": data, "state": state})
            if mode == 2:
                action, memory = original.run(None, {"obs": obs, "state": state})
                np.testing.assert_allclose(a, action, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(b, memory, rtol=1e-5, atol=1e-6)
            else:
                self.assertFalse(a.any())
                self.assertFalse(b.any())
            state = b

    def test_depth_decision_does_not_depend_on_color(self):
        import numpy as np

        model = load(V2_PROJECT, "lanes")
        frame = np.zeros((1, 62213), np.float32)
        frame[0, 2] = -1.0
        frame[0, 4] = 0.63837165
        frame[0, -15552:] = 0.75 / 3.0
        gray = model.run(None, {"frame": frame})[0][0, -4:]
        frame[0, 5:-15552:3] = 1.0
        red = model.run(None, {"frame": frame})[0][0, -4:]
        np.testing.assert_array_equal(gray, red)
        self.assertGreater(gray[1], 24.0)
        frame[0, -15552:] = 0.0
        invalid = model.run(None, {"frame": frame})[0][0, -4:]
        np.testing.assert_array_equal(invalid, [0.0, 0.0, 2.0, 0.0])


if __name__ == "__main__":
    unittest.main()
