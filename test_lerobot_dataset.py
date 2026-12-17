"""Unit tests for lerobot_dataset.py: container packet times read without decoding, and the
area-average thumbnail.
Run: cd dataset_quality && python -m unittest test_lerobot_dataset"""

import unittest

import numpy as np

import lerobot_dataset as ld


class TestContainerPts(unittest.TestCase):
    def test_container_pts_reads_packets(self):
        import av, os, tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "v.mp4")
            with av.open(path, "w") as c:
                s = c.add_stream("libx264", rate=30)
                s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
                s.time_base = __import__("fractions").Fraction(1, 30)
                for i in [j for j in range(90) if j not in (40, 41)]:
                    f = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i, np.uint8), format="rgb24")
                    f.pts = i
                    for p in s.encode(f):
                        c.mux(p)
                for p in s.encode():
                    c.mux(p)
            t = ld.container_pts(path, fps=30.0)
            self.assertEqual(len(t), 88)
            self.assertAlmostEqual(t[-1], 89 / 30, places=3)
            w = ld.container_pts(path, 1.0, 2.0, 30.0)          # one episode's window of a shared file
            self.assertEqual(len(w), 28)                        # frames 30-59 minus the two lost


class TestThumb(unittest.TestCase):
    def test_constant_stays_constant(self):
        t = ld.thumb(np.full((360, 640), 77, np.uint8))
        self.assertEqual(t.shape, (ld.THUMB_H, ld.THUMB_W))
        self.assertEqual(t.dtype, np.float32)
        self.assertTrue(np.all(t == 77))

    def test_integer_ratio_is_block_mean(self):
        g = np.random.default_rng(0).integers(0, 256, (480, 640)).astype(np.uint8)
        want = g.reshape(48, 10, 64, 10).mean(axis=(1, 3))
        np.testing.assert_allclose(ld.thumb(g), want, atol=1e-4)

    def test_fractional_ratio_keeps_mean(self):
        g = np.random.default_rng(1).integers(0, 256, (360, 640)).astype(np.uint8)
        self.assertAlmostEqual(float(ld.thumb(g).mean()), float(g.mean()), places=3)

    def test_matches_weight_matrix(self):
        """Odd sizes, shared boundary rows, fewer rows than cells: same as dense weights."""
        def weights(n, m):
            e = np.linspace(0, n, m + 1)
            w = np.zeros((m, n))
            for i in range(m):
                for j in range(int(e[i]), int(np.ceil(e[i + 1]))):
                    w[i, j] = min(e[i + 1], j + 1) - max(e[i], j)
            return w / w.sum(1, keepdims=True)
        rng = np.random.default_rng(2)
        for shape in [(1080, 1920), (400, 640), (37, 101), (1, 1), (1000, 3)]:
            g = rng.integers(0, 256, shape).astype(np.uint8)
            want = weights(shape[0], ld.THUMB_H) @ g.astype(np.float64) @ weights(shape[1], ld.THUMB_W).T
            np.testing.assert_allclose(ld.thumb(g), want, atol=1e-4, err_msg=str(shape))


if __name__ == "__main__":
    unittest.main()
