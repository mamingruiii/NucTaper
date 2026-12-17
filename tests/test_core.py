import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from nuctaper.data import convert_mask, split
from nuctaper.geometry import decode_open3
from nuctaper.readout import FastReadout, instance_core_mask, orbit, commit
from nuctaper.scr import Refine, features, surface
from nuctaper.model import NucTaper
from nuctaper.pipeline import evaluate

ROOT = Path(__file__).resolve().parents[1]


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_partitions(self):
        seen = set()
        for i, n in enumerate([133, 126, 136], 1):
            _, a, b, c = split(ROOT / "configs" / f"fold{i}.json")
            self.assertEqual(len(a), n)
            self.assertFalse(set(a) & set(b))
            self.assertFalse(seen & set(c))
            seen.update(c)
        self.assertEqual(len(seen), 7901)

    def test_instance_identity(self):
        x = np.zeros((256, 256, 6), int)
        x[:5, :5, 0] = 1
        x[80, 80, 2] = 1
        inst, typ = convert_mask(x)
        self.assertEqual(int(inst.max()), 2)
        self.assertEqual(typ[80, 80], 2)
        self.assertEqual(instance_core_mask(inst).sum(), 10)
        self.assertFalse(
            decode_open3(np.full((256, 256), -5.0), np.zeros((2, 256, 256))).any()
        )

    def test_reject_split(self):
        mask = np.zeros((20, 20), np.int32)
        mask[5:8, 5:12] = 1
        drop = np.array([[0, i, 8, 1, -1] for i in range(5, 8)])
        np.testing.assert_array_equal(commit(mask, drop, np.empty((0, 5), int)), mask)

    def test_orbit(self):
        rgb = torch.rand(2, 3, 32, 32)
        self.assertEqual(orbit(rgb).shape, (2, 108))
        for i in range(4):
            torch.testing.assert_close(orbit(rgb), orbit(rgb.flip(2).rot90(i, [2, 3])))

    def test_profile(self):
        rgb = torch.rand(2, 3, 48, 48)
        mask = torch.zeros(2, 48, 48)
        mask[:, 17:31, 17:31] = 1
        center = torch.zeros(2, 2)
        r, _ = surface(mask, center)
        x = features(rgb, center, r)
        net = Refine()
        self.assertEqual(x.shape, (2, 24, 41))
        self.assertEqual(sum(p.numel() for p in net.parameters()), 721)
        self.assertTrue(torch.isfinite(net(x)).all())

    def test_shared_network(self):
        net = NucTaper().eval()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 33161010)
        with torch.no_grad():
            z = net(torch.zeros(1, 3, 256, 256), True, True)
        self.assertEqual(z["features"].shape, (1, 64, 256, 256))
        self.assertEqual(z["tokens"].shape, (1, 384, 16, 16))
        self.assertEqual(z["nuclei_type_map"].shape, (1, 6, 256, 256))

    def test_fixed_count(self):
        model = Refine()

        def head(d, n):
            return dict(
                mu=torch.zeros(d),
                sd=torch.ones(d),
                W=torch.randn(n, d) * 0.01,
                b=torch.zeros(n),
            )

        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "fit.pth"
            torch.save(
                dict(
                    scr=model.state_dict(),
                    heads={"dense": head(448, 1), "orbit": head(492, 5)},
                    ratio=0.7,
                    limit=120,
                ),
                file,
            )
            read = FastReadout(file, device="cpu")
        m = np.zeros((256, 256), np.int32)
        m[0:7, 0:7] = 2
        m[31:41, 48:58] = 7
        img = np.zeros((256, 256, 3), np.uint8)
        features = (torch.rand(64, 256, 256), torch.rand(384, 16, 16))
        counts = []
        for mode in ("system", "system_scr"):
            (mask, labels), (empty, types) = read.batch(
                [img, img], [m, m * 0], [features] * 2, mode
            )
            self.assertFalse(empty.any() or types)
            self.assertEqual(set(labels), set(np.unique(mask)) - {0})
            counts.append(labels)
        self.assertEqual(counts[0], counts[1])

    def test_type_and_geometry(self):
        mask = np.zeros((256, 256), np.int32)
        mask[:9, :9] = 4

        class Data:
            def read_image(self, i):
                return None

            def read_target(self, i):
                return mask, (mask > 0).astype(int), np.ones_like(mask, bool), {}

        out = evaluate(lambda imgs, mode: [(mask, {4: 2})], Data(), [0])
        self.assertEqual(out["bPQ"], 1)
        self.assertEqual(out["mPQ"], 0)
        self.assertEqual(out["geomTP"], 1)

    def test_taper(self):
        from types import SimpleNamespace

        area = torch.zeros(3, 7)
        area[:, 6] = torch.tensor([50, 100, 200])
        raw = torch.ones(3, 24)
        out = FastReadout.calibrate(SimpleNamespace(reference=100), raw, None, area)
        torch.testing.assert_close(out[:, 0], torch.tensor([1.275, 1.0, 1.0]))

    def test_pure_background(self):
        empty = np.zeros((256, 256), np.int32)
        from nuctaper.metrics import match

        _, labels, iou, truth, _ = match(empty, empty, empty == 0, empty, 5)
        self.assertEqual((len(labels), len(iou), truth.sum()), (0, 0, 0))

    def test_bad_mask(self):
        with self.assertRaises(ValueError):
            convert_mask(np.zeros((256, 256), np.uint8))

    def test_report(self):
        import csv

        with (ROOT / "results/accuracy.csv").open(encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["method"] == "system_scr"]
        folds = [r for r in rows if r["fold"] != "all"]
        total = next(r for r in rows if r["fold"] == "all")
        self.assertEqual(len(folds), 3)
        for k in ["TP", "FP", "FN", "tiles"]:
            self.assertEqual(int(total[k]), sum(int(r[k]) for r in folds))
        for k in ["mPQ", "bPQ"]:
            self.assertAlmostEqual(
                float(total[k]), np.mean([float(r[k]) for r in folds])
            )


if __name__ == "__main__":
    unittest.main()
