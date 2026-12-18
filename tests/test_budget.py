"""Regression tests for label budgets and paired supervision."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from nuctaper import __main__ as cli
from nuctaper.data import BUDGETS, split
from nuctaper.training import train, training_batches
from scripts.aggregate import summarize

ROOT = Path(__file__).resolve().parents[1]


class BudgetTests(unittest.TestCase):
    def test_nested_folds_and_paired_order(self):
        for f, size in enumerate([2656, 2523, 2722], 1):
            path = ROOT / "configs" / f"fold{f}.json"
            prev = set()
            for pct in BUDGETS:
                cfg, lab, unlab, test = split(path, pct)
                self.assertEqual(len(lab), round(size * pct / 100))
                self.assertLess(prev, set(lab))
                self.assertFalse(set(lab + unlab) & set(test))
                prev = set(lab)
            streams = []
            for pct in BUDGETS:
                cfg, lab, unlab, _ = split(path, pct)
                for core in ["on", "off"]:
                    a, pool, pair = cli.training_plan(cfg, lab, unlab, pct, "paired", core)
                    rng = np.random.default_rng(42)
                    truth = set(lab)
                    stream = []
                    labels = []
                    for batch, n, ix in training_batches(lab, pool, rng, 4, pair):
                        self.assertEqual(set(batch[:n]), truth.intersection(batch))
                        self.assertEqual(len(set(batch)), 4)
                        stream.extend(batch)
                        labels.extend(batch[:n])
                        if pool:
                            self.assertEqual([pool[i] for i in ix], batch[-len(ix):])
                    self.assertEqual(set(labels), set(lab))
                    self.assertEqual(set(stream), set(lab + unlab))
                    self.assertEqual(len(a), round(size * BUDGETS[0] / 100))
                    streams.append(stream)
            self.assertTrue(all(s == streams[0] for s in streams))

    def test_shared_cache_must_match_teacher_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            info = dict(epochs=100, encoder_sha256="abc", root="data", protocol="paired",
                        budget=BUDGETS[0], sampler="anchor_pool", core=True, config=dict(train_fold=1, labeled_ids=[3, 4]))
            (folder / "run.json").write_text(json.dumps(info), encoding="utf8")
            np.save(folder / "pseudo_core.npy", np.ones((2, 256, 256), dtype=np.uint8))
            record = dict(info, budget=BUDGETS[-1], config=dict(train_fold=1, labeled_ids=[1, 2, 3, 4]))
            core, digest = cli.shared_cores(folder, record, [3, 4], [1, 2])
            self.assertEqual(len(digest), 64)
            self.assertEqual(int(core.sum()), 2 * 256 * 256)
            del core
            with self.assertRaises(ValueError):
                cli.shared_cores(folder, record, [1, 2], [3, 4])

    def test_full_cli_skips_teacher_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "encoder.pth"
            ck.touch()
            run = Path(tmp) / "run"
            argv = [
                "nuctaper", "train", "--config", str(ROOT / "configs/fold1.json"),
                "--data", tmp, "--out", str(run), "--budget", str(BUDGETS[-1]), "--dino", str(ck),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.is_bf16_supported", return_value=True),
                patch("nuctaper.model.NucTaper"),
                patch("nuctaper.training.set_seed"),
                patch("nuctaper.training.load_dino"),
                patch("nuctaper.training.pseudo_cache") as cache,
                patch("nuctaper.training.train") as training,
            ):
                cli.main()
                training.assert_called_once()
                cache.assert_not_called()
                self.assertIsNone(training.call_args.kwargs["pseudo"])
                self.assertTrue(training.call_args.kwargs["student"])
                meta = json.loads((run / "run.json").read_text())
                self.assertEqual(meta["teacher_tiles"], 0)
                self.assertEqual(meta["student_steps_per_epoch"], 1328)

    def test_auxiliary_loss_uses_only_the_complement(self):
        class Data:
            def read_image(self, i):
                return np.zeros((8, 8, 3), dtype=np.uint8)

            def read_target(self, i):
                a = np.zeros((8, 8), dtype=np.int32)
                return a, a, a == 0, {}

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(4))

            def forward(self, x):
                fg = self.bias[:, None, None, None].expand(-1, 1, 8, 8)
                y = torch.cat((torch.zeros_like(fg), fg), 1)
                return dict(nuclei_binary_map=y, hv_map=y, nuclei_type_map=y)

        with tempfile.TemporaryDirectory() as tmp:
            model = Tiny()
            pool = [1, 2, 3]
            train(
                model, Data(), [0, 1, 2, 3], Path(tmp), "test", 42, 2, "cpu",
                pseudo=(pool, np.ones((3, 8, 8), dtype=np.uint8)),
                paired=([0], pool, np.arange(1, 4)), student=True,
            )
            self.assertTrue(torch.all(model.bias.grad[1:] < model.bias.grad[0]))

    def test_reject_mixed_experiments(self):
        for key in ["budget", "protocol", "core"]:
            rows = [dict(test_fold=f, mode="system", tiles=n)
                    for f, n in enumerate([2656, 2523, 2722], 1)]
            rows[-1][key] = 100
            with self.assertRaisesRegex(ValueError, key):
                summarize(rows)
