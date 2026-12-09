"""Synthetic regression fixtures for the legacy weapon data tools."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.data_preparation import prepare_weapon_dataset as prep
from scripts.evaluation import slice_eval


def sample(path: Path, *, negative: bool = False) -> dict:
    return {
        "image_path": path,
        "label_path": path.with_suffix(".txt"),
        "target_class": -1 if negative else 1,
        "is_negative": negative,
        "source": "fixture",
    }


class PreparationSafeguardsTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_originals_are_partitioned_before_training_only_augmentation(self) -> None:
        rows = [sample(self.root / f"{i}.jpg") for i in range(10)]
        # A repeated reference to an original must follow its partition.
        rows.append(sample(self.root / "nested" / ".." / "0.jpg"))
        written: list[tuple[Path, str, bool]] = []

        def capture_write(row: dict, image: Path, label: Path) -> bool:
            written.append((
                row["image_path"].resolve(), image.parent.name, row.get("is_augmented", False),
            ))
            return True

        with (
            patch.object(prep, "CURATED_DIR", self.root / "output"),
            patch.object(prep, "process_and_copy_sample", side_effect=capture_write),
        ):
            stats = prep.split_and_write_dataset(rows, target_total_knives=25)

        originals: dict[Path, set[str]] = {}
        for path, split, augmented in written:
            if not augmented:
                originals.setdefault(path, set()).add(split)
        self.assertEqual(len(originals), 10)
        self.assertTrue(all(len(splits) == 1 for splits in originals.values()))
        self.assertEqual({split for splits in originals.values() for split in splits},
                         {"train", "val", "test"})
        augmentations = [(path, split) for path, split, augmented in written if augmented]
        self.assertEqual(len(augmentations), 14)
        for path, split in augmentations:
            self.assertEqual(split, "train")
            self.assertEqual(originals[path], {"train"})
        self.assertEqual(sum(counts["Knife"] for counts in stats.values()), 25)

    def test_source_b_blank_labels_are_negative_and_missing_labels_are_reported(self) -> None:
        root = self.root / "source_B" / "train"
        images = root / "images"
        labels = root / "labels"
        images.mkdir(parents=True)
        labels.mkdir()
        for name in ("explicit", "neg_missing", "neg_conflict", "positive"):
            (images / f"{name}.jpg").touch()
        (labels / "explicit.txt").write_text(" \n", encoding="utf-8")
        for name in ("neg_conflict", "positive"):
            (labels / f"{name}.txt").write_text("0 .5 .5 .2 .2\n", encoding="utf-8")

        with (
            patch.object(prep, "RAW_DIR", self.root),
            patch.object(prep, "log_quarantine") as quarantine,
        ):
            positives, negatives = prep.collect_source_b_samples()

        self.assertEqual([row["image_path"].stem for row in negatives], ["explicit"])
        self.assertEqual([row["image_path"].stem for row in positives], ["positive"])
        quarantine.assert_any_call(labels / "neg_missing.txt", "Missing label file")
        quarantine.assert_any_call(labels / "neg_conflict.txt", "Background filename has non-empty labels")

    def test_preparation_does_not_write_partial_gt_or_invent_negatives(self) -> None:
        image = self.root / "fixture.jpg"
        image.write_bytes(b"synthetic")
        label = image.with_suffix(".txt")
        out_image = self.root / "output.jpg"
        out_label = self.root / "output.txt"
        row = sample(image)
        with (
            patch.object(prep, "validate_image", return_value=(64, 48)),
            patch.object(prep, "log_quarantine") as quarantine,
        ):
            self.assertFalse(prep.process_and_copy_sample(sample(image, negative=True), out_image, out_label))
            quarantine.assert_called_with(label, "Missing label file")
            for invalid in ("0 nan .5 .2 .2", "0 .5 inf .2 .2", "0 1.01 .5 .2 .2", "0 .5 .5 0 .2"):
                with self.subTest(invalid=invalid):
                    label.write_text(f"0 .5 .5 .2 .2\n{invalid}\n", encoding="utf-8")
                    self.assertFalse(prep.process_and_copy_sample(row, out_image, out_label))
                    quarantine.assert_called_with(label, "Malformed bounding box on line 2")
                    self.assertFalse(out_label.exists())
                    self.assertFalse(out_image.exists())
            label.write_text("", encoding="utf-8")
            self.assertTrue(prep.process_and_copy_sample(sample(image, negative=True), out_image, out_label))
            self.assertEqual(out_label.read_bytes(), b"")


class SliceGroundTruthTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_gt_statuses_and_field_validation(self) -> None:
        label = self.root / "fixture.txt"
        self.assertEqual(slice_eval.read_gt(label, 64, 48).status, "missing")
        label.write_bytes(b"\xff")
        self.assertEqual(slice_eval.read_gt(label, 64, 48).status, "unreadable")
        label.write_text(" \n\t", encoding="utf-8")
        self.assertEqual(slice_eval.read_gt(label, 64, 48).status, "negative")
        for invalid in (
            "0 nan .5 .2 .2", "0 .5 .5 inf .2", "0 .5 .5 .2",
            "0 .5 .5 .2 .2 extra", "2 .5 .5 .2 .2", "0 .5 .5 0 .2",
            "0 .02 .5 .2 .2", "0 -.02 .5 .2 .2", "0 .5 .99 .2 .2",
        ):
            with self.subTest(invalid=invalid):
                label.write_text(f"1 .5 .5 .2 .2\n{invalid}\n", encoding="utf-8")
                gt = slice_eval.read_gt(label, 64, 48)
                self.assertEqual(gt.status, "malformed")
                self.assertEqual(gt.boxes, [])
                self.assertIn("line 2", gt.issues[0])
        label.write_text("1 .050000 .5 .100001 .2\n", encoding="utf-8")
        gt = slice_eval.read_gt(label, 64, 48)
        self.assertEqual(gt.status, "positive")
        self.assertEqual(gt.boxes[0].x1, 0)

    def test_slice_cli_reports_gt_failures_and_only_scores_valid_images(self) -> None:
        images, labels = self.root / "images", self.root / "labels"
        images.mkdir()
        labels.mkdir()
        for name in ("blank", "positive", "missing", "malformed", "unreadable"):
            (images / f"{name}.jpg").touch()
        (labels / "blank.txt").touch()
        (labels / "positive.txt").write_text("1 .5 .5 .2 .2\n", encoding="utf-8")
        (labels / "malformed.txt").write_text("0 .5 .5 nan .2\n", encoding="utf-8")
        (labels / "unreadable.txt").write_bytes(b"\xff")
        out = self.root / "results.json"
        model = Mock()
        model.predict.return_value = [SimpleNamespace(boxes=[])]
        cv2 = SimpleNamespace(IMREAD_GRAYSCALE=0, imread=lambda *_: SimpleNamespace(shape=(48, 64)))
        argv = ["slice_eval.py", "--images", str(images), "--labels", str(labels),
                "--weights", "fixture.pt", "--out", str(out)]
        stderr = io.StringIO()
        with (
            patch.dict(sys.modules, {"cv2": cv2, "ultralytics": SimpleNamespace(YOLO=Mock(return_value=model))}),
            patch.object(slice_eval, "tag_image", return_value=("medium", "sharp")),
            patch.object(sys, "argv", argv),
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            self.assertEqual(slice_eval.main(), 0)

        result = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(result["n_images"], 2)
        self.assertEqual(result["n_images_no_gt"], 1)
        self.assertEqual(result["n_gt"], 1)
        self.assertEqual(result["ground_truth_issue_counts"], {"missing": 1, "unreadable": 1, "malformed": 1})
        self.assertEqual(result["skipped_label_lines"], 1)
        self.assertEqual(
            {row["file"]: row["gt_status"] for row in result["images"]},
            {"blank.jpg": "negative", "positive.jpg": "positive"},
        )
        self.assertEqual(
            {Path(call.kwargs["source"]).name for call in model.predict.call_args_list},
            {"blank.jpg", "positive.jpg"},
        )
        self.assertIn("line 1: non-finite coordinate", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
