"""Numerical, causality and leakage checks; these do not measure boxing accuracy."""

from __future__ import annotations

import contextlib
import csv
import io
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import torch

from boxing_pose.dataset import Annotation, ContactDataset, read_annotations, split_annotations
from boxing_pose.features import FEATURE_DIM, FEATURE_VERSION, load_pose_archive, sample_window
from boxing_pose.model import ContactTCN, load_contact_model
from boxing_pose.labels import LABEL_NAMES, TASK_VERSION
from boxing_pose.train import multiclass_metrics, main as train_main


def synthetic_archive(offset: float = 0.0) -> dict[str, np.ndarray]:
    points = np.array([
        [110, 70], [104, 65], [116, 65], [98, 70], [122, 70],
        [90, 110], [130, 110], [80, 145], [140, 145],
        [70, 175], [150, 175], [95, 200], [125, 200],
        [95, 250], [125, 250], [95, 300], [125, 300],
    ], dtype=np.float32)
    keypoints = np.broadcast_to(points, (100, 2, 17, 2)).copy()
    keypoints[:, 1, :, 0] += 200 + offset
    keypoints[:, 0, 10, 0] += np.sin(np.arange(100) / 8) * 25
    return {
        "keypoints": keypoints,
        "scores": np.ones((100, 2, 17), dtype=np.float32),
        "timestamps": np.arange(100, dtype=np.float64) / 30,
        "track_ids": np.array([12, 45], dtype=np.int64),
        "fps": np.array(30.0),
        "frame_size": np.array([640, 480]),
        "schema_version": np.array(1),
    }


class FeatureTests(unittest.TestCase):
    def test_feature_shape_and_translation_scale_invariance(self):
        archive = synthetic_archive()
        expected = sample_window(archive, 12, 45, 2.0)
        self.assertEqual(expected.shape, (32, FEATURE_DIM))
        self.assertEqual(expected.dtype, np.float32)
        self.assertTrue(np.isfinite(expected).all())
        transformed = dict(archive)
        transformed["keypoints"] = archive["keypoints"] * 2 + np.array([300, 80], np.float32)
        np.testing.assert_allclose(expected, sample_window(transformed, 12, 45, 2.0), atol=4e-5)

    def test_face_coordinates_and_wrist_target_geometry(self):
        archive = synthetic_archive()
        features = sample_window(archive, 12, 45, 2.0)
        self.assertEqual(features.shape, (32, 228))
        coordinates = features[:, :52].reshape(32, 2, 13, 2)
        offsets = features[:, 156:192].reshape(32, 2, 9, 2)
        distances = features[:, 192:210].reshape(32, 2, 9)
        # Both boxers have 40-pixel shoulder widths; the defender's shoulder
        # center is (310, 110). Eyes/ears must not become normalization anchors.
        for person in range(2):
            for joint in (0, 1, 2, 3, 4):
                expected = (archive["keypoints"][60, person, joint] - [310, 110]) / 40
                np.testing.assert_allclose(coordinates[-1, person, joint], expected, atol=1e-6)
        # Check both wrists against every face point, including the moving
        # right wrist, so stale indices cannot silently select elbows/eyes.
        for wrist_slot, wrist_joint in enumerate((9, 10)):
            for target_joint in (0, 1, 2, 3, 4):
                expected = (
                    archive["keypoints"][60, 0, wrist_joint]
                    - archive["keypoints"][60, 1, target_joint]
                ) / 40
                np.testing.assert_allclose(offsets[-1, wrist_slot, target_joint], expected, atol=1e-6)
                self.assertAlmostEqual(
                    float(distances[-1, wrist_slot, target_joint]), float(np.linalg.norm(expected)), places=5
                )

    def test_hidden_face_does_not_invalidate_window_or_create_geometry(self):
        archive = synthetic_archive()
        archive["scores"][:, :, :5] = 0
        archive["keypoints"][:, :, :5] = 100000
        features = sample_window(archive, 12, 45, 2.0)
        coordinates = features[:, :52].reshape(32, 2, 13, 2)
        confidence = features[:, 52:78].reshape(32, 2, 13)
        visibility = features[:, 78:104].reshape(32, 2, 13)
        velocity = features[:, 104:156].reshape(32, 2, 13, 2)
        for values in (coordinates, confidence, visibility, velocity):
            np.testing.assert_array_equal(values[:, :, :5], 0)
        np.testing.assert_array_equal(features[:, 156:192].reshape(32, 2, 9, 2)[:, :, :5], 0)
        np.testing.assert_array_equal(features[:, 192:210].reshape(32, 2, 9)[:, :, :5], 0)
        np.testing.assert_array_equal(features[:, 210:228].reshape(32, 2, 9)[:, :, :5], 0)

    def test_sampling_never_uses_future_frames(self):
        archive = synthetic_archive()
        end = 1.991  # nearest overall frame would be later than this decision
        expected = sample_window(archive, 12, 45, end)
        archive["keypoints"][archive["timestamps"] > end] += 10000
        np.testing.assert_array_equal(expected, sample_window(archive, 12, 45, end))

    def test_unknown_and_missing_evidence_are_not_negative_samples(self):
        archive = synthetic_archive()
        with self.assertRaisesRegex(ValueError, "Piste inconnue"):
            sample_window(archive, 99, 45, 2.0)
        with self.assertRaisesRegex(ValueError, "dépasse"):
            sample_window(archive, 12, 45, 0.1)
        archive["scores"][60, 0, 5:11] = 0
        with self.assertRaisesRegex(ValueError, "Observations insuffisantes"):
            sample_window(archive, 12, 45, 2.0)

    def test_masks_zero_missing_joint_features(self):
        archive = synthetic_archive()
        archive["scores"][:, 0, 0] = 0
        archive["keypoints"][:, 0, 0] = 100000
        features = sample_window(archive, 12, 45, 2.0)
        np.testing.assert_array_equal(features[:, :2], 0)
        np.testing.assert_array_equal(features[:, 52], 0)
        np.testing.assert_array_equal(features[:, 78], 0)

    def test_sparse_timestamps_and_repeated_ids_are_rejected(self):
        archive = synthetic_archive()
        archive["timestamps"] *= 10
        with self.assertRaisesRegex(ValueError, "espacés|distinctes"):
            sample_window(archive, 12, 45, 2.0)
        archive = synthetic_archive()
        archive["track_ids"][:] = 12
        with self.assertRaisesRegex(ValueError, "uniques"):
            sample_window(archive, 12, 45, 2.0)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_temporal_layers_are_causal(self):
        torch.manual_seed(7)
        model = ContactTCN(hidden_dim=8, dropout=0).eval()
        inputs = torch.randn(2, 32, FEATURE_DIM)
        with torch.inference_mode():
            expected = model.sequence_logits(inputs)
            modified = inputs.clone()
            modified[:, 16:] += 100
            actual = model.sequence_logits(modified)
            self.assertEqual(tuple(model(inputs).shape), (2, 4))
            self.assertEqual(tuple(expected.shape), (2, 32, 4))
        torch.testing.assert_close(expected[:, :16], actual[:, :16])
        self.assertFalse(torch.allclose(expected[:, -1], actual[:, -1]))

    def test_checkpoint_round_trip_and_version_rejection(self):
        config = {"input_dim": FEATURE_DIM, "hidden_dim": 8, "dropout": 0.1}
        model = ContactTCN(**config).eval()
        checkpoint = {
            "state_dict": model.state_dict(), "model_config": config,
            "feature_version": FEATURE_VERSION, "window_size": 32,
            "sample_fps": 30.0, "threshold": 0.6,
            "task_version": TASK_VERSION, "label_names": list(LABEL_NAMES),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.pt"
            torch.save(checkpoint, path)
            restored, metadata = load_contact_model(path)
            inputs = torch.randn(1, 32, FEATURE_DIM)
            with torch.inference_mode():
                torch.testing.assert_close(model(inputs), restored(inputs))
            self.assertEqual(metadata["threshold"], 0.6)
            checkpoint.pop("task_version")
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "réentraîner"):
                load_contact_model(path)
            checkpoint["task_version"] = TASK_VERSION
            checkpoint["label_names"] = ["aucun", "corps", "tete", "garde"]
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                load_contact_model(path)
            checkpoint["label_names"] = list(LABEL_NAMES)
            checkpoint["feature_version"] = "upperbody-pair-v1"
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                load_contact_model(path)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.train_path = self.root / "train.npz"
        self.val_path = self.root / "val.npz"
        np.savez_compressed(self.train_path, **synthetic_archive())
        np.savez_compressed(self.val_path, **synthetic_archive(offset=20))

    def tearDown(self):
        self.directory.cleanup()

    def rows(self):
        return [
            Annotation(path, group, 12, 45, time_s, label)
            for path, group in ((self.train_path, "session_a"), (self.val_path, "session_b"))
            for time_s, label in ((1.5, 0), (2.0, 1), (2.5, 2), (3.0, 3))
        ]

    def write_csv(self):
        path = self.root / "annotations.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["poses_path", "group", "attacker_id", "defender_id", "time_s", "label"])
            for row in self.rows():
                writer.writerow([row.poses_path.name, row.group, row.attacker_id, row.defender_id,
                                 row.time_s, LABEL_NAMES[row.label]])
        return path

    def test_relative_csv_paths_and_dataset(self):
        rows = read_annotations(self.write_csv())
        train, validation = split_annotations(rows, ["session_b"])
        self.assertEqual(len(train), 4)
        self.assertEqual(len(validation), 4)
        dataset = ContactDataset(train)
        features, label = dataset[0]
        self.assertEqual(tuple(features.shape), (32, FEATURE_DIM))
        self.assertEqual(label.item(), 0)
        self.assertEqual(dataset.labels.dtype, torch.long)
        self.assertEqual(dataset.labels.tolist(), [0, 1, 2, 3])
        self.assertEqual(load_pose_archive(self.train_path)["track_ids"].tolist(), [12, 45])

    def test_same_archive_cannot_leak_across_groups(self):
        rows = self.rows()
        rows[4:] = [Annotation(self.train_path, row.group, 12, 45, row.time_s, row.label) for row in rows[4:]]
        with self.assertRaisesRegex(ValueError, "Fuite"):
            split_annotations(rows, ["session_b"])

    def test_copied_archives_cannot_leak_across_groups(self):
        shutil.copyfile(self.train_path, self.val_path)
        with self.assertRaisesRegex(ValueError, "copies"):
            split_annotations(self.rows(), ["session_b"])

    def test_each_split_needs_all_outcomes(self):
        with self.assertRaisesRegex(ValueError, "quatre catégories.*aucun"):
            split_annotations(self.rows()[1:], ["session_b"])
        rows = [row for row in self.rows() if row.label != 3]
        with self.assertRaisesRegex(ValueError, "manquantes : garde"):
            split_annotations(rows, ["session_b"])

    def test_binary_csv_is_rejected_instead_of_reinterpreted(self):
        path = self.write_csv()
        path.write_text(path.read_text().replace(",tete", ",1"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "anciennes annotations 0/1"):
            read_annotations(path)

    def test_tiny_training_run_saves_a_loadable_checkpoint(self):
        torch.set_num_threads(1)
        checkpoint_path = self.root / "trained.pt"
        with contextlib.redirect_stdout(io.StringIO()):
            train_main([
                "--annotations", str(self.write_csv()), "--val-groups", "session_b",
                "--output", str(checkpoint_path), "--epochs", "2", "--batch-size", "2", "--hidden-dim", "8",
            ])
        model, metadata = load_contact_model(checkpoint_path)
        self.assertEqual(metadata["training_groups"], ["session_a"])
        self.assertEqual(metadata["validation_groups"], ["session_b"])
        self.assertEqual(metadata["training_samples"], 4)
        self.assertEqual(metadata["label_names"], list(LABEL_NAMES))
        self.assertEqual(metadata["task_version"], TASK_VERSION)
        self.assertIn("macro_f1", metadata["validation_metrics"])
        self.assertEqual(set(metadata["validation_metrics"]["per_class"]), set(LABEL_NAMES))
        with torch.inference_mode():
            output = model(ContactDataset(self.rows()[:4]).features)
        self.assertEqual(tuple(output.shape), (4, 4))
        self.assertTrue(torch.isfinite(output).all())

    def test_metrics_count_wrong_target_and_false_contacts(self):
        probabilities = np.array([
            [.9, .04, .03, .03],  # aucun -> aucun
            [.1, .7, .1, .1],    # tete -> tete
            [.1, .7, .1, .1],    # corps -> tete: wrong target
            [.1, .1, .1, .7],    # garde -> garde
            [.1, .1, .7, .1],    # aucun -> corps: false contact
        ])
        result = multiclass_metrics(probabilities, np.array([0, 1, 2, 3, 0]))
        self.assertEqual(result["accuracy"], 3 / 5)
        self.assertEqual(result["per_class"]["tete"]["precision"], .5)
        self.assertEqual(result["per_class"]["corps"]["fn"], 1)
        self.assertEqual(result["per_class"]["corps"]["fp"], 1)
        self.assertEqual(result["confusion_matrix"][2][1], 1)
        self.assertEqual(result["confusion_matrix"][0][2], 1)


if __name__ == "__main__":
    unittest.main()
