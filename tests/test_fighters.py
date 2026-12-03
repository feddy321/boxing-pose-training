import numpy as np

from boxing_pose.fighters import FighterFrame, assign_fighters, prepare_fighter_frame


def frame(*detections):
    points = np.empty((len(detections), 17, 2), dtype=np.float32)
    scores = np.empty((len(detections), 17), dtype=np.float32)
    boxes = np.empty((len(detections), 4), dtype=np.float32)
    costs = np.empty((2, len(detections)), dtype=np.float32)
    for index, (x, appearance, score) in enumerate(detections):
        points[index] = (x, 30)
        points[index, [5, 6, 11, 12]] = (
            (x - 8, 30), (x + 8, 30), (x - 7, 60), (x + 7, 60),
        )
        scores[index] = score
        boxes[index] = (x - 20, 8, x + 20, 110)
        costs[:, index] = appearance
    return FighterFrame(points, scores, boxes, costs)


def fighter_a(x, score=1.0):
    return (x, (0.05, 0.75), score)


def fighter_b(x, score=1.0):
    return (x, (0.75, 0.05), score)


def test_reacquires_persistent_ids_after_long_occlusion_and_reversed_order():
    initial = frame(fighter_a(100), fighter_b(200))
    reappeared = frame(fighter_b(95), fighter_a(210))
    frames = [initial, *[frame() for _ in range(45)], reappeared]

    observations = assign_fighters(frames, {0: (0, 1)}, fps=30)

    assert len(observations) == len(frames)
    assert all(observation == {} for observation in observations[1:-1])
    assert set(observations[-1]) == {0, 1}
    np.testing.assert_array_equal(observations[-1][0][0], reappeared.keypoints[1])
    np.testing.assert_array_equal(observations[-1][1][0], reappeared.keypoints[0])


def test_lone_ambiguous_detection_is_withheld_between_trusted_observations():
    frames = [
        frame(fighter_a(100), fighter_b(135)),
        frame((117, (0.25, 0.25), 1.0)),
        frame(fighter_b(100), fighter_a(135)),
    ]

    observations = assign_fighters(frames, {0: (0, 1)}, fps=30)

    assert observations[1] == {}
    assert set(observations[0]) == set(observations[2]) == {0, 1}


def test_overlapping_ambiguous_detections_are_withheld():
    frames = [
        frame(fighter_a(100), fighter_b(135)),
        frame((116, (0.25, 0.25), 1.0), (119, (0.25, 0.25), 1.0)),
        frame(fighter_b(100), fighter_a(135)),
    ]

    observations = assign_fighters(frames, {0: (0, 1)}, fps=30)

    assert observations[1] == {}
    assert set(observations[0]) == set(observations[2]) == {0, 1}


def test_short_gap_uses_observed_poses_between_trusted_frames():
    middle = frame((105, (0.25, 0.25), 1.0), (195, (0.25, 0.25), 1.0))
    middle.keypoints[:, 9, 1] += 7  # Motion inside the boxes is not interpolated.
    frames = [
        frame(fighter_a(100), fighter_b(200)),
        middle,
        frame(fighter_a(110), fighter_b(190)),
    ]

    observations = assign_fighters(frames, {0: (0, 1)}, fps=30)

    np.testing.assert_array_equal(observations[1][0][0], middle.keypoints[0])
    np.testing.assert_array_equal(observations[1][1][0], middle.keypoints[1])


def test_pose_below_confidence_threshold_stays_missing():
    frames = [
        frame(fighter_a(100), fighter_b(200)),
        frame(fighter_a(105, score=0.1), fighter_b(195)),
        frame(fighter_a(110), fighter_b(190)),
    ]

    observations = assign_fighters(frames, {0: (0, 1)}, fps=30)

    assert set(observations[1]) == {1}


def test_trusted_appearance_assigns_identity_before_the_first_reference():
    before = frame(fighter_b(200), fighter_a(100))
    reference = frame(fighter_a(105), fighter_b(195))

    observations = assign_fighters([before, reference], {1: (0, 1)}, fps=30)

    np.testing.assert_array_equal(observations[0][0][0], before.keypoints[1])
    np.testing.assert_array_equal(observations[0][1][0], before.keypoints[0])


def test_ring_filter_needs_two_confident_ankles_outside_the_ring():
    image = np.zeros((200, 320, 3), dtype=np.uint8)
    detections = frame(fighter_a(100), fighter_b(200), fighter_b(260))
    detections.keypoints[:, 15:17] = (
        ((88, 105), (112, 105)),
        ((190, 50), (210, 50)),
        ((248, 50), (272, 50)),
    )
    detections.scores[2, 15] = 0.1
    ring = np.array([(20, 80), (300, 80), (300, 180), (20, 180)], dtype=np.float32)

    prepared = prepare_fighter_frame(
        image, detections.keypoints, detections.scores, detections.boxes, ([], []), ring
    )

    np.testing.assert_array_equal(prepared.allowed, [True, False, True])


def test_appearance_match_excludes_a_much_smaller_spectator():
    reference = frame(fighter_a(100), fighter_b(200))
    observed = frame((105, (0.16, 0.75), 1.0), fighter_b(195), (108, (0.01, 0.75), 1.0))
    observed.boxes[2] = (100, 48, 116, 70)

    result = assign_fighters([reference, observed], {0: (0, 1)}, fps=30)

    np.testing.assert_array_equal(result[1][0][0], observed.keypoints[0])


def test_bridge_excludes_spectator_at_expected_center_with_much_smaller_box():
    middle = frame((105, (np.inf, np.inf), 1.0), fighter_b(195))
    middle.boxes[0] = (96, 48, 114, 70)
    frames = [
        frame(fighter_a(100), fighter_b(200)),
        middle,
        frame(fighter_a(110), fighter_b(190)),
    ]

    result = assign_fighters(frames, {0: (0, 1)}, fps=30)

    assert set(result[1]) == {1}
