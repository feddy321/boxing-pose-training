import numpy as np
import pytest

from boxing_pose.tracking import PoseTracker


def pose(x=0.0, y=0.0):
    points = np.zeros((17, 2), dtype=float)
    points[:] = (x, y)
    points[5] = (x - 10, y)
    points[6] = (x + 10, y)
    points[11] = (x - 10, y + 30)
    points[12] = (x + 10, y + 30)
    return points


def update(tracker, *poses):
    points = np.stack(poses) if poses else np.empty((0, 17, 2))
    return tracker.update(points, np.ones((len(poses), 17)))


def test_detection_order_does_not_change_identity():
    tracker = PoseTracker()
    first = update(tracker, pose(0), pose(200))
    assert list(first) == [0, 1]
    second = update(tracker, pose(205), pose(5))
    np.testing.assert_allclose(second[0][0], pose(5))
    np.testing.assert_allclose(second[1][0], pose(205))


def test_velocity_keeps_ids_when_people_cross():
    tracker = PoseTracker()
    update(tracker, pose(-45), pose(45))
    update(tracker, pose(-15), pose(15))
    crossing = update(tracker, pose(-15), pose(15))
    np.testing.assert_allclose(crossing[0][0], pose(15))
    np.testing.assert_allclose(crossing[1][0], pose(-15))


def test_missing_poses_are_not_returned_and_reacquire_before_expiry():
    tracker = PoseTracker(max_missing=2)
    update(tracker, pose(0))
    update(tracker, pose(10))
    assert update(tracker) == {}
    assert update(tracker) == {}
    recovered = update(tracker, pose(40))
    assert list(recovered) == [0]


def test_stale_tracks_expire_and_ids_are_not_recycled():
    tracker = PoseTracker(max_missing=1)
    update(tracker, pose())
    update(tracker)
    update(tracker)
    assert list(update(tracker, pose())) == [1]
    update(tracker)
    update(tracker)
    assert list(update(tracker, pose())) == [2]


def test_distant_detection_creates_new_identity():
    tracker = PoseTracker(max_distance=0.5)
    update(tracker, pose(0))
    assert list(update(tracker, pose(500))) == [1]


def test_global_assignment_keeps_both_legal_matches():
    tracker = PoseTracker(max_distance=1.0)
    update(tracker, pose(0), pose(40))
    # The second detection can only match ID 0, although ID 0 is also closer
    # to the first detection. A greedy nearest-first algorithm loses one.
    result = update(tracker, pose(10), pose(-20))
    np.testing.assert_allclose(result[0][0], pose(-20))
    np.testing.assert_allclose(result[1][0], pose(10))


def test_invalid_joints_are_masked_without_modifying_input():
    tracker = PoseTracker()
    points = np.stack([pose(0)])
    scores = np.ones((1, 17))
    points[0, 5] = np.nan
    points[0, 6] = np.inf
    scores[0, 11] = np.nan
    result = tracker.update(points, scores)
    assert np.isnan(points[0, 5]).all()
    assert np.isnan(scores[0, 11])
    assert np.isfinite(result[0][0]).all()
    assert np.isfinite(result[0][1]).all()
    assert (result[0][1][[5, 6, 11]] == 0).all()
    assert list(update(tracker, pose(2))) == [0]


def test_invisible_detections_are_ignored():
    tracker = PoseTracker()
    assert tracker.update(np.stack([pose()]), np.zeros((1, 17))) == {}
    assert tracker.update(np.full((1, 17, 2), np.nan), np.ones((1, 17))) == {}
    assert list(update(tracker, pose())) == [0]


def test_common_joint_fallback_works_without_torso():
    tracker = PoseTracker()
    points = np.stack([pose()])
    points[0, 7] = (-10, 0)
    points[0, 9] = (10, 0)
    scores = np.zeros((1, 17))
    scores[0, [7, 9]] = 1
    tracker.update(points, scores)
    assert list(tracker.update(points + 5, scores)) == [0]


def test_no_common_visible_joints_does_not_match():
    tracker = PoseTracker()
    left = np.zeros((1, 17))
    right = np.zeros((1, 17))
    left[0, [5, 7, 9]] = 1
    right[0, [6, 8, 10]] = 1
    tracker.update(np.stack([pose()]), left)
    assert list(tracker.update(np.stack([pose()]), right)) == [1]


def test_box_keeps_id_when_visible_joints_change_or_disappear():
    tracker = PoseTracker(max_missing=0)
    points = np.stack([pose()])
    boxes = np.array([[-20, -20, 20, 60]])
    left = np.zeros((1, 17))
    right = np.zeros((1, 17))
    left[0, [5, 7, 9]] = 1
    right[0, [6, 8, 10]] = 1

    assert list(tracker.update(points, left, boxes=boxes)) == [0]
    assert list(tracker.update(points, right, boxes=boxes)) == [0]
    assert tracker.update(points, np.zeros_like(left), boxes=boxes) == {}
    assert list(tracker.update(points, left, boxes=boxes)) == [0]


def test_pose_disambiguates_boxes_with_identical_centers():
    tracker = PoseTracker()
    points = np.stack([pose(-10), pose(10)])
    boxes = np.array([[-30, -20, 30, 60], [-28, -18, 28, 58]])
    scores = np.ones((2, 17))

    tracker.update(points, scores, boxes=boxes)
    result = tracker.update(points[::-1], scores, boxes=boxes[::-1])
    np.testing.assert_allclose(result[0][0], points[0])
    np.testing.assert_allclose(result[1][0], points[1])


def test_box_motion_disambiguates_crossing_after_a_pose_dropout():
    tracker = PoseTracker()
    start = np.stack([pose(-45), pose(45)])
    near = np.stack([pose(-15), pose(15)])
    start_boxes = np.array([[-85, -20, -5, 60], [5, -20, 85, 60]])
    near_boxes = start_boxes + [[30, 0, 30, 0], [-30, 0, -30, 0]]
    scores = np.ones((2, 17))

    tracker.update(start, scores, boxes=start_boxes)
    assert tracker.update(near, np.zeros_like(scores), boxes=near_boxes) == {}
    result = tracker.update(near, scores, boxes=near_boxes)
    np.testing.assert_allclose(result[0][0], near[1])
    np.testing.assert_allclose(result[1][0], near[0])


def test_distant_box_cannot_match_by_similar_pose_alone():
    tracker = PoseTracker()
    points = np.stack([pose()])
    scores = np.ones((1, 17))
    boxes = np.array([[-20, -20, 20, 60]])

    tracker.update(points, scores, boxes=boxes)
    shifted = boxes + [100, 0, 100, 0]
    assert list(tracker.update(points, scores, boxes=shifted)) == [1]


def test_boxes_must_align_with_pose_rows():
    tracker = PoseTracker(max_missing=0)
    points = np.stack([pose()])
    scores = np.ones((1, 17))
    boxes = np.array([[-20, -20, 20, 60]])

    tracker.update(points, scores, boxes=boxes)
    with pytest.raises(ValueError, match="one .* box per pose"):
        tracker.update(points, scores, boxes=np.empty((0, 4)))
    assert list(tracker.update(points, scores, boxes=boxes)) == [0]


@pytest.mark.parametrize(
    "points,scores",
    [
        (np.zeros((17, 2)), np.ones(17)),
        (np.zeros((1, 16, 2)), np.ones((1, 16))),
        (np.zeros((1, 17, 2)), np.ones((2, 17))),
        (np.zeros((1, 17, 2)), np.ones(17)),
    ],
)
def test_invalid_shapes_raise_without_aging_tracks(points, scores):
    tracker = PoseTracker(max_missing=0)
    update(tracker, pose())
    with pytest.raises(ValueError):
        tracker.update(points, scores)
    assert list(update(tracker, pose())) == [0]


def test_output_is_independent_of_internal_track_state():
    tracker = PoseTracker()
    first = update(tracker, pose())
    first[0][0][:] = 10000
    first[0][1][:] = 0
    assert list(update(tracker, pose())) == [0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_missing": -1},
        {"max_missing": 1.5},
        {"min_score": -0.1},
        {"min_score": 1.1},
        {"max_distance": 0},
        {"max_distance": float("nan")},
    ],
)
def test_invalid_configuration_raises(kwargs):
    with pytest.raises(ValueError):
        PoseTracker(**kwargs)
