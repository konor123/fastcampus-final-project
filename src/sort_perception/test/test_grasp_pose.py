"""Synthetic table pictures: camera straight above, image x = base -y, image y = base -x."""
import numpy as np
import cv2
import pytest

from sort_perception.core.grasp_pose import plan_grasps, wrap_half_turn

K = np.array([[645.0, 0, 640], [0, 645.0, 400], [0, 0, 1]])
DIST = np.zeros(5)
T = np.eye(4)
T[:3, :3] = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)
T[:3, 3] = [0.40, 0.0, 0.55]


def bottle(u, v, deg, cls="pet", conf=0.9, length=250, width=78):
    """deg = clockwise turn in the picture of a bottle whose cap points down. Returns detection and its cap disc."""
    m = np.zeros((800, 1280), np.uint8)
    a = np.radians(deg)
    ax = np.array([-np.sin(a), np.cos(a)])
    c = np.array([u, v], float)
    box = cv2.boxPoints(((u, v), (width, length), deg)).astype(np.int32)
    cv2.fillConvexPoly(m, box, 1)
    cap = cv2.boxPoints((tuple(c + ax * (length / 2 + 15)), (38, 34), deg)).astype(np.int32)
    cv2.fillConvexPoly(m, cap, 1)
    ys, xs = np.nonzero(m)
    return {"cls_name": cls, "conf": conf, "mask": m, "xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]}, cap


def picture(caps):
    im = np.full((800, 1280, 3), 205, np.uint8)
    for c in caps:
        cv2.fillConvexPoly(im, c, (20, 20, 20))
    return im


def plan(*items):
    return plan_grasps([d for d, _ in items], picture([c for _, c in items]), K, DIST, T)


@pytest.mark.parametrize("deg", [0, 30, 60, 85, 120, 150, 200, 300])
def test_turn_follows_the_bottle(deg):
    r = plan(bottle(640, 400, deg))[0]
    assert r["reject"] is None
    # clockwise in a picture taken from above is a negative turn about base z
    assert abs(wrap_half_turn(r["turn_deg"] + deg)) < 3
    assert abs(r["turn_deg"]) <= 90


def test_crowded_object_is_left_for_later():
    lone, a, b = bottle(430, 400, 20), bottle(760, 400, 0), bottle(845, 400, 0)
    rs = plan(lone, a, b)
    assert rs[0]["xyxy"] == lone[0]["xyxy"] and rs[0]["reject"] is None
    assert [r["reject"] for r in rs[1:]] == ["옆 물체 때문에 손가락이 들어갈 자리가 없음"] * 2


def test_end_to_end_neighbour_does_not_block():
    assert plan(bottle(640, 250, 0), bottle(640, 580, 0))[0]["reject"] is None


def test_same_object_seen_as_two_classes():
    d, cap = bottle(640, 400, 0)
    sure = plan_grasps([d, {**d, "cls_name": "can", "conf": 0.3}], picture([cap]), K, DIST, T)
    unsure = plan_grasps([d, {**d, "cls_name": "can", "conf": 0.8}], picture([cap]), K, DIST, T)
    assert len(sure) == 1 and sure[0]["reject"] is None
    assert unsure[0]["reject"] == "종류가 확실하지 않음"


def test_other_class_and_wide_object_are_rejected():
    assert plan(bottle(640, 400, 0, cls="other"))[0]["reject"] == "대상 종류가 아님"
    assert plan(bottle(640, 400, 0, width=150, length=320))[0]["reject"] == "그리퍼보다 넓음"
