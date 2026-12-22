"""Where a fixed spot in the scene is in another frame, whatever small shift the camera made.

A plant in a pot stays put; the camera is what gets nudged. Lining up the background places the pot within a couple of
pixels, day after day, where matching the plant's looks drifts to the nearest shrub (2026-11-13 and 2026-12-16)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .tracker import Box

SCALE = 0.5         # features come from a half-size copy: four times cheaper, still within ~2 px
EDGE = 0.06         # skip strips at the top and bottom, where cameras burn in a clock that never moves
MIN_INLIERS = 25    # the same view gave 60 to 770 across weeks of weather; a re-aimed camera gave 9 to 15
MIN_SPREAD = 0.02   # and they must cover some of the frame, or one tree could pass for the view


@dataclass
class Features:
    points: np.ndarray
    vecs: np.ndarray | None
    size: tuple[int, int]


def one_thread() -> None:
    """For a pool of workers: OpenCV otherwise starts a thread per host core in each of them, and under a CPU limit
    they mostly wait for each other."""
    import cv2

    cv2.setNumThreads(1)


def features(img: Image.Image) -> Features:
    import cv2

    W, H = img.size
    g = cv2.resize(np.asarray(img.convert("L")), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    mask = np.full(g.shape, 255, np.uint8)
    e = round(g.shape[0] * EDGE)
    mask[:e] = mask[-e:] = 0
    kp, vecs = cv2.SIFT_create(4000).detectAndCompute(g, mask)
    return Features(np.float32([k.pt for k in kp]).reshape(-1, 2) / SCALE, vecs, (W, H))


def line_up(a: Features, b: Features) -> tuple[np.ndarray | None, int]:
    """The transform from frame a to frame b and how many background points agree on it; None if it's another view."""
    import cv2

    if a.vecs is None or b.vecs is None or len(a.vecs) < 2 or len(b.vecs) < 2:
        return None, 0
    pairs = [m for m in cv2.BFMatcher().knnMatch(a.vecs, b.vecs, k=2) if len(m) == 2]
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return None, 0
    src = np.float32([a.points[m.queryIdx] for m in good])
    dst = np.float32([b.points[m.trainIdx] for m in good])
    cv2.setRNGSeed(1)
    h, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if h is None:
        return None, 0
    n = int(inl.sum())
    if n < MIN_INLIERS:
        return None, n
    spread = cv2.contourArea(cv2.convexHull(src[inl.ravel() == 1])) / (a.size[0] * a.size[1])
    return (h, n) if spread >= MIN_SPREAD else (None, n)


def move_box(h: np.ndarray, box: Box) -> Box:
    """The box after the transform, kept upright: its centre moves and its sides scale."""
    import cv2

    x0, y0, x1, y1 = box
    q = cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), h)[0]
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    t = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    cx, cy = q.mean(axis=0)
    return (float(cx - w / 2), float(cy - t / 2), float(cx + w / 2), float(cy + t / 2))
