"""Which MediaPipe Holistic landmarks we keep, and how to turn each data source
into the same raw array layout: [T, P, 3] (x, y, z), NaN where a part is missing.

Kept points (P = 89), in this order:
    0..20   left hand  (21)
    21..41  right hand (21)
    42..81  lips       (40, face-mesh indices)
    82..88  upper-body pose (7)

Every source (ISLR parquet, our recorder, the live app) goes through one of the
functions below, so the model always sees the exact same layout.
"""
from __future__ import annotations

import numpy as np

# Offsets of each part inside the 543-point ISLR / Holistic layout.
FACE_OFFSET, LEFT_HAND_OFFSET, POSE_OFFSET, RIGHT_HAND_OFFSET = 0, 468, 489, 522
N_HOLISTIC = 543
TYPE_OFFSET = {
    "face": FACE_OFFSET,
    "left_hand": LEFT_HAND_OFFSET,
    "pose": POSE_OFFSET,
    "right_hand": RIGHT_HAND_OFFSET,
}

# 40 lip points of the face mesh (outer + inner contour).
LIPS = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
]
# Nose, shoulders, elbows, wrists.
POSE_KEEP = [0, 11, 12, 13, 14, 15, 16]

HAND_SIZE = 21
N_POINTS = 2 * HAND_SIZE + len(LIPS) + len(POSE_KEEP)  # 89

# Index ranges inside the kept array.
LEFT_HAND = list(range(0, 21))
RIGHT_HAND = list(range(21, 42))
HANDS = LEFT_HAND + RIGHT_HAND
LIPS_IDX = list(range(42, 42 + len(LIPS)))
POSE_IDX = list(range(42 + len(LIPS), N_POINTS))
GROUPS = {"hands": HANDS, "lips": LIPS_IDX, "pose": POSE_IDX}

# Shoulders inside the kept array (used for normalization).
L_SHOULDER = POSE_IDX[POSE_KEEP.index(11)]
R_SHOULDER = POSE_IDX[POSE_KEEP.index(12)]

# Indices into the 543-point layout, in kept order.
HOLISTIC_KEEP = np.array(
    [LEFT_HAND_OFFSET + i for i in range(HAND_SIZE)]
    + [RIGHT_HAND_OFFSET + i for i in range(HAND_SIZE)]
    + [FACE_OFFSET + i for i in LIPS]
    + [POSE_OFFSET + i for i in POSE_KEEP]
)


def _mirror_permutation() -> np.ndarray:
    """Permutation of kept points for a left/right mirror flip."""
    perm = np.arange(N_POINTS)
    perm[LEFT_HAND] = RIGHT_HAND
    perm[RIGHT_HAND] = LEFT_HAND
    lip_pairs = [
        (61, 291), (185, 409), (40, 270), (39, 269), (37, 267),
        (146, 375), (91, 321), (181, 405), (84, 314), (78, 308),
        (191, 415), (80, 310), (81, 311), (82, 312), (95, 324),
        (88, 318), (178, 402), (87, 317),
    ]
    for a, b in lip_pairs:
        ia, ib = LIPS_IDX[LIPS.index(a)], LIPS_IDX[LIPS.index(b)]
        perm[ia], perm[ib] = ib, ia
    for a, b in [(11, 12), (13, 14), (15, 16)]:
        ia, ib = POSE_IDX[POSE_KEEP.index(a)], POSE_IDX[POSE_KEEP.index(b)]
        perm[ia], perm[ib] = ib, ia
    return perm


MIRROR_PERM = _mirror_permutation()


def select_points(groups: list[str]) -> np.ndarray:
    """Indices of kept points for a set of groups, e.g. ["hands", "lips"]."""
    idx: list[int] = []
    for g in groups:
        if g not in GROUPS:
            raise ValueError(f"unknown landmark group {g!r}; choose from {list(GROUPS)}")
        idx += GROUPS[g]
    return np.array(sorted(idx))


def parquet_to_array(df) -> np.ndarray:
    """One ISLR parquet (columns frame, type, landmark_index, x, y, z) -> [T, P, 3]."""
    frames = np.sort(df["frame"].unique())
    frame_pos = np.searchsorted(frames, df["frame"].to_numpy())
    offsets = df["type"].map(TYPE_OFFSET).to_numpy()
    point = offsets + df["landmark_index"].to_numpy()
    full = np.full((len(frames), N_HOLISTIC, 3), np.nan, dtype=np.float32)
    full[frame_pos, point] = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    return full[:, HOLISTIC_KEEP]


def _landmark_list_to_array(lms, n: int) -> np.ndarray:
    """Accepts the legacy proto (`.landmark`), a Tasks-API list of landmarks, or None/[]."""
    if lms is not None and hasattr(lms, "landmark"):
        lms = lms.landmark
    if lms and isinstance(lms[0], (list, tuple)):  # list per person -> first person
        lms = lms[0]
    if not lms:
        return np.full((n, 3), np.nan, dtype=np.float32)
    arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
    if len(arr) < n:
        arr = np.concatenate([arr, np.full((n - len(arr), 3), np.nan, np.float32)])
    return arr


def holistic_to_array(results) -> np.ndarray:
    """MediaPipe Holistic result for one frame -> [P, 3] in kept order.

    Works with both the legacy `mp.solutions.holistic` result and the Tasks API
    `HolisticLandmarkerResult` (see src/tracker.py).

    Feed MediaPipe the un-mirrored camera frame (as in the ISLR recordings);
    mirror only the image you display.
    """
    lh = _landmark_list_to_array(results.left_hand_landmarks, HAND_SIZE)
    rh = _landmark_list_to_array(results.right_hand_landmarks, HAND_SIZE)
    face = _landmark_list_to_array(results.face_landmarks, 468)
    pose = _landmark_list_to_array(results.pose_landmarks, 33)
    return np.concatenate([lh, rh, face[LIPS], pose[POSE_KEEP]], axis=0)
