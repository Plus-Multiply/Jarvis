import json
from pathlib import Path

import numpy as np


JAW_LINK_LENGTH_M = 0.083
DEFAULT_JAW_TIP_LOCAL_XYZ = np.array([JAW_LINK_LENGTH_M, 0.0, 0.0], dtype=float)
JAW_TIP_OFFSET_CONFIG = Path(__file__).resolve().parent / "jaw_tip_offset.json"


def load_jaw_tip_local_xyz() -> np.ndarray:
    if not JAW_TIP_OFFSET_CONFIG.exists():
        return DEFAULT_JAW_TIP_LOCAL_XYZ.copy()

    payload = json.loads(JAW_TIP_OFFSET_CONFIG.read_text(encoding="utf-8"))
    values = payload.get("jaw_tip_local_xyz")
    if values is None:
        values = payload.get("jaw_tip_offset_xyz")
    if values is None:
        return DEFAULT_JAW_TIP_LOCAL_XYZ.copy()
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError("jaw_tip_local_xyz must be a list of 3 numbers.")
    return np.array([float(v) for v in values], dtype=float)


DEFAULT_JAW_TIP_OFFSET = load_jaw_tip_local_xyz()
