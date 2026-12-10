import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fallcore import io_validate, mosaic, pipeline  # noqa: E402


def make_txt(seconds, cols=9, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.normal(0, 50, (int(seconds * 200), cols)).astype(int)
    d[:, 2] += 256
    return "\n".join(",".join(map(str, r)) + ";" for r in d).encode()


def test_segment_counts():
    assert len(mosaic.build_segments(15 * 200)) == 5
    assert len(mosaic.build_segments(100 * 200)) == 39


def test_short_file_is_E005():
    with pytest.raises(io_validate.ValidationError) as e:
        io_validate.validate(make_txt(4.9), "x.txt")
    assert e.value.code == "E005"


def test_too_few_columns_E003():
    with pytest.raises(io_validate.ValidationError) as e:
        io_validate.validate(make_txt(6, cols=5), "x.txt")
    assert e.value.code == "E003"


def test_empty_E008():
    with pytest.raises(io_validate.ValidationError) as e:
        io_validate.validate(b"  \n", "x.txt")
    assert e.value.code == "E008"


def test_ground_truth_name():
    assert io_validate.ground_truth("F05_SE06_R03.txt") == {"type": "fall", "code": "F05"}
    assert io_validate.ground_truth("foo.txt") is None


def test_mosaic_sizes():
    result, state = pipeline.analyze(make_txt(6), "D01_SA01_R01.txt")
    assert len(result["windows"]) == 1
    adl, pc = mosaic.make_window_mosaics(state["signals"], *state["segs"][0])
    assert adl.size == (384, 384) and pc.size == (456, 456)
