"""CPU checks for Qwen4 fp4 GPTQ and FOEM."""

import numpy as np

from qwen4_35b_a3b.portable.codec import quantize_rows
from qwen4_35b_a3b.portable.gptq import foem_fp4, relative_error


def _nearest(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, width = matrix.shape
    codes, scales = quantize_rows(matrix, 4)
    return codes.reshape(rows, width // 2), scales.reshape(rows, width // 32)


def test_gptq_identity_hessian_is_round_to_nearest() -> None:
    rng = np.random.default_rng(3)
    matrix = rng.standard_normal((64, 256)).astype(np.float32)
    packed, scales = foem_fp4(matrix, np.eye(256), beta=0.0)
    nearest = _nearest(matrix)
    assert np.array_equal(packed, nearest[0])
    assert np.array_equal(scales, nearest[1])


def test_foem_lowers_the_output_error() -> None:
    rng = np.random.default_rng(4)
    matrix = rng.standard_normal((128, 256)).astype(np.float32)
    draw = rng.standard_normal((256, 48))
    hessian = draw @ draw.T + np.eye(256)
    found = relative_error(matrix, *foem_fp4(matrix, hessian), hessian)
    nearest = relative_error(matrix, *_nearest(matrix), hessian)
    assert found < nearest


def test_foem_beta_moves_a_correlated_matrix() -> None:
    rng = np.random.default_rng(6)
    matrix = rng.standard_normal((48, 256)).astype(np.float32)
    draw = rng.standard_normal((256, 32))
    hessian = draw @ draw.T + np.eye(256) * 0.05
    nearest = foem_fp4(matrix, hessian, beta=0.0)
    moved = foem_fp4(matrix, hessian, beta=0.1)
    assert not np.array_equal(nearest[0], moved[0])
