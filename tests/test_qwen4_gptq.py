"""CPU checks for Qwen4 fp4 GPTQ and FOEM."""

import queue
import threading

import numpy as np

from qwen4_35b_a3b.portable.calibrate import accumulate_grams, fold_grams
from qwen4_35b_a3b.portable.gdn_foem import accumulate_gdn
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


def test_gdn_gram_is_the_input_outer_product() -> None:
    hidden_gram = np.zeros((2, 2), np.float32)
    y_gram = np.zeros((2, 2), np.float32)
    hidden = np.array([[1.0, 0.0], [4.0, 0.0]], np.float32)
    gated = np.array([[0.0, 2.0]], np.float32)
    accumulate_gdn(hidden_gram, y_gram, hidden, gated)
    assert np.array_equal(hidden_gram, np.array([[17.0, 0.0], [0.0, 0.0]], np.float32))
    assert np.array_equal(y_gram, np.array([[0.0, 0.0], [0.0, 4.0]], np.float32))


def test_gram_uses_the_routed_rows_only() -> None:
    gate = np.zeros((1, 2, 2), np.float32)
    down = np.zeros((1, 2, 2), np.float32)
    tokens = np.zeros(1, np.int64)
    gather = np.array([[1.0, 0.0], [4.0, 0.0]], np.float32)
    activated = np.array([[0.0, 2.0], [7.0, 0.0]], np.float32)
    counts = np.array([1], np.uint32)
    bins = np.array([0, 0], np.uint32)
    accumulate_grams(gate, down, tokens, counts, bins, gather, activated)
    assert int(tokens[0]) == 1
    assert np.array_equal(gate[0], np.array([[1.0, 0.0], [0.0, 0.0]], np.float32))
    assert np.array_equal(down[0], np.array([[0.0, 0.0], [0.0, 4.0]], np.float32))


def test_queued_grams_match_a_serial_add() -> None:
    rng = np.random.default_rng(7)
    experts, hidden, mid = 2, 4, 3
    blocks = []
    for left, right in ((3, 2), (1, 4)):
        counts = np.array([left, right], np.uint32)
        bins = np.array([0, left, 0, left], np.uint32)
        rows = left + right
        gather = rng.standard_normal((rows, hidden)).astype(np.float32)
        activated = rng.standard_normal((rows, mid)).astype(np.float32)
        blocks.append((counts, bins, gather, activated))
    serial_gate = np.zeros((experts, hidden, hidden), np.float32)
    serial_down = np.zeros((experts, mid, mid), np.float32)
    serial_tokens = np.zeros(experts, np.int64)
    for block in blocks:
        accumulate_grams(serial_gate, serial_down, serial_tokens, *block)
    jobs: queue.SimpleQueue = queue.SimpleQueue()
    error: list[BaseException] = []
    gate = np.zeros_like(serial_gate)
    down = np.zeros_like(serial_down)
    tokens = np.zeros_like(serial_tokens)
    worker = threading.Thread(target=fold_grams, args=(gate, down, tokens, jobs, error))
    worker.start()
    for block in blocks:
        jobs.put(block)
    jobs.put(None)
    worker.join()
    assert error == []
    assert np.array_equal(gate, serial_gate)
    assert np.array_equal(down, serial_down)
    assert np.array_equal(tokens, serial_tokens)
