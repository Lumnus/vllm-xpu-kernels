# SPDX-License-Identifier: Apache-2.0
"""CPU model of top_k_per_row's deterministic order (VLLM_XPU_TOPK_DETERMINISTIC=1).

The delegate kernel's selects claim output slots with work-group atomics, so a
row's indices come out in scheduling order, and where keys tie exactly at the
cut the set taken varies too. canonicalRow() in csrc/topk_per_row.cpp rewrites
the output as the topK largest, ties at the cut broken by the lower column, in
ascending column order. This file models that pass lane by lane (512 lanes,
kCanonPerThread columns each, one exclusive group scan per chunk) on numpy, and
checks it against the contract on tie-heavy rows. Runs without a device.
"""

import pathlib
import re

import numpy as np
import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / "csrc" / "topk_per_row.cpp"
NUM_THREADS = 512  # delegate_topk::kNumThreads


def _src() -> str:
    return SRC.read_text()


def _constant(name: str) -> int:
    m = re.search(rf"static constexpr int {name} = (\d+);", _src())
    assert m, name
    return int(m.group(1))


PER_THREAD = _constant("kCanonPerThread")
SHIFT = _constant("kCanonShift")
CHUNK = NUM_THREADS * PER_THREAD


def canon_key(row: np.ndarray) -> np.ndarray:
    """canonKey(): float bits to an order-preserving uint32, -0 as +0."""
    bits = row.astype(np.float32).view(np.uint32).copy()
    bits[bits == np.uint32(0x80000000)] = 0
    neg = (bits & np.uint32(0x80000000)) != 0
    return np.where(neg, ~bits, bits | np.uint32(0x80000000)).astype(np.uint32)


def contract(row: np.ndarray, top_k: int) -> np.ndarray:
    """The topK largest, ties by the lower column, in ascending column order."""
    key = canon_key(row).astype(np.int64)
    order = np.lexsort((np.arange(row.size), -key))  # key desc, column asc
    return np.sort(order[:top_k]).astype(np.int32)


def atomic_select(row: np.ndarray, top_k: int, rng) -> np.ndarray:
    """What the selects write: an exact set up to ties at the cut, the tied
    columns taken in claim order, every slot in claim order."""
    key = canon_key(row)
    t = np.sort(key)[::-1][top_k - 1]
    above = np.flatnonzero(key > t)
    ties = np.flatnonzero(key == t)
    taken = rng.permutation(ties)[: top_k - above.size]
    return rng.permutation(np.concatenate([above, taken])).astype(np.int32)


def canonical_row(row: np.ndarray, out: np.ndarray, top_k: int) -> np.ndarray:
    """canonicalRow(), lane by lane: rewrites out in place and returns it."""
    n = row.size
    key = canon_key(row)
    sel = key[out[:top_k]]
    t = sel.min()  # reduce_over_group(minimum)
    above = int((sel > t).sum())  # reduce_over_group(plus)
    need = top_k - above
    gt_seen = eq_seen = 0
    lanes = np.arange(NUM_THREADS)
    low = (1 << SHIFT) - 1
    for base in range(0, n, CHUNK):
        cols = base + lanes[:, None] * PER_THREAD + np.arange(PER_THREAD)
        valid = cols < n
        k = np.where(valid, key[np.minimum(cols, n - 1)], 0)
        gt = ((k > t) & valid).sum(1)
        eq = ((k == t) & valid).sum(1)
        packed = (gt << SHIFT) | eq
        before = np.concatenate([[0], np.cumsum(packed)[:-1]])  # exclusive scan
        total = int(before[-1] + packed[-1])  # group_broadcast(last lane)
        for lane in lanes:
            gt_rank = gt_seen + (int(before[lane]) >> SHIFT)
            eq_rank = eq_seen + (int(before[lane]) & low)
            for u in range(PER_THREAD):
                c = int(cols[lane, u])
                if c >= n:
                    continue
                if k[lane, u] > t:
                    slot = gt_rank + min(eq_rank, need)
                    if slot < top_k:
                        out[slot] = c
                    gt_rank += 1
                elif k[lane, u] == t:
                    if eq_rank < need:
                        slot = gt_rank + eq_rank
                        if slot < top_k:
                            out[slot] = c
                    eq_rank += 1
        gt_seen += total >> SHIFT
        eq_seen += total & low
        if gt_seen >= above and eq_seen >= need:
            break
    return out


def int8_like_row(n: int, rng, levels: int = 16) -> np.ndarray:
    """Indexer scores off an INT8 dot: few distinct values, ties everywhere."""
    return (np.round(rng.standard_normal(n) * levels) / levels).astype(np.float32)


ROWS = [
    # (columns, topK, maker)
    (513, 512, "int8"),
    (6144, 512, "int8"),
    (10_377, 512, "int8"),  # the 41.5K-token prefill at compress ratio 4
    (10_377, 512, "coarse"),
    (65_536, 512, "int8"),
    (32_768, 1024, "int8"),
    (32_768, 2048, "coarse"),
    (8_191, 512, "constant"),
    (8_191, 512, "signed_zero"),
    (8_191, 512, "neg_inf_tail"),
]


def make_row(n: int, kind: str, rng) -> np.ndarray:
    if kind == "int8":
        return int8_like_row(n, rng)
    if kind == "coarse":
        return int8_like_row(n, rng, levels=2)
    if kind == "constant":
        return np.full(n, 0.25, dtype=np.float32)
    if kind == "signed_zero":
        row = np.where(rng.random(n) < 0.5, -0.0, 0.0).astype(np.float32)
        row[rng.choice(n, 100, replace=False)] = 1.0
        return row
    if kind == "neg_inf_tail":
        row = int8_like_row(n, rng, levels=4)
        row[n // 3 :] = -np.inf
        return row
    raise ValueError(kind)


@pytest.mark.parametrize("n,top_k,kind", ROWS)
def test_claim_order_repeats_neither_order_nor_set(n, top_k, kind):
    """The defect on the base: two launches of the same tie-heavy row differ."""
    row = make_row(n, kind, np.random.default_rng(1))
    a = atomic_select(row, top_k, np.random.default_rng(10))
    b = atomic_select(row, top_k, np.random.default_rng(11))
    assert not np.array_equal(a, b)
    key = canon_key(row)
    t = np.sort(key)[::-1][top_k - 1]
    need = top_k - int((key > t).sum())
    left_out = int((key == t).sum()) - need
    if need >= 8 and left_out >= 8:  # enough tie choices that a repeat is rare
        assert set(a.tolist()) != set(b.tolist())


@pytest.mark.parametrize("n,top_k,kind", ROWS)
def test_deterministic_order_is_the_contract_on_every_launch(n, top_k, kind):
    row = make_row(n, kind, np.random.default_rng(1))
    want = contract(row, top_k)
    runs = [
        canonical_row(row, atomic_select(row, top_k, np.random.default_rng(s)), top_k)
        for s in (10, 11, 12)
    ]
    for got in runs:
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(runs[0], runs[1])
    assert np.all(np.diff(want) > 0)  # ascending, no duplicates


def test_many_rows_twice_identical():
    """A decode-shaped launch: 64 rows, each launched twice in claim order."""
    rng = np.random.default_rng(7)
    for r in range(64):
        n = int(rng.integers(600, 20_000))
        row = int8_like_row(n, rng, levels=int(rng.choice([2, 8, 32])))
        first = canonical_row(row, atomic_select(row, 512, rng), 512)
        second = canonical_row(row, atomic_select(row, 512, rng), 512)
        np.testing.assert_array_equal(first, second, err_msg=f"row {r}")
        np.testing.assert_array_equal(first, contract(row, 512))


def test_kernel_carries_the_switch_and_the_pass():
    src = _src()
    assert '"VLLM_XPU_TOPK_DETERMINISTIC"' in src
    assert "if (deterministic_) canonicalRow(item, row + rowStart, n, out, topK);" in src
    assert "exclusive_scan_over_group" in src
    assert (1 << SHIFT) > CHUNK
