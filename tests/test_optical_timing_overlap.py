from itertools import permutations, product

import numpy as np


def test_disjoint_and_eligible_legs_against_every_matching_of_four_cycles():
    from scripts.check_optical_timing_overlap import support

    subsets = [[i for i in range(4) if bits & (1 << i)] for bits in range(16)]
    for up, down in product(subsets, repeat=2):
        pairs = [(i, j) for i in up for j in down if i != j]
        shorter, longer = sorted((up, down), key=len)
        possible = [sum(i != j for i, j in zip(shorter, perm)) for perm in permutations(longer, len(shorter))]
        assert support(len(up), len(down), len(set(up) & set(down))) == (
            len(pairs), len({i for i, j in pairs}), len({j for i, j in pairs}), max(possible)
        )


def test_key_requires_unsigned_gaps_in_power_order_and_half_up_rounding():
    from scripts.check_optical_timing_overlap import keys

    up = np.array([4, 6, 9, 10])
    down = 100 - up
    assert keys(12, up, 9.25) == keys(12, down, 9.25)
    assert keys(12, up, 9.25) == [(), (12,), (12, 2, 3, 1), (12, 2, 3, 1, 93)]
    assert keys(12, up, 9.24)[-1][-1] == 92


def test_group_counts_and_scores_exclude_self_pairs_and_keep_unevaluable_groups():
    from scripts.check_optical_timing_overlap import METHODS, matched_tier

    # Cycles 0 and 1 cross within key 7. Cycle 2 has only itself in key 8.
    # Cycle 3 contributes one compression (vs 0 and 1) and no expansion.
    up_keys = [(7,), (7,), (8,), (7,)]
    down_keys = [(7,), (7,), (8,), (9,)]
    values = np.array([[3, 3], [3, 1], [1, 1], [0, 3]], dtype=float)
    scores = {method: values for method in METHODS}
    tier = matched_tier(up_keys, down_keys, scores)
    assert tier["eligible_pairs"] == 4
    assert tier["distinct_compressions"] == 3 and tier["distinct_expansions"] == 2
    assert tier["max_disjoint_pairs"] == 2
    assert tier["observed_keys"] == 3 and tier["evaluable_keys"] == 1
    assert tier["methods"]["bead32"] == {"wins": 1, "ties": 1, "twice_credit": 3, "auc": .375}
    assert len(tier["groups"]) == 3
    empty = matched_tier([(3,)], [(3,)], {m: values[:1] for m in METHODS})
    assert empty["status"] == "unevaluable" and empty["methods"]["bead32"]["auc"] is None


def test_equal_file_mean_and_pooled_probability_have_different_weights():
    from scripts.check_optical_timing_overlap import METHODS, aggregate, matched_tier

    def file(n, correct):
        values = np.column_stack((np.full(n, correct), np.zeros(n)))
        return matched_tier([()] * n, [()] * n, {m: values for m in METHODS})

    metrics = aggregate([file(2, 1), file(3, -1), file(1, 0)])
    assert metrics["evaluable_files"] == 2
    assert metrics["eligible_pairs"] == 8
    assert metrics["methods"]["bead32"]["equal_evaluable_file_auc"] == .5
    assert metrics["methods"]["bead32"]["pair_weighted_auc"] == .25
    unsupported = aggregate([file(1, 0)])["methods"]["bead32"]
    assert unsupported["pair_weighted_auc"] is None and unsupported["equal_evaluable_file_auc"] is None
