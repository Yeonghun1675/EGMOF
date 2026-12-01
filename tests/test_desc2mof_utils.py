from __future__ import annotations

import torch

from egmof.desc2mof.dataset import PAD_TOKEN, SEP_TOKEN
from egmof.desc2mof.utils import bb_cn_dict, cal_wmse, is_valid, topo_cn_dict


def test_cal_wmse() -> None:
    pred = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    target = torch.tensor([[1.0, 0.0], [1.0, 4.0]])
    weights = [1.0, 3.0]
    # row 0: (0*1 + 4*3) / 4 = 3.0; row 1: (4*1 + 0*3) / 4 = 1.0
    wmse = cal_wmse(pred, target, weights)
    assert torch.allclose(wmse, torch.tensor([3.0, 1.0]))


def _find_valid_sequence() -> list[int]:
    cn_to_bb: dict[int, int] = {}
    for tok_id, cn in bb_cn_dict.items():
        cn_to_bb.setdefault(int(cn), tok_id)

    for topo_id, (node_cns, edge_count) in topo_cn_dict.items():
        expected = [int(c) for c in node_cns] + [2] * int(edge_count)
        if all(c in cn_to_bb for c in expected):
            seq = [topo_id]
            for c in expected:
                seq.extend([cn_to_bb[c], SEP_TOKEN])
            return seq
    raise RuntimeError("No valid topology/BB combination found in dictionaries")


def test_is_valid_accepts_valid_and_rejects_invalid() -> None:
    valid_seq = _find_valid_sequence()
    results, logs = is_valid([valid_seq, [], [999999, SEP_TOKEN], [valid_seq[0], PAD_TOKEN]], SEP_TOKEN)

    assert results.tolist() == [True, False, False, False]
    assert logs[0][1] == "Not sequence"
    assert "Invalid Topology ID" in logs[1][1]
    assert "Segment count mismatch" in logs[2][1]
