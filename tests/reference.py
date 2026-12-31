"""Produce double-precision examples for the browser calculation."""

import json
from itertools import product

import torch

from app.core.transformer import ScaledDotProductAttention


def cases():
    for d, mask, dots, values in product(
        (1, 2, 16, 128),
        (False, True),
        ([0, 0, 0], [20, -20, 20], [-20, -20, 20], [8, 2, -3]),
        ([-2, 1, 4], [-2, 1, -2], [5, -5, 0]),
    ):
        q = torch.zeros(1, 1, 1, d, dtype=torch.float64)
        k = torch.zeros(1, 1, 3, d, dtype=torch.float64)
        q[..., 0] = 1
        k[0, 0, :, 0] = torch.tensor(dots)
        v = torch.tensor(values, dtype=q.dtype).reshape(1, 1, 3, 1)
        out, weights = ScaledDotProductAttention(d, dropout=0)(
            q, k, v, torch.tensor([[True, True, not mask]])
        )
        yield dict(
            dots=dots,
            values=values,
            d=d,
            mask=mask,
            expected=weights.flatten().tolist() + [out.item()],
        )


if __name__ == "__main__":
    print(json.dumps(list(cases())))
