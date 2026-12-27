import torch
from app.core.transformer import PositionalEncoding, ScaledDotProductAttention


def test_odd_width_encoding():
    encoded = PositionalEncoding(5)(torch.zeros(3, 2, 5))
    assert encoded.shape == (3, 2, 5)
    assert encoded[0, 0].tolist() == [0, 1, 0, 1, 0]


def test_empty_row_contributes_no_values_or_gradients():
    x = torch.eye(2).reshape(1, 1, 2, 2).requires_grad_()
    mask = torch.tensor([[1, 0], [0, 0]])
    out, weights = ScaledDotProductAttention(2, dropout=0)(x, x, x, mask)
    torch.testing.assert_close(weights[0, 0], mask.float())
    torch.testing.assert_close(out[0, 0], mask.float())
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[0, 0, 1].count_nonzero() == 0
