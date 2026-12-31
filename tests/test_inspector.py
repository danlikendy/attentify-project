import pytest
import torch
from fastapi.testclient import TestClient

from app.main import app
from app.core.transformer import ScaledDotProductAttention

client = TestClient(app)


def test_attention_api():
    query = {"source": [2, 4, 0], "target": [2, 5]}
    result = client.post("/api/attention", json=query).json()
    assert result == client.post("/api/attention", json=query).json()
    cross = torch.tensor(result["decoder_encoder_layer_0"])
    assert cross.shape == (2, 2, 3)
    assert cross[..., -1].count_nonzero() == 0
    assert torch.tensor(result["decoder_masked_layer_0"])[:, 0, 1].count_nonzero() == 0


@pytest.mark.parametrize("tokens", [[], [-1], [True], [32], [1] * 33, ["1"]])
def test_input_bounds(tokens):
    assert (
        client.post(
            "/api/attention", json={"source": tokens, "target": [2]}
        ).status_code
        == 422
    )


def test_routes():
    assert client.get("/health").json()["trained"] is False
    assert client.get("/").status_code == client.get("/study").status_code == 200
    assert client.post("/api/upload-vocabulary").status_code == 404


def test_reference_attention():
    torch.manual_seed(1)
    q, k, v = torch.randn(2, 3, 4, 8), torch.randn(2, 3, 5, 8), torch.randn(2, 3, 5, 6)
    mask = torch.rand(2, 1, 4, 5) > 0.3
    mask[..., 0] = True
    actual, _ = ScaledDotProductAttention(8, dropout=0)(q, k, v, mask)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(actual, expected)
