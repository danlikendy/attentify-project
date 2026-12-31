import pytest
import torch
from app.core.transformer import Transformer, PositionalEncoding


@pytest.fixture
def model():
    torch.manual_seed(42)
    return Transformer(
        16, 16, d_model=8, n_heads=2, n_layers=2, d_ff=16, max_len=8
    ).eval()


def test_position_is_token_index():
    x = PositionalEncoding(5)(torch.zeros(2, 3, 5))
    torch.testing.assert_close(x[0], x[1])
    assert not torch.equal(x[0, 0], x[0, 1])


def test_batch_independence(model):
    src = torch.tensor([[1, 2], [3, 4]])
    tgt = torch.tensor([[1, 3, 2], [1, 4, 2]])
    torch.testing.assert_close(model(src, tgt)[1:], model(src[1:], tgt[1:]))


def test_source_padding_invariance(model):
    tgt = torch.tensor([[1, 3]])
    torch.testing.assert_close(
        model(torch.tensor([[1, 2]]), tgt), model(torch.tensor([[1, 2, 0, 0]]), tgt)
    )


def test_no_future_leakage(model):
    src = torch.tensor([[3, 2, 0]])
    a, b = torch.tensor([[1, 4, 5]]), torch.tensor([[1, 4, 7]])
    torch.testing.assert_close(model(src, a)[:, :2], model(src, b)[:, :2])


def test_masks_in_all_layers(model):
    src, tgt = torch.tensor([[3, 2, 0]]), torch.tensor([[1, 0, 4, 5]])
    weights = model.get_attention_weights(src, tgt)
    assert len(weights) == 6
    for name, w in weights.items():
        if "masked" in name:
            assert w.triu(1).count_nonzero() == 0
            assert w[..., 1].count_nonzero() == 0
        else:
            assert w[..., -1].count_nonzero() == 0
        torch.testing.assert_close(w.sum(-1), torch.ones_like(w[..., 0]))


def test_training_round_trip(model, tmp_path):
    from app.core.text_processor import TextProcessor, Vocabulary
    from app.core.trainer import TransformerTrainer

    v = Vocabulary(min_freq=1)
    v.build_vocab(["red blue"])
    v.save(tmp_path / "vocab.json")
    restored = Vocabulary.load(tmp_path / "vocab.json")
    assert restored.idx2token == v.idx2token
    src, tgt = torch.tensor([[2, 4, 3, 0]]), torch.tensor([[2, 5, 3]])
    _, mask = TextProcessor(v, restored).create_masks(src, tgt)
    torch.testing.assert_close(mask, model.generate_tgt_mask(tgt))
    trainer = TransformerTrainer(model, v, restored, device="cpu")
    batch = [(src, tgt)]
    history = trainer.train(batch, batch, 1, save_dir=str(tmp_path))
    assert torch.isfinite(torch.tensor(history["val_loss"])).all()
    expected = model.eval()(src, tgt).detach()
    with torch.no_grad():
        model.output_projection.weight.zero_()
    trainer.load_checkpoint(tmp_path / "best_model.pt")
    torch.testing.assert_close(model(src, tgt), expected)


def test_greedy_decoding_uses_token_id_instead_of_rank(model):
    from app.core.trainer import TransformerTrainer
    from app.core.text_processor import Vocabulary

    vocab = Vocabulary(min_freq=1)
    vocab.build_vocab(["red blue"])
    trainer = TransformerTrainer(model, vocab, vocab, device="cpu")
    with torch.no_grad():
        model.output_projection.weight.zero_()
        model.output_projection.bias[vocab.token2idx["blue"]] = 10
    assert trainer.generate_text("red", max_length=2) == "blue"
