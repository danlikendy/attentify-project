"""Build the study tables from the same handler as the local inspector."""

from pathlib import Path

import torch

from app.main import Probe, inspect_attention, model

PAGE = Path(__file__).resolve().parents[1] / "docs/index.html"
START = "<!-- trace -->"
END = "<!-- end trace -->"


def table(title, matrix, keys, queries):
    header = "".join(f'<th scope="col">{k}</th>' for k in keys)
    rows = []
    for q, weights in zip(queries, matrix, strict=True):
        cells = "".join(
            f'<td style="background:rgba(24,104,91,{w * 0.32:.3f})">{w:.4f}</td>'
            if w
            else '<td class="zero">0</td>'
            for w in weights
        )
        rows.append(f'<tr><th scope="row">{q}</th>{cells}</tr>')
    return (
        f"<table><caption>{title}</caption><thead><tr><th>Query</th>{header}"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


@torch.inference_mode()
def render():
    source = [2, 4, 3, 0]
    target = [2, 5, 3]
    changed = [2, 5, 7]
    first, second, shorter = [
        inspect_attention(Probe(source=s, target=t))
        for s, t in [(source, target), (source, changed), (source[:-1], target)]
    ]
    logits = model(torch.tensor([source]), torch.tensor([target]))
    for s, t, length in [(source, changed, 2), (source[:-1], target, 3)]:
        other = model(torch.tensor([s]), torch.tensor([t]))
        torch.testing.assert_close(
            logits[:, :length], other[:, :length], atol=1e-6, rtol=1e-5
        )
    dec = "decoder_masked_layer_0"
    cross = "decoder_encoder_layer_0"
    a, b, c = map(torch.tensor, (first[dec], second[dec], first[cross]))
    torch.testing.assert_close(a[:, :2], b[:, :2])
    torch.testing.assert_close(c[:, :, :-1], torch.tensor(shorter[cross]))
    if a.triu(1).count_nonzero() or c[:, :, -1].count_nonzero():
        raise ValueError("A masked key received attention")
    if torch.allclose(a[0, 2], b[0, 2]):
        raise ValueError("Expected a change in the last query")
    return "\n".join(
        [
            f"<small>CPU · PyTorch {torch.__version__} · seed 42 · head 1 of 2 · evaluation mode</small>",
            table(
                "A · Decoder self-attention before the edit",
                first[dec][0],
                target,
                target,
            ),
            table(
                "B · Decoder self-attention after replacing 3 with 7",
                second[dec][0],
                changed,
                changed,
            ),
            "<h2>What happens to a padding token?</h2><p>Return to target [2, 5, 3]. The decoder now looks across to the source. Each row can use all three real source keys. The last column receives zero weight because ID 0 marks padding.</p>",
            table(
                "C · Cross-attention with a padded source",
                first[cross][0],
                [2, 4, 3, "0 (pad)"],
                target,
            ),
        ]
    )


if __name__ == "__main__":
    text = PAGE.read_text(encoding="utf-8")
    before, tail = text.split(START)
    _, after = tail.split(END)
    PAGE.write_text(
        before + START + "\n" + render() + "\n" + END + after, encoding="utf-8"
    )
