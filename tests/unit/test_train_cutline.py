"""The cut-line trainer: its dense loss on a batch with nothing to score, and ``--init``.

A fifth of the ground source's training frames are lawn only, so a ground batch can hold no
cut/uncut/not-grass cell; cross-entropy over no cell is 0/0, and one NaN step poisons every weight
for the rest of a run. ``--init`` continues a finished run; a checkpoint of another network must
stop it before it reads or writes anything. Needs torch (on the Thor: thor-yardenv); skipped
where it is missing.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from workshop.cutline_data import CUT, GRASS, IGNORE, NOT_GRASS, UNCUT  # noqa: E402
from workshop.cutline_model import build  # noqa: E402
from workshop.train_cutline import dense_loss, main  # noqa: E402

WEIGHT = torch.tensor([1.0, 4.27, 0.38])


def _logits() -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(2, 3, 4, 4, generator=generator, requires_grad=True)


@pytest.mark.parametrize(
    ("fill", "teaches"), [(GRASS, True), (IGNORE, False)], ids=["lawn only", "all ignored"]
)
def test_a_batch_without_a_labelled_cell_gives_a_finite_loss_and_gradient(fill, teaches):
    logits = _logits()
    loss = dense_loss(logits, torch.full((2, 4, 4), fill), WEIGHT)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    # Lawn cells still teach "grass" (-log(p_cut + p_uncut) > 0); ignored cells teach nothing.
    assert (loss.item() > 0) is teaches
    assert (logits.grad.abs().sum().item() > 0) is teaches


def test_a_batch_of_labelled_cells_is_plain_weighted_cross_entropy():
    logits = _logits()
    y = torch.tensor([CUT, UNCUT, NOT_GRASS, UNCUT]).repeat(2, 4, 1)
    expected = torch.nn.functional.cross_entropy(logits, y, weight=WEIGHT)
    assert dense_loss(logits, y, WEIGHT).item() == expected.item()


def test_init_from_another_network_stops_before_reading_or_writing_anything(tmp_path):
    checkpoint = tmp_path / "bandnet.pt"
    state = {k: v.detach() for k, v in build("bandnet").state_dict().items()}
    torch.save({"arch": "bandnet", "classes": 3, "state_dict": state}, checkpoint)
    out = tmp_path / "run"
    argv = ["train", "--cache", str(tmp_path / "no-cache"), "--out", str(out), "--arch", "wide"]
    with pytest.raises(SystemExit, match="is a bandnet network, not --arch wide"):
        main([*argv, "--init", str(checkpoint)])
    assert not out.exists()
