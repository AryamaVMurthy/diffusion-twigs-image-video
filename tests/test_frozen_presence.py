"""CPU checks for seed pairing and feedback timing without pretrained weights."""
import torch

from scripts.ada.frozen_presence import POINTS, generate_pair, training_batches
from twigs.eval.manifest import row
from twigs.sample.loop import pad


class FakeBackbone:
    device = "cpu"
    shape = (3, 2, 2)

    def __init__(self):
        self.reads = []

    def encode(self, prompts):
        return [torch.tensor([[float("class" in p)]]) for p in prompts]

    def text(self, prompts):
        return pad(self.encode(prompts), self.device)

    def read(self, state, t, text):
        self.reads.append((state.clone(), float(text[0].item())))
        return torch.zeros_like(state) + text[0].item(), state

    def decode(self, state):
        return state


def test_training_batch_matches_across_ranks():
    p = [next(training_batches(15000, rank, 8, 1)) for rank in range(4)]
    assert sum(p, []) == next(training_batches(15000, 0, 32, 1))


def test_loop_changes_only_subsequent_denoising_steps():
    rows = [row(i, 0, "test", "main", cfg=3) for i in (110, 120)]
    base, loop = FakeBackbone(), FakeBackbone()
    head = lambda h, t: torch.full((len(h), 1), 20)
    x = generate_pair(base, head, rows, "no_loop", ["class"])
    y = generate_pair(loop, head, rows, "thr", ["class"])
    through_first_read = 2 * (POINTS[0] + 1)
    for (a, v), (b, w) in zip(base.reads[:through_first_read], loop.reads[:through_first_read], strict=True):
        torch.testing.assert_close(a, b)
        assert v == w == 0
    assert loop.reads[through_first_read][1] == 1
    assert not torch.equal(x, y)
