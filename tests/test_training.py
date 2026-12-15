"""Exercise genuine Cookbook packing and a tiny differentiable check without a service."""

import pytest

tinker = pytest.importorskip("tinker")
torch = pytest.importorskip("torch")
from test_environment import Script, actions
from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.rl.types import Transition

from elt_rl.rollout import play
from elt_rl.train import make_batch
from pilot.probe import TRANSFORM


class TokenScript(Script):
    def sample(self, messages, seed, max_tokens):
        sample = super().sample(messages, seed, max_tokens)
        chosen = 2 if "'open'" in sample.text else 1
        context = tinker.ModelInput.from_ints([5, 6, 7])
        tokens = TokensWithLogprobs([chosen], [-0.693147])
        sample.transition = Transition(context, tokens, 0.0, False)
        return sample


def test_execution_credit_and_mask():
    wrong = TRANSFORM.replace("'none'", "'open'")
    first = play(TokenScript(actions(TRANSFORM)), check_seed=12)
    second = play(TokenScript(actions(wrong)[4:]), prefix=first.turns[:4], check_seed=12)
    batch, advantages, active = make_batch([first, second])
    assert advantages == pytest.approx([0.205, -0.205])
    assert active == 4  # four shared actions have mean advantage zero
    assert make_batch([first, first])[0] == []
    logits = torch.zeros(2, requires_grad=True)
    losses = []
    for datum in batch:
        tensors = {k: v.to_torch() for k, v in datum.loss_fn_inputs.items()}
        assert tensors["advantages"][:2].tolist() == [0.0, 0.0]
        target = int(tensors["target_tokens"][-1]) - 1
        ratio = torch.exp(logits.log_softmax(0)[target] - tensors["logprobs"][-1])
        losses.append(-ratio * tensors["advantages"][-1])
    optimizer = torch.optim.SGD([logits], lr=0.1)
    torch.stack(losses).sum().backward()
    optimizer.step()
    assert logits[0] > logits[1]


def test_shared_prefix_counted_once():
    good = play(TokenScript(actions(TRANSFORM)), check_seed=15)
    sibling = play(TokenScript(actions(TRANSFORM)[4:]), prefix=good.turns[:4], check_seed=15)
    bad = play(TokenScript(actions(TRANSFORM.replace("'none'", "'open'"))), check_seed=15)
    batch, _, active = make_batch([good, sibling, bad])
    assert active == 14 and len(batch) == 14
    with pytest.raises(ValueError, match="current Tinker"):
        make_batch([play(Script(actions(TRANSFORM))), bad])


def test_failed_action_credit_preserves_context_and_negative_weights():
    bad = {"tool": "build", "sql": "SELECT missing FROM train"}
    correct = actions(TRANSFORM)
    wrong = actions(TRANSFORM.replace("'none'", "'open'"))
    runs = [play(TokenScript(seq[:4] + [bad] + seq[4:]), check_seed=10) for seq in (correct, wrong)]
    full, orig, before = make_batch(runs)
    masked, adv, after = make_batch(runs, mask_positive_errors=True)
    assert before == 14 and after == 13 and orig == adv
    assert len(full) == 14 and len(masked) == 13
    assert runs[0].turns[4].sample.transition.metrics == {}
    assert sum(d.loss_fn_inputs["advantages"].to_torch()[-1].item() < 0 for d in masked) == 7
    assert make_batch(runs)[2] == before
