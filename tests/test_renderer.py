"""Optional online tokenizer download. Uses real Qwen tokens and a scripted sampling client."""

import json
import os
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

tinker = pytest.importorskip("tinker")
np = pytest.importorskip("numpy")


@pytest.mark.skipif(not os.getenv("ELT_TEST_RENDERER"), reason="requires the Qwen tokenizer")
def test_real_renderer_and_optimizer_contract(tmp_path, monkeypatch):
    from test_environment import actions
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from elt_rl import train
    from pilot.probe import TRANSFORM

    model = "Qwen/Qwen3.5-4B"
    tokenizer = get_tokenizer(model)
    commands = iter(actions(TRANSFORM) + actions(TRANSFORM.replace("'none'", "'open'")))
    calls = []

    def resolved(value):
        result = Future()
        result.set_result(value)
        return result

    class Client:
        def sample(self, *, prompt, num_samples, sampling_params, topk_sample_logprobs):
            text = json.dumps(next(commands))
            ids = tokenizer.encode(text, add_special_tokens=False) + [sampling_params.stop[0]]
            sequence = tinker.SampledSequence(
                stop_reason="stop",
                sequence_id=str(len(calls)),
                tokens_np=np.array(ids, dtype=np.int32),
                logprobs_np=np.full(len(ids), -0.5, dtype=np.float32),
            )
            calls.append("sample")
            return resolved(tinker.SampleResponse(sequences=[sequence]))

        def save_weights_and_get_sampling_client(self):
            return resolved(self)

        def compute_logprobs(self, prompt):
            return resolved([None] + [-0.4 if "optim" in calls else -0.5] * (prompt.length - 1))

        def forward_backward(self, data, loss_fn):
            assert loss_fn == "importance_sampling"
            assert len(data) > 0
            for datum in data:
                assert set(datum.loss_fn_inputs) == {"target_tokens", "advantages", "logprobs"}
                assert all(
                    len(t.to_torch()) == datum.model_input.length
                    for t in datum.loss_fn_inputs.values()
                )
            calls.append("backward")
            return resolved(SimpleNamespace(metrics={"loss": 0.4}))

        def optim_step(self, params):
            assert calls[-1] == "backward" and params.learning_rate > 0
            calls.append("optim")
            return resolved(SimpleNamespace(metrics={}))

        def save_state(self, name):
            return resolved(SimpleNamespace(path="test-only"))

        def create_lora_training_client(self, **kwargs):
            return resolved(self)

    monkeypatch.setattr(train, "tinker_has_credentials", lambda: True)
    monkeypatch.setattr(tinker, "ServiceClient", Client)
    out = tmp_path / "mock.json"
    args = SimpleNamespace(
        group=2,
        learning_rate=4e-5,
        model=model,
        seed=1,
        steps=1,
        out=out,
        strategy="independent",
        temperature=0.8,
        workers=1,
        threshold=0.02,
        destination="duckdb",
        turns=12,
        budget=4096,
        no_diagnostics=False,
    )
    train.train(args)
    report = json.loads(out.read_text())
    assert calls.count("optim") == 1
    assert report["steps"][0]["active_tokens"] > 0
    assert report["attempts"][0]["advantages"] == pytest.approx([0.205, -0.205])
    assert report["steps"][0]["packed_tokens"] >= report["steps"][0]["active_tokens"]
    with pytest.raises(FileExistsError):
        train.train(args)
    args.out = tmp_path / "capped.json"
    args.max_prompt_tokens = 1
    previous = len(calls)
    with pytest.raises(RuntimeError, match="Prompt exceeds"):
        train.train(args)
    assert len(calls) == previous
    args.out = tmp_path / "batch-cap.json"
    args.max_prompt_tokens = None
    args.max_train_tokens = 1
    commands = iter(actions(TRANSFORM) + actions(TRANSFORM.replace("'none'", "'open'")))
    with pytest.raises(RuntimeError, match="Batch exceeds"):
        train.train(args)
    assert calls.count("optim") == calls.count("backward") == 1
