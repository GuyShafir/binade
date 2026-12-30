"""The plan (binade.mlx.plan): what a model holds on its GPUs, from file headers alone, and
the cut into stages that a GPU size allows."""

import sys

import mlx.core as mx
import pytest
from test_pipeline import _gemma_moe, _llama

from binade.mlx import plan
from binade.mlx.stage import Stage
from binade.pack import pack_model


def held_arrays(obj, seen: set, escapes: list) -> int:
    """Bytes of every weight array a converted model holds, each array once: the parameters,
    and the R4 arrays of the converted modules (whose escapes are noted apart)."""
    if isinstance(obj, mx.array):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        return obj.nbytes
    if isinstance(obj, dict):
        if "codes" in obj and "esc" in obj:
            escapes.append(obj["esc"].nbytes)
        # an array under a private name is not a weight (rotary frequencies); a private module or R4 dict is looked into
        return sum(held_arrays(v, seen, escapes) for k, v in obj.items() if not (k.startswith("_") and isinstance(v, mx.array)))
    if isinstance(obj, (list, tuple)):
        return sum(held_arrays(v, seen, escapes) for v in obj)
    return 0


def whole(packed) -> tuple[int, int, int]:
    """(planned bytes, bytes of the arrays the loaded model holds, bytes of its escapes) for a
    model in one stage."""
    per, before, after, _ = plan.weigh(packed)
    stage = Stage(packed, 0, len(per), cache_limit_gb=None)
    escapes = []
    return sum(per) + before + after, held_arrays(stage.model, set(), escapes), sum(escapes)


@pytest.mark.parametrize("model", ["llama", "llama_tied", "gemma_moe"])
def test_the_plan_counts_the_arrays_a_loaded_model_holds(tmp_path, model):
    src = _gemma_moe(tmp_path) if model == "gemma_moe" else _llama(tmp_path, tied=model == "llama_tied")
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    per, before, after, _ = plan.weigh(out)
    assert len(per) == 5 and min(per) > 0 and before > 0
    planned, held, escapes = whole(out)
    twice = before if model != "llama" else 0  # a head tied to the embedding: counted in the first stage and in the last
    assert after >= twice and held == planned - twice + escapes
    # every packed matrix at two bytes a weight is the BF16 checkpoint in the same stages
    assert plan.weigh(out, bf16=True)[:3] == plan.weigh(src, reference=True)[:3]
    b = plan.weigh(out, bf16=True)
    assert all(x < y for x, y in zip(per, b[0])) and before < b[1]


def test_fit_takes_the_fewest_stages():
    per = [10] * 6
    assert plan.fit(per, 0, 0, 60) == [(0, 6)]
    assert plan.fit(per, 0, 0, 59) == [(0, 3), (3, 6)]
    assert plan.fit(per, 0, 0, 20) == [(0, 2), (2, 4), (4, 6)]
    assert plan.fit(per, 15, 5, 30) == [(0, 1), (1, 4), (4, 6)]  # the embedding leaves the first stage room for one layer
    assert plan.sizes([(0, 1), (1, 4), (4, 6)], per, 15, 5) == [25, 30, 25]
    assert len(plan.fit([32, 32, 32, 32, 32, 32], 0, 0, 76)) == 3 and len(plan.fit([24, 24, 24, 24, 24, 24], 0, 0, 76)) == 2
    with pytest.raises(ValueError):
        plan.fit(per, 15, 0, 24)


def test_binade_plan_prints_the_stages(tmp_path, monkeypatch, capsys):
    src = _llama(tmp_path, tied=False)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    per, before, after, _ = plan.weigh(out)
    two = plan.split(per, before, after, 2)
    budget = max(plan.sizes(two, per, before, after))
    bf16 = plan.weigh(out, bf16=True)
    more = len(plan.fit(*bf16[:3], budget))
    assert more > 2
    monkeypatch.setattr(sys, "argv", ["binade plan", str(out), "--gpu-gib", repr((budget + 64) / plan.GIB), "--reserve-gib", "0"])
    plan.main()
    text = capsys.readouterr().out
    assert "Binade: 2 stages" in text and f"BF16: {more} stages" in text
    assert "--stage-bounds " + ",".join(f"{a}-{b}" for a, b in two) in text
    monkeypatch.setattr(sys, "argv", ["binade plan", str(src), "--stages", "3"])
    plan.main()
    text = capsys.readouterr().out
    assert "BF16: 3 stages" in text and "Binade" not in text
    monkeypatch.setattr(sys, "argv", ["binade plan", str(out)])
    with pytest.raises(SystemExit):
        plan.main()
