"""Tests for the combined multi-region model (src.multi_region): synthetic events, no real data."""

import numpy as np
import pytest
import torch

pytest.importorskip("segmentation_models_pytorch")

from src import multi_region as mr  # noqa: E402
from src.susceptibility import variant_names  # noqa: E402

NAMES = ["elev", "slope", "hand", "log_upa", "dist_river_km", "occurrence", "wc_10", "wc_20", "wc_30", "wc_40",
         "wc_50", "wc_60", "wc_80", "wc_90", "wc_95"]
CPU = torch.device("cpu")


def _event(name, size=240, seed=0, flooded=0.1, crop=0.3):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(len(NAMES), size, size)).astype(np.float32)
    f[NAMES.index("elev")] = np.abs(f[NAMES.index("elev")]) * 10
    f[NAMES.index("slope")] = np.abs(f[NAMES.index("slope")])
    f[NAMES.index("occurrence")] = 0.0
    for k in ("wc_80", "wc_90", "wc_95"):
        f[NAMES.index(k)] = 0.0
    f[NAMES.index("wc_40")] = (rng.random((size, size)) < crop).astype(np.float32)
    y = (rng.random((size, size)) < flooded).astype(np.int8)
    c = {"name": name, "features": f, "valid": np.ones((size, size), bool), "y": y, "names": list(NAMES)}
    c["crop"] = f[NAMES.index("wc_40")] >= 0.5
    return c


@pytest.fixture()
def world():
    regions = {"a": ["a1", "a2", "a3"], "b": ["b1"], "c": ["c1", "c2"]}
    events = {n: _event(n, seed=i) for i, n in enumerate(sum(regions.values(), []))}
    return regions, events


def test_balanced_sampler_is_balanced_over_regions_then_events(world):
    regions, events = world
    setup = mr.fold_setup(regions, events, NAMES)
    s = mr.BalancedSampler(setup["items"], patch=32, seed=0)
    draws = [s.draw()[0] for _ in range(30_000)]
    region = np.array([setup["items"][i]["region"] for i in draws])
    for r in "abc":
        assert abs((region == r).mean() - 1 / 3) < 0.02            # each region a third, whatever its size
    ev = np.array([setup["items"][i]["name"] for i in draws])
    for n in ("a1", "a2", "a3"):
        assert abs((ev == n).mean() - 1 / 9) < 0.01                # events of a region share its third
    assert abs((ev == "b1").mean() - 1 / 3) < 0.02


def test_loro_fold_never_contains_the_test_region(world):
    regions, events = world
    train_regions = {r: v for r, v in regions.items() if r != "a"}
    setup = mr.fold_setup(train_regions, events, NAMES)
    names = {it["name"] for it in setup["items"]}
    assert names == {"b1", "c1", "c2"} and not any(it["region"] == "a" for it in setup["items"])
    # validation blocks come from the training items only, and the training labels exclude them
    for it in setup["items"]:
        assert it["val"].any() and not (it["y_train"][it["val"]] >= 0).any()
    # standardization and clip ranges come from the training regions only
    ev_b = events["b1"]
    big = {**events, "a1": {**events["a1"], "features": events["a1"]["features"] * 100}}
    s2 = mr.fold_setup(train_regions, big, NAMES)
    assert np.allclose(s2["mean"], setup["mean"]) and s2["clip"] == setup["clip"]
    assert ev_b["name"] == "b1"


def test_training_labels_are_nocrop_and_eval_labels_standard(world):
    regions, events = world
    setup = mr.fold_setup({"b": ["b1"]}, events, NAMES, labels="nocrop")
    it = setup["items"][0]
    assert not (it["y_train"][events["b1"]["crop"]] >= 0).any()
    std = mr.fold_setup({"b": ["b1"]}, events, NAMES, labels="standard")["items"][0]
    assert (std["y_train"][events["b1"]["crop"]] >= 0).any()


def test_mlp_and_cnn_get_the_same_features(world):
    regions, events = world
    setup = mr.fold_setup(regions, events, NAMES)
    n = setup["items"][0]["x"].shape[0]
    assert setup["names"] == variant_names(NAMES, "terrain_only") and n == len(NAMES) - 1
    x = torch.from_numpy(setup["items"][0]["x"][None, :, :64, :64])
    for kind in ("cnn", "mlp", "logreg"):
        m = mr.make_model(kind, n).eval()
        with torch.no_grad():
            assert m(x).shape == (1, 1, 64, 64)
    mlp = mr.make_model("mlp", n)
    assert all(isinstance(l, (torch.nn.Conv2d,)) and l.kernel_size == (1, 1) for l in mlp.modules()
               if isinstance(l, torch.nn.Conv2d))        # per-pixel: no spatial context


def test_bootstrap_is_deterministic_and_sensible():
    d = [0.02, 0.01, 0.03, -0.01, 0.02]
    a, b = mr.paired_bootstrap(d), mr.paired_bootstrap(d)
    assert a == b and a["n_resamples"] == 10_000
    assert a["lo"] < a["mean"] < a["hi"] and abs(a["mean"] - np.mean(d)) < 1e-12
    assert mr.paired_bootstrap([0.05] * 4)["lo"] == pytest.approx(0.05)


def test_training_is_deterministic_per_seed(world):
    regions, events = world
    setup = mr.fold_setup({"b": ["b1"], "c": ["c1"]}, events, NAMES)
    outs = []
    for _ in range(2):
        m, h = mr.train("mlp", setup["items"], CPU, 0, steps=4, eval_every=2)
        outs.append([p.detach().clone() for p in m.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*outs))
    assert h["step"] == [2, 4] and h["best_step"] in (2, 4)


def test_drop_rules():
    ok = _event("ok", flooded=0.2)
    assert mr.drop_rules(ok)["keep"]
    few = _event("few", flooded=0.0)
    assert not mr.drop_rules(few)["keep"] and "cells" in mr.drop_rules(few)["reasons"][0]
    pond = _event("pond", flooded=0.2)
    pond["features"][NAMES.index("wc_90")] = 1.0
    assert not mr.drop_rules(pond)["keep"]
    irr = _event("irr", flooded=0.0, crop=0.5)
    elev = irr["features"][NAMES.index("elev")]
    irr["y"] = ((elev > 12) & irr["crop"]).astype(np.int8)          # only high cropland is "flooded"
    irr["features"][NAMES.index("elev")] = np.where(irr["y"] == 1, 40.0, 5.0)
    assert any("irrigation" in r for r in mr.drop_rules(irr)["reasons"])


def test_decision_rule():
    def res(loro, main, t_l=0.5, t_m=0.5):
        return {"events": {"e": {"ensemble": {"standard": {"auc": loro, "top20": t_l}},
                                 "main_ensemble": {"standard": {"auc": main, "top20": t_m}}}}}
    good = {f"r{i}": res(0.86, 0.83) for i in range(5)} | {"demak": res(0.70, 0.90)}
    d = mr.decide(good)
    assert d["replace_if_time_allows"] and "demak" not in d["regions"]
    two_drops = {f"r{i}": res(0.90, 0.83) for i in range(4)} | {"x": res(0.80, 0.83), "y": res(0.80, 0.83)}
    assert not mr.decide(two_drops)["conditions"]["drops_ok"]
    assert not mr.decide({f"r{i}": res(0.86, 0.83, 0.4, 0.5) for i in range(5)})["replace_if_time_allows"]


def test_holdout_areas_never_enter_training(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(mr, "CACHE", tmp_path)
    rules = {"regions": {"demak": ["demak_w1"], "kendal": ["kendal_2025_01"], "brebes": ["brebes_2024_02"],
                         "ngawi_madiun": [], "pati": ["pati_2023_03"]}, "events": {}}
    (tmp_path / "rules.json").write_text(json.dumps(rules), encoding="utf-8")
    kept = mr.regions_kept()
    assert set(kept) == {"demak", "pati"} and not set(kept) & mr.HOLDOUT
    assert set(mr.holdout_kept()) == {"kendal", "brebes"}


def test_lowland_mask_is_hand_le_15_within_valid():
    c = _event("x", size=8)
    c["features"][NAMES.index("hand")] = np.arange(64, dtype=np.float32).reshape(8, 8)
    c["valid"][0, 0] = False
    m = mr.lowland_mask(c)
    assert m.sum() == 15 and not m[0, 0]              # hand 1..15 (cell 0 is invalid)


def test_fine_tuning_leaves_the_initial_model_untouched(world):
    regions, events = world
    setup = mr.fold_setup(regions, events, NAMES)
    base, _ = mr.train("cnn", setup["items"], CPU, 0, steps=4, eval_every=2)
    before = {k: v.clone() for k, v in base.state_dict().items()}
    tuned, _ = mr.train("cnn", setup["items"][:1], CPU, 0, steps=4, lr=1e-2, init=base, eval_every=2)
    assert all(torch.equal(before[k], v) for k, v in base.state_dict().items())
    assert any(not torch.equal(before[k], v) for k, v in tuned.state_dict().items())
