"""端到端：產生固定情境的合成資料，檢查每個情境的核心行為（約 5 秒）。"""
import json

import pytest

import generate_synthetic_data as gen
import evaluate as ev


@pytest.fixture(scope="module")
def fixed_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    for i, sc in enumerate(gen.fixed_scenarios()):
        gen.write_scenario(sc, 2026 * 1000 + i, out)
    return out


@pytest.mark.parametrize("name", [sc.name for sc in gen.fixed_scenarios()])
def test_fixed_scenario(fixed_dir, name):
    res = ev.run_scenario(fixed_dir / name)
    assert res["parse_rate"] == 1.0
    fails = ev.check_expectations(res)
    assert not fails, fails


def test_ground_truth_shares_sum_to_one(fixed_dir):
    for d in fixed_dir.iterdir():
        gt = json.loads((d / "ground_truth.json").read_text(encoding="utf-8"))
        assert sum(gt["true_share"].values()) == pytest.approx(1.0)
