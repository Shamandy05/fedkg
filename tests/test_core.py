"""Fast correctness tests (no model training). Run:  python -m pytest -q tests"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import make_windows, last_windows, FEATURES, LocalNormalizer, detect_conditions, load_raw, build_client, add_train_rul  # noqa: E402
from metrics import rmse, nasa_score, mia_auc  # noqa: E402
from secagg import secure_fedavg  # noqa: E402
from federated import fedavg_aggregate  # noqa: E402
import kg as K  # noqa: E402
from explain import check, template  # noqa: E402


def engine(unit, n):
    df = pd.DataFrame({"unit": unit, "cycle": np.arange(1, n + 1)})
    for f in FEATURES:
        df[f] = np.arange(n, dtype=float)
    df["rul"] = np.minimum(n - df.cycle, 125)
    return df


def test_windows_targets_and_padding():
    X, y, u = make_windows(pd.concat([engine(1, 35), engine(2, 20)]), 30)
    assert X.shape == (6 + 1, 30, len(FEATURES))
    assert y[5] == 0 and y[0] == 5            # target = RUL at the window's last cycle
    assert y[6] == 0 and X[6, 0, 0] == 0      # short engine: left-padded with its first row
    assert list(u) == [1] * 6 + [2]
    Xl, _ = last_windows(pd.concat([engine(1, 35), engine(2, 20)]), 30)
    assert Xl.shape[0] == 2 and Xl[0, -1, 0] == 34


def test_metrics():
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    assert nasa_score([0], [10]) == pytest.approx(np.e - 1)      # late by 10 cycles
    assert nasa_score([13], [0]) == pytest.approx(np.e - 1)      # early by 13 cycles
    assert nasa_score([0], [13]) > nasa_score([13], [0])         # late is penalised harder
    assert mia_auc(np.zeros(50), np.ones(50)) == 1.0


def test_condition_detection_and_local_normalization():
    assert detect_conditions(load_raw("FD001")[0]) == 1
    assert detect_conditions(load_raw("FD002")[0]) == 6
    c = build_client("FD001", add_train_rul(load_raw("FD001")[0]), seed=0)
    # stats come from the client's own training engines only -> training windows ~ zero mean
    assert abs(c.X_train[:, -1, :].mean()) < 0.3
    assert set(c.u_train).isdisjoint(set(c.u_val))   # engine-level validation split


def test_fedavg_weighting_and_secagg_exact():
    torch.manual_seed(0)
    states = [{"w": torch.randn(50, 20, dtype=torch.float64)} for _ in range(3)]
    plain = fedavg_aggregate(states, [1, 2, 7])
    assert torch.allclose(plain["w"].double(), 0.1 * states[0]["w"] + 0.2 * states[1]["w"] + 0.7 * states[2]["w"])
    sec, masked = secure_fedavg(states, [1, 2, 7], round_seed=3)
    assert torch.allclose(sec["w"], plain["w"].to(sec["w"].dtype), atol=1e-6)
    # an individual masked upload reveals nothing useful about the update
    corr = np.corrcoef(masked[0].astype(float), states[0]["w"].numpy().ravel())[0, 1]
    assert abs(corr) < 0.1


def test_kg_layers_and_retrieval():
    G = K.local_graph("FD001")
    assert not G.has_edge("FD001", "Fan_degradation")            # FD001 has only the HPC fault
    assert K.local_graph("FD003").has_edge("FD003", "Fan_degradation")
    facts = K.retrieve_facts(G, "FD001", ["s11"])
    assert all(f.startswith("[domain]") or f.startswith("[local]") for f in facts)
    assert any("measures HPC" in f for f in facts)
    for rel in {d["relation"] for *_, d in G.edges(data=True)}:
        assert rel in K.ONTOLOGY["edge_types"]                    # every edge obeys the shared schema


def test_explanation_checks():
    case = dict(dataset="cmapss", factory="FD001", unit=1, pred=40.0, top=["s11", "s4", "s15"],
                direction={"s11": "rising", "s4": "rising", "s15": "falling"})
    good = template(case)
    r = check(case, good)
    assert r["unsupported_claims"] == 0 and r["unfaithful"] == 0
    bad = {**good, "prediction": 55, "failure_modes": ["Fan_degradation", "bearing wear"],
           "evidence": [{"id": "s11", "component": "turbine", "direction": "falling"}]}
    r = check(case, bad)
    assert r["fm_halluc"] == 2 and r["component_err"] == 1 and r["direction_err"] == 1
    assert r["pred_faithful"] == 0 and r["evidence_faithful"] == 0


def test_azure_labels_look_exactly_24h_ahead():
    from azure_data import feature_table, read
    df = feature_table()
    f = read("failures")
    m = df[df.machineID == 1].set_index("datetime")
    t = f[(f.machineID == 1) & (f.failure == "comp4")].datetime.iloc[1]
    pos = m.index[m.y_comp4 == 1]
    near = pos[(pos < t) & (pos >= t - pd.Timedelta(hours=24))]
    assert len(near) == 8                                          # 24 h / 3 h sampling
    assert m.loc[t - pd.Timedelta(hours=27), "y_comp4"] == 0       # 27 h before: not yet positive
