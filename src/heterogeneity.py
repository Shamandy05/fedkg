"""Stage 7 - effect of data heterogeneity and of the number of factories.

Three experiments, all evaluated on the held-out factory FD004 (normalized locally by FD004):

  hetero   3 factories built from the pooled FD001-FD003 training engines. For each source
           sub-dataset, the share of its engines going to each factory is drawn from Dirichlet(alpha).
           alpha = 0.1 -> every factory is ~one source (strongly non-IID, like the natural split);
           alpha = 100 -> every factory is a near-uniform mix (~IID). FedAvg vs FedProx with
           2 local epochs per round (client drift is what FedProx is designed to correct).
  split    same data, more factories: every original factory is split by engine into k sites
           (k = 1, 2, 4 -> 3, 6, 12 clients). Communication grows linearly with the client count.
  subset   more factories, more data: train on 1, 2 or all 3 of the original factories.
  The k = 1 / 3-factory and 1-factory configurations are exactly the main FedAvg and local-only
  runs (same seeds, same protocol), so they are reused instead of retrained (with_references).

Every simulated factory fits its own LocalNormalizer on its own engines only.
Usage:  python heterogeneity.py --exp hetero split subset --seeds 0 1 2
Writes results/heterogeneity.csv (resumable).
"""
import argparse, itertools, time
import numpy as np, pandas as pd
from common import OUT, HELD, setup_torch, append_rows, done_keys
from data import build_client, build_factory, pooled_engines
from federated import run_fl, eval_rows

SOURCES = ["FD001", "FD002", "FD003"]


def dirichlet_assignment(engines: pd.DataFrame, alpha, n_clients, seed, min_engines=20):
    """engine id -> client id; per-source Dirichlet proportions (resampled until no client is tiny)."""
    rng = np.random.default_rng(seed)
    src = engines.groupby("unit")["source"].first()
    for _ in range(1000):
        assign = {}
        for s in SOURCES:
            units = rng.permutation(src[src == s].index.values)
            p = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(p)[:-1] * len(units)).round().astype(int)
            for cid, part in enumerate(np.split(units, cuts)):
                assign.update({u: cid for u in part})
        counts = np.bincount(list(assign.values()), minlength=n_clients)
        if counts.min() >= min_engines:
            return assign
    raise RuntimeError("could not draw a valid partition")


def heterogeneity_index(engines, assign, n_clients):
    """Mean total-variation distance between each client's source mix and the pooled mix.
    0 = IID; larger = more heterogeneous."""
    src = engines.groupby("unit")["source"].first()
    glob = src.value_counts(normalize=True).reindex(SOURCES, fill_value=0).values
    tv = []
    for c in range(n_clients):
        mix = src[[u for u, k in assign.items() if k == c]].value_counts(normalize=True).reindex(SOURCES, fill_value=0).values
        tv.append(0.5 * np.abs(mix - glob).sum())
    return float(np.mean(tv))


def clients_from_assignment(engines, assign, seed, prefix="C"):
    ids = sorted(set(assign.values()))
    return [build_client(f"{prefix}{c}", engines[engines.unit.map(assign) == c], seed=seed) for c in ids]


def with_references(het: pd.DataFrame, seeds=(0, 1, 2)) -> pd.DataFrame:
    """Add the reused configurations from the main runs (FD004 rows, same seeds)."""
    from common import OUT as O
    het = het.assign(config=het.config.astype(str))
    ref = []
    if (O / "federated.csv").exists():
        f = pd.read_csv(O / "federated.csv")
        f = f[(f.setup == "fedavg") & (f["eval"] == HELD) & f.seed.isin(seeds)]
        ref.append(f.assign(exp="split", config="1", n_clients=3))
        ref.append(f.assign(exp="subset", config="FD001+FD002+FD003", n_clients=3, n_sites=3))
    if (O / "baselines.csv").exists():
        b = pd.read_csv(O / "baselines.csv")
        b = b[b.setup.str.startswith("local") & (b["eval"] == HELD) & b.seed.isin(seeds)]
        ref.append(b.assign(exp="subset", config=b.setup.str.replace("local_", ""), setup="fedavg", n_clients=1, n_sites=1))
    return pd.concat([het] + ref, ignore_index=True) if ref else het


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["hetero", "split", "subset"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 1.0, 100.0])
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4])   # k=1 (3 clients) = the main FedAvg run
    ap.add_argument("--mu", type=float, default=0.1)
    a = ap.parse_args()
    dev = setup_torch()
    out = OUT / "heterogeneity.csv"
    done = done_keys(out, ["exp", "config", "setup", "seed"])
    engines = pooled_engines(SOURCES)
    held = {}

    def run(exp, config, strategy, seed, clients, rounds, local_epochs, **extra):
        key = (exp, str(config), strategy, str(seed))
        if key in done:
            return
        t0 = time.time()
        if seed not in held:
            held[seed] = {HELD: build_factory(HELD, seed=seed)}
        m, br, comm, log = run_fl(clients, strategy, rounds, local_epochs, a.mu if strategy == "fedprox" else 0.0, seed, dev)
        rows = eval_rows(m, held[seed], strategy, seed, dev, [HELD], exp=exp, config=config, n_clients=len(clients),
                         n_windows=sum(c.n for c in clients), best_round=br, comm_MB=comm / 1e6,
                         final_val_rmse=min(l["val_rmse"] for l in log), **extra)
        append_rows(out, rows)
        print(f"{exp} {config} {strategy} seed {seed}: FD004 {rows[0]['rmse']:.2f} "
              f"({len(clients)} clients, {comm / 1e6:.1f} MB, {time.time() - t0:.0f}s)", flush=True)

    for seed in a.seeds:
        if "hetero" in a.exp:
            for alpha in a.alphas:
                assign = dirichlet_assignment(engines, alpha, 3, seed)
                clients = clients_from_assignment(engines, assign, seed)
                h = heterogeneity_index(engines, assign, 3)
                for strat in ["fedavg", "fedprox"]:
                    run("hetero", alpha, strat, seed, clients, rounds=15, local_epochs=2, het_index=h)
            # the natural split (one source per factory) as the most heterogeneous reference
            nat = {u: SOURCES.index(s) for u, s in engines.groupby("unit")["source"].first().items()}
            clients = clients_from_assignment(engines, nat, seed)
            for strat in ["fedavg", "fedprox"]:
                run("hetero", "natural", strat, seed, clients, rounds=15, local_epochs=2,
                    het_index=heterogeneity_index(engines, nat, 3))
        if "split" in a.exp:
            rng = np.random.default_rng(seed)
            src = engines.groupby("unit")["source"].first()
            for k in a.ks:
                assign = {}
                for i, s in enumerate(SOURCES):
                    for j, part in enumerate(np.array_split(rng.permutation(src[src == s].index.values), k)):
                        assign.update({u: i * k + j for u in part})
                run("split", k, "fedavg", seed, clients_from_assignment(engines, assign, seed), rounds=20, local_epochs=1)
        if "subset" in a.exp:
            for r in [2]:   # r=1 = local-only baselines, r=3 = main FedAvg run (reused, see with_references)
                for combo in itertools.combinations(SOURCES, r):
                    clients = [build_factory(fd, seed=seed) for fd in combo]
                    run("subset", "+".join(combo), "fedavg", seed, clients, rounds=20, local_epochs=1, n_sites=r)


if __name__ == "__main__":
    main()
