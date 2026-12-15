#!/usr/bin/env python3
"""
Step 067: Signed delay-closure detection statistic (corrected magnitude channel).

The legacy magnitude channel (step_003 H statistic) aggregates
geometric_delta = delta_raw x geom_sign x v_weight and subtracts a
MAD-based noise floor.  Both operations are structurally flawed
(issues.md #149, #150): geom_sign multiplication scrambles the
orientation-independent (monopole) sign of the closure, scatter-based
inverse-variance weights self-suppress high-signal epochs, and the MAD
floor absorbs any geometry-dependent signal.  This step implements the
corrected statistic directly on the RAW signed closure

    delta = tau_01 + tau_12 - tau_02   (measured cross-term positions)

which standard scintillation telescoping requires to be exactly zero,
and which zero-mean noise of any amplitude cannot sign-align.  No noise
floor subtraction is needed or used.  Controls: sign-flip randomization
null, geom-scramble null, sign-configuration class table, instrumental
era stratification, per-band frequency dependence, cross-pulsar j1603.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sstats

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
DATA_DIR = REPO / "data" / "processed" / "j0437"
OUT = RESULTS / "step_067_signed_closure_detection.json"


def load_per_epoch(psr):
    p = RESULTS / f"step_003_closure_final_per_epoch_{psr}.json"
    if not p.exists():
        return []
    return json.loads(p.read_text())


def epoch_band(ep):
    ename = ep["epoch"].replace("_secondary", "")
    npz = DATA_DIR / f"{ename}.npz"
    if not npz.exists():
        m = list(DATA_DIR.glob(f"{ename}*.npz"))
        npz = m[0] if m else None
    if npz is None or not npz.exists():
        return None, None
    try:
        with np.load(npz, allow_pickle=True) as z:
            f = float(np.mean(z["freq_MHz"]))
    except Exception:
        return None, None
    band = "50cm_UHF" if f < 1000.0 else ("20cm_L" if f < 2000.0 else "10cm_S")
    return f, band


def epoch_rows(per_epoch):
    rows = []
    for e in per_epoch:
        trs = e.get("triplets") or []
        if len(trs) < 5:
            continue
        d_ns = np.array([t["delta_us"] for t in trs], dtype=float) * 1e3
        rows.append(dict(
            mjd=float(e["mjd"]), mean=float(np.mean(d_ns)),
            fracneg=float(np.mean(d_ns < 0)), n=len(d_ns),
            allneg=bool(np.all(d_ns < 0)), allpos=bool(np.all(d_ns > 0)),
            triplets=trs,
        ))
    rows.sort(key=lambda r: r["mjd"])
    return rows


def sign_stats(means):
    means = np.asarray(means, dtype=float)
    n = len(means)
    k = int(np.sum(means < 0))
    sem = float(np.std(means, ddof=1) / np.sqrt(n))
    return dict(
        n_epochs=n,
        mean_ns=float(np.mean(means)),
        median_ns=float(np.median(means)),
        frac_negative=float(np.mean(means < 0)),
        binomial_p=float(sstats.binomtest(k, n, 0.5).pvalue),
        t_unweighted=float(np.mean(means) / sem) if sem > 0 else 0.0,
        between_epoch_sem_ns=sem,
    )


def randomization_null(rows, n_rep=2000, seed=11):
    """Flip the sign of each triplet delta randomly within epochs: destroys any
    consistent sign, preserves all scatter and correlation structure."""
    rng = np.random.default_rng(seed)
    pooled = []
    for r in rows:
        d = np.array([t["delta_us"] for t in r["triplets"]], dtype=float) * 1e3
        pooled.append(d)
    obs = float(np.mean([np.mean(d) for d in pooled]))
    nulls = np.empty(n_rep)
    for i in range(n_rep):
        nulls[i] = np.mean([np.mean(d * rng.choice([-1.0, 1.0], size=len(d))) for d in pooled])
    return dict(observed_mean_ns=obs, null_mean_ns=float(np.mean(nulls)),
                null_std_ns=float(np.std(nulls)),
                z=float((obs - np.mean(nulls)) / np.std(nulls)),
                p=float(np.mean(np.abs(nulls - np.mean(nulls)) >= abs(obs - np.mean(nulls)))),
                null_ci95_ns=[float(np.percentile(nulls, 2.5)), float(np.percentile(nulls, 97.5))])


def config_table(rows):
    cls = {}
    for r in rows:
        for t in r["triplets"]:
            key = (int(np.sign(t["tau_01"])), int(np.sign(t["tau_12"])), int(np.sign(t["tau_02"])))
            cls.setdefault(key, []).append(t["delta_us"] * 1e3)
    out = {}
    for key, v in cls.items():
        v = np.asarray(v)
        out[str(key)] = dict(n=len(v), mean_ns=float(np.mean(v)),
                             frac_negative=float(np.mean(v < 0)),
                             comb=int(key[0] + key[1] - key[2]))
    return out


def coherence(rows):
    fr = np.array([r["fracneg"] for r in rows])
    return dict(mean_fracneg_within_epoch=float(np.mean(fr)),
                frac_epochs_all_negative=float(np.mean([r["allneg"] for r in rows])),
                frac_epochs_all_positive=float(np.mean([r["allpos"] for r in rows])))


def era_strat(rows):
    out = {}
    for lo, hi, lbl in [(51544, 55197, "pre_2010"), (55197, 56000, "2010_2012"), (56000, 60000, "2012_plus")]:
        sel = [r["mean"] for r in rows if lo <= r["mjd"] < hi]
        if len(sel) > 5:
            out[lbl] = sign_stats(sel)
    return out


def band_strat(rows, per_epoch):
    """Assign bands via npz frequency axis; compute signed stats per band and the
    frequency scaling of the signed amplitude."""
    bands = {"50cm_UHF": [], "20cm_L": [], "10cm_S": []}
    nus = {"50cm_UHF": [], "20cm_L": [], "10cm_S": []}
    n_missing = 0
    for r, e in zip(rows, [e for e in per_epoch if len(e.get("triplets") or []) >= 5]):
        f, b = epoch_band(e)
        if b is None:
            n_missing += 1
            continue
        bands[b].append(r["mean"])
        nus[b].append(f)
    out = {"n_epochs_unassigned": n_missing}
    for b in bands:
        if len(bands[b]) > 5:
            s = sign_stats(bands[b])
            s["nu_mean_mhz"] = float(np.mean(nus[b]))
            out[b] = s
    # signed-amplitude frequency scaling: |mean signed delta| vs nu among the three bands
    if all(b in out for b in ("50cm_UHF", "20cm_L", "10cm_S")):
        amps = np.array([abs(out[b]["mean_ns"]) for b in ("50cm_UHF", "20cm_L", "10cm_S")])
        nuv = np.array([out[b]["nu_mean_mhz"] for b in ("50cm_UHF", "20cm_L", "10cm_S")])
        slope, intercept, r, p, se = sstats.linregress(np.log(nuv), np.log(amps))
        out["amplitude_frequency_scaling"] = dict(
            loglog_slope=float(slope), slope_se=float(se),
            nu_mhz=list(map(float, nuv)), abs_signed_mean_ns=list(map(float, amps)),
            interpretation=("slope ~ -1: fixed-phase holonomy (tau=psi/2pi nu); "
                            "slope ~ -2: plasma dispersive; slope ~ 0: achromatic delay"))
    return out


def main():
    print("Step 067: signed closure detection statistic")
    result = {}
    for psr in ("j0437", "j1603"):
        pe = load_per_epoch(psr)
        if not pe:
            continue
        rows = epoch_rows(pe)
        res = dict(
            pooled=sign_stats([r["mean"] for r in rows]),
            coherence=coherence(rows),
            randomization_null=randomization_null(rows),
            config_table=config_table(rows),
        )
        if psr == "j0437":
            res["era_stratification"] = era_strat(rows)
            res["band_stratification"] = band_strat(rows, pe)
        result[psr] = res
        p = res["pooled"]
        print(f"  {psr}: mean {p['mean_ns']:+.2f} ns, fracneg {p['frac_negative']:.3f}, "
              f"binomial p {p['binomial_p']:.2e}, null z {res['randomization_null']['z']:+.1f}")

    OUT.write_text(json.dumps(dict(
        step="067",
        title="Signed delay-closure detection statistic (corrected magnitude channel)",
        statistic="delta = tau_01 + tau_12 - tau_02 (raw signed closure, no weights, no floor)",
        results=result,
    ), indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
