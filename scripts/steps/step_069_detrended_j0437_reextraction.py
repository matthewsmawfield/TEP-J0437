#!/usr/bin/env python3
"""
step_069_detrended_j0437_reextraction.py
========================================
Full-archive (1,391-epoch) detrended, dual-ridge-masked, non-duplicate
re-extraction of PSR J0437-4715 secondary spectra (.npz), evaluating BOTH
delay closure and phase closure (discrete argmax, 3x3 patch average, direct
2D bilinear complex-plane subpixel interpolation, and window-centered 2D
biquadratic complex-plane subpixel interpolation):

  1. Peak-masked 2D separable radial + Doppler + local-median background
     flattening removes the tau=0 specular delay ridge, the fD=0 DC Doppler
     ridge, and the diffuse 2D central cross prior to subpixel peak fitting.
  2. Dual specular-ridge exclusion (|tau_pred| > max(5*d_tau, 0.020 us),
     |fD_pred| > max(3*d_fD, 0.050 mHz)) and strict non-duplicate leg
     enforcement (pairwise |tau_ab - tau_cd| >= 2*d_tau and |tau_meas| > 2*d_tau)
     eliminate central-ridge pulling and shared-pixel phase locking.
  3. 2D subpixel complex-plane phase interpolation: demodulates the zero-phase
     pre-whitened complex secondary spectrum S_complex to the observation-window
     midpoint (analytically removing the deterministic 2D FFT origin phase ramp
     across zero-padded bins), evaluates a 2D 3x3 biquadratic Lagrange complex
     interpolant at the 2D parabolic subpixel peak (fD_sub, tau_sub), and
     restores the exact subpixel carrier phase alongside discrete argmax and
     direct 2D bilinear complex-plane phase readouts.

Validation gates across all 1,391 real flattened J0437 spectra:
  Gate A1: Pure empty off-arclet background under full production SNR gates.
  Gate A2: Unthresholded local window subpixel peak across empty background triangles.
  Gate B:  Exact-telescoping (delta_true === 0, psi_true === 0) synthetic SNR=5
           and SNR=50 Gaussian cross-terms injected into both S_flat and S_complex.
"""

import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy import stats as sstats
from scipy.ndimage import median_filter

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
RESULTS = REPO / "results"
DATA_DIR = REPO / "data" / "secondary" / "j0437"
OUT = RESULTS / "step_069_detrended_j0437_reextraction.json"

sys.path.insert(0, str(SCRIPT_DIR))
import step_003_closure_delays_final as s003


def flatten_secondary_spectrum(S):
    """Peak-masked 2D separable radial + Doppler + local-median background flattening.
    Removes the tau=0 specular delay ridge, the fD=0 DC Doppler ridge, and the
    slow 2D central-cross / diffuse parabolic halo (at 21x31-pixel scale, masking
    >2.5x median signal spikes during background estimation so sharp arclet peaks
    and central-cross intersections cannot leak into the local median window)."""
    col_med = np.median(S, axis=0, keepdims=True)
    floor_c = max(float(np.median(col_med)) * 1e-6, 1e-30)
    S1 = S / np.maximum(col_med, floor_c)

    row_med = np.median(S1, axis=1, keepdims=True)
    floor_r = max(float(np.median(row_med)) * 1e-6, 1e-30)
    S2 = S1 / np.maximum(row_med, floor_r)

    S_bg_in = np.where(S2 > 2.5, 1.0, S2)
    bg_tau = median_filter(S_bg_in, size=(1, 31), mode="nearest")
    bg_2d = median_filter(bg_tau, size=(21, 1), mode="nearest")
    return S2 / np.maximum(bg_2d, 1e-6)


def prepare_complex_spectra(Sc_raw, already_pd):
    """Return zero-phase pre-whitened complex spectrum Sc and its observation-window
    midpoint-centered baseband counterpart Sc_base for smooth 2D complex-plane
    subpixel interpolation."""
    if Sc_raw is None:
        return None, None, None
    Sc = Sc_raw.astype(np.complex128, copy=True)
    npad_t, npad_l = Sc.shape
    f_time = np.fft.fftshift(np.fft.fftfreq(npad_t))
    f_lam = np.fft.fftshift(np.fft.fftfreq(npad_l))
    if not already_pd:
        H_pw = np.exp(1j * 2.0 * np.pi * f_lam) - 1.0
        dc_mask = np.abs(f_lam) > 1e-12
        U_pw = np.zeros_like(H_pw)
        U_pw[dc_mask] = H_pw[dc_mask] / np.abs(H_pw[dc_mask])
        Sc *= np.conj(U_pw)[None, :]
        Sc[:, ~dc_mask] = 0.0
    # Observation window midpoint for 2x zero-padded first-differenced dynamic spectrum
    # (step_002: npad_t = 2*n_time, npad_l = 2*(n_lambda - 1)).
    t_mid = 0.5 * (0.5 * npad_t - 1.0)
    l_mid = 0.25 * npad_l
    ramp = np.exp(1j * 2.0 * np.pi * (f_time[:, None] * t_mid + f_lam[None, :] * l_mid))
    Sc_base = Sc * ramp
    return Sc, Sc_base, (npad_t, npad_l, t_mid, l_mid, f_time, f_lam)


def parabolic_offset_1d(ym, y0, yp):
    denom = ym - 2.0 * y0 + yp
    if abs(denom) < s003.PARABOLIC_DENOM_TOLERANCE:
        return np.nan
    return float(np.clip((ym - yp) / (2.0 * denom), -1.0, 1.0))


def fast_measure_cross_term_2d(
    S,
    tau_us,
    fD_mHz,
    a_i,
    a_j,
    tau_bounds,
    fD_bounds,
    d_tau,
    d_fD,
    global_bg_level,
):
    """Exact precomputed-grid equivalent of step_003.measure_cross_term_subpixel,
    augmented with discrete peak indices (f0, t0) and 2D parabolic / log-parabolic
    subpixel coordinates (f_sub, t_sub) for 2D complex-plane phase interpolation."""
    tau_pred = float(a_j[0] - a_i[0])
    fD_pred = float(a_j[1] - a_i[1])
    margin = s003.EDGE_MARGIN
    if not (
        tau_bounds[0] + margin <= tau_pred <= tau_bounds[1] - margin
        and fD_bounds[0] + margin <= fD_pred <= fD_bounds[1] - margin
    ):
        return None

    n_f, n_t = S.shape
    tau_idx = int(np.argmin(np.abs(tau_us - tau_pred)))
    fD_idx = int(np.argmin(np.abs(fD_mHz - fD_pred)))

    sr = s003.SEARCH_RADIUS_PIXELS
    tau_start = max(1, tau_idx - sr)
    tau_end = min(n_t - 1, tau_idx + sr + 1)
    fD_start = max(1, fD_idx - sr // 2)
    fD_end = min(n_f - 1, fD_idx + sr // 2 + 1)
    if tau_end <= tau_start or fD_end <= fD_start:
        return None

    sub_S = S[fD_start:fD_end, tau_start:tau_end]
    if sub_S.size == 0:
        return None
    flat_idx = int(np.argmax(sub_S))
    pf_loc, pt_loc = divmod(flat_idx, sub_S.shape[1])
    peak_val = float(sub_S[pf_loc, pt_loc])
    if peak_val < 1e-30:
        return None

    t_off = 0.0
    parabola_valid = True
    if 1 <= pt_loc < sub_S.shape[1] - 1:
        t_off = parabolic_offset_1d(
            float(sub_S[pf_loc, pt_loc - 1]),
            peak_val,
            float(sub_S[pf_loc, pt_loc + 1]),
        )
        parabola_valid = not np.isnan(t_off)
    if not parabola_valid:
        return None

    f0 = fD_start + pf_loc
    t0 = tau_start + pt_loc
    t_idx_float = t0 + t_off
    ti_int = int(np.clip(np.floor(t_idx_float), 0, n_t - 2))
    t_frac = t_idx_float - ti_int
    tau_meas = float(tau_us[ti_int] * (1.0 - t_frac) + tau_us[ti_int + 1] * t_frac)
    tau_disc = float(tau_us[t0])
    fD_meas = float(fD_mHz[f0])

    if (
        abs(tau_meas - tau_pred) > s003.MAX_DEVIATION_FACTOR * d_tau
        or abs(fD_meas - fD_pred) > s003.MAX_DEVIATION_FACTOR * d_fD
    ):
        return None

    global_snr = peak_val / global_bg_level if global_bg_level > 0.0 else 0.0
    if global_snr < 5.0:
        return None

    win = 5
    t_floor = int(np.floor(t_idx_float))
    lf_s = max(0, f0 - win)
    lf_e = min(n_f, f0 + win + 1)
    lt_s = max(0, t_floor - win)
    lt_e = min(n_t, t_floor + win + 1)
    local_patch = S[lf_s:lf_e, lt_s:lt_e].astype(float, copy=True)
    if local_patch.size > 9:
        pi_f = f0 - lf_s
        pi_t = t_floor - lt_s
        local_patch[
            max(0, pi_f - 1) : min(local_patch.shape[0], pi_f + 2),
            max(0, pi_t - 1) : min(local_patch.shape[1], pi_t + 2),
        ] = np.nan
        local_bg = float(np.nanmedian(local_patch))
        local_snr = peak_val / local_bg if (np.isfinite(local_bg) and local_bg > 0.0) else global_snr
    else:
        local_snr = global_snr

    if local_snr < 3.0:
        return None

    # 2D parabolic & log-parabolic subpixel peak offsets around (f0, t0)
    f_off = 0.0
    if 1 <= f0 < n_f - 1:
        fo = parabolic_offset_1d(float(S[f0 - 1, t0]), float(S[f0, t0]), float(S[f0 + 1, t0]))
        if np.isfinite(fo):
            f_off = fo

    dt_log = t_off
    df_log = f_off
    if 1 <= f0 < n_f - 1 and 1 <= t0 < n_t - 1:
        lS = np.log(np.maximum(S[f0 - 1 : f0 + 2, t0 - 1 : t0 + 2], 1e-30))
        d_tl = lS[1, 0] - 2.0 * lS[1, 1] + lS[1, 2]
        if d_tl < -1e-10:
            dt_log = float(np.clip((lS[1, 0] - lS[1, 2]) / (2.0 * d_tl), -0.85, 0.85))
        d_fl = lS[0, 1] - 2.0 * lS[1, 1] + lS[2, 1]
        if d_fl < -1e-10:
            df_log = float(np.clip((lS[0, 1] - lS[2, 1]) / (2.0 * d_fl), -0.85, 0.85))

    return {
        "tau_meas": tau_meas,
        "tau_disc": tau_disc,
        "fD_meas": fD_meas,
        "snr": float(global_snr),
        "local_snr": float(local_snr),
        "f0": f0,
        "t0": t0,
        "f_off": f_off,
        "t_off": t_off,
        "df_log": df_log,
        "dt_log": dt_log,
    }


def measure_unthresholded_subpixel_tau(S, tau_us, fD_mHz, tau_pred, fD_pred):
    """Subpixel parabolic delay peak inside the standard search box without SNR
    gating, used in Gate A2 to verify directly across empty background windows
    that the 2D-flattened background has zero residual pull toward tau = 0."""
    sr = s003.SEARCH_RADIUS_PIXELS
    ti = int(np.argmin(np.abs(tau_us - tau_pred)))
    fi = int(np.argmin(np.abs(fD_mHz - fD_pred)))
    ts = max(1, ti - sr)
    te = min(len(tau_us) - 1, ti + sr + 1)
    fs = max(1, fi - sr // 2)
    fe = min(len(fD_mHz) - 1, fi + sr // 2 + 1)
    if te <= ts or fe <= fs:
        return np.nan
    sub = S[fs:fe, ts:te]
    if sub.size == 0:
        return np.nan
    pf, pt = divmod(int(np.argmax(sub)), sub.shape[1])
    off = 0.0
    if 1 <= pt < sub.shape[1] - 1:
        off = parabolic_offset_1d(float(sub[pf, pt - 1]), float(sub[pf, pt]), float(sub[pf, pt + 1]))
        if np.isnan(off):
            return np.nan
    idx_f = ts + pt + off
    ii = int(np.clip(np.floor(idx_f), 0, len(tau_us) - 2))
    fr = idx_f - ii
    return float(tau_us[ii] * (1.0 - fr) + tau_us[ii + 1] * fr)


def extract_phases_multi(Sc, Sc_base, grid_meta, ct):
    """Extract four phase readouts at cross-term peak ct:
      1. discrete_argmax: arg(Sc[f0, t0]) at the discrete integer peak pixel
      2. patch_3x3:       arg(mean(Sc[f0-1:f0+2, t0-1:t0+2])) (Step 003 patch average)
      3. subpixel_2d_bilinear_raw: direct 2D bilinear interpolation of Sc at (f0+df, t0+dt)
      4. subpixel_2d_biquadratic:  window-centered 2D 3x3 biquadratic Lagrange complex-plane
         interpolation on Sc_base at (f0+df_log, t0+dt_log), restored to exact subpixel phase
    """
    if Sc is None:
        return (np.nan, np.nan, np.nan, np.nan)
    n_f, n_t = Sc.shape
    f0, t0 = ct["f0"], ct["t0"]
    df, dt = ct["df_log"], ct["dt_log"]

    # 1. Discrete argmax pixel phase
    v_disc = Sc[f0, t0]
    ph_disc = float(np.angle(v_disc)) if np.abs(v_disc) > 0 else np.nan

    # 2. 3x3 complex patch mean phase
    patch = Sc[max(0, f0 - 1) : min(n_f, f0 + 2), max(0, t0 - 1) : min(n_t, t0 + 2)]
    v_patch = np.mean(patch)
    ph_patch = float(np.angle(v_patch)) if np.abs(v_patch) > 0 else np.nan

    # 3. Direct 2D bilinear complex-plane interpolation on Sc
    f_sub = float(np.clip(f0 + df, 0.0, n_f - 1.000001))
    t_sub = float(np.clip(t0 + dt, 0.0, n_t - 1.000001))
    ff, tf = int(np.floor(f_sub)), int(np.floor(t_sub))
    uf, ut = f_sub - ff, t_sub - tf
    v_bilin = (
        (1.0 - uf) * (1.0 - ut) * Sc[ff, tf]
        + (1.0 - uf) * ut * Sc[ff, tf + 1]
        + uf * (1.0 - ut) * Sc[ff + 1, tf]
        + uf * ut * Sc[ff + 1, tf + 1]
    )
    ph_bilin = float(np.angle(v_bilin)) if np.abs(v_bilin) > 0 else np.nan

    # 4. Window-centered 2D biquadratic Lagrange complex-plane interpolation
    if 1 <= f0 < n_f - 1 and 1 <= t0 < n_t - 1 and Sc_base is not None:
        npad_t, npad_l, t_mid, l_mid, _, _ = grid_meta
        Lf = np.array([0.5 * df * (df - 1.0), 1.0 - df * df, 0.5 * df * (df + 1.0)])
        Lt = np.array([0.5 * dt * (dt - 1.0), 1.0 - dt * dt, 0.5 * dt * (dt + 1.0)])
        blk = Sc_base[f0 - 1 : f0 + 2, t0 - 1 : t0 + 2]
        zq = float(Lf @ blk.real @ Lt) + 1j * float(Lf @ blk.imag @ Lt)
        ft_sub = (f0 + df - 0.5 * npad_t) / npad_t
        fl_sub = (t0 + dt - 0.5 * npad_l) / npad_l
        zq_restored = zq * np.exp(-1j * 2.0 * np.pi * (ft_sub * t_mid + fl_sub * l_mid))
        ph_biquad = float(np.angle(zq_restored)) if np.abs(zq_restored) > 0 else ph_bilin
    else:
        ph_biquad = ph_bilin

    return (ph_disc, ph_patch, ph_bilin, ph_biquad)


def summarize_delays(arr):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"n": 0}
    k_neg = int(np.sum(arr < 0))
    mean_v = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    t_crit = float(sstats.t.ppf(0.975, df=max(n - 1, 1))) if n > 1 else 1.96
    ci_hw = t_crit * sem
    return {
        "n_triplets": n,
        "mean_ns": mean_v,
        "median_ns": float(np.median(arr)),
        "sem_ns": sem,
        "t_stat": float(mean_v / sem) if sem > 0 else 0.0,
        "two_sided_t_p": float(2.0 * sstats.t.sf(abs(mean_v / sem), df=n - 1)) if (n > 1 and sem > 0) else 1.0,
        "ci95_ns": [float(mean_v - ci_hw), float(mean_v + ci_hw)],
        "ci95_halfwidth_ns": float(ci_hw),
        "upper_bound_95cl_abs_ns": float(abs(mean_v) + ci_hw),
        "frac_negative": float(np.mean(arr < 0)),
        "binomial_p": float(sstats.binomtest(k_neg, n, 0.5).pvalue),
    }


def rice_upper_bound_95(r_obs, n):
    """Exact 95% CL upper bound on coherent mean resultant length rho in [0, 1]
    given observed resultant length r_obs on n circular observations, using
    the non-central chi-squared distribution 2*n*R^2 ~ ncx2(df=2, nc=2*n*rho^2)."""
    if n < 3:
        return 1.0
    x_obs = 2.0 * n * (r_obs ** 2)
    # Under H(rho), P(X <= x_obs | rho) = 0.05 defines the one-sided 95% upper bound.
    if sstats.ncx2.cdf(x_obs, df=2, nc=0.0) <= 0.05:
        # Even rho=0 exceeds x_obs at 95% (very small r_obs); floor at standard null sensitivity
        nc_95 = 0.0
    else:
        lo, hi = 0.0, max(20.0, x_obs * 4.0 + 20.0)
        while sstats.ncx2.cdf(x_obs, df=2, nc=hi) > 0.05:
            hi *= 2.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if sstats.ncx2.cdf(x_obs, df=2, nc=mid) > 0.05:
                lo = mid
            else:
                hi = mid
        nc_95 = 0.5 * (lo + hi)
    #Conservative floor at central 95% null sensitivity sqrt(chi2_0.95(2)/(2n)) when r_obs -> 0
    rho_rice = float(np.sqrt(nc_95 / (2.0 * n)))
    rho_null95 = float(np.sqrt(sstats.chi2.ppf(0.95, df=2) / (2.0 * n)))
    return float(min(1.0, max(rho_rice, rho_null95)))


def summarize_phases(angles, nu_ref_mhz=1376.4, env_coherence=1.0):
    ang = np.asarray(angles, dtype=float)
    ang = ang[np.isfinite(ang)]
    n = len(ang)
    if n == 0:
        return {"n": 0}
    z = np.mean(np.exp(1j * ang))
    Rbar = float(np.abs(z))
    Z = float(n * Rbar * Rbar)
    p = float(np.exp(-min(Z, 700.0)))
    rho_95 = rice_upper_bound_95(Rbar, n)
    # Coherent phase-offset 95% CL upper bound (radians and narrowband equivalent ps at nu_ref_mhz)
    psi_coh_95 = float(np.arcsin(min(1.0, rho_95 / max(env_coherence, 1e-3))))
    tau_equiv_95_ps = float(psi_coh_95 / (2.0 * np.pi * (nu_ref_mhz * 1e6)) * 1e12)
    return {
        "n_triplets": n,
        "circular_mean_rad": float(np.angle(z)),
        "Rbar": Rbar,
        "rayleigh_Z": Z,
        "rayleigh_2nR2": float(2.0 * Z),
        "rayleigh_p": p,
        "mean_cos_psi": float(np.mean(np.cos(ang))),
        "mean_sin_psi": float(np.mean(np.sin(ang))),
        "sem_sin_psi": float(np.std(np.sin(ang), ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "rho_upper_bound_95cl": rho_95,
        "coherent_phase_bound_95cl_rad": psi_coh_95,
        "narrowband_phase_delay_bound_95cl_ps": tau_equiv_95_ps,
    }


def wrap_closure(p01, p12, p02):
    if not (np.isfinite(p01) and np.isfinite(p12) and np.isfinite(p02)):
        return np.nan
    return float(np.angle(np.exp(1j * (p01 + p12 - p02))))


def main():
    t_start = time.perf_counter()
    pe = json.loads((RESULTS / "step_003_closure_final_per_epoch_j0437.json").read_text())
    rng = np.random.default_rng(2026)

    null_bg_flat = []
    null_bg_dt = [[], [], []]
    null_bg_unthresh = []
    null_bg_unthresh_dt = [[], [], []]
    n_gate_a_trials = 0

    inj_snr5_flat = []
    inj_snr50_flat = []
    inj_snr5_phase_disc, inj_snr5_phase_sub2d = [], []
    inj_snr50_phase_disc, inj_snr50_phase_sub2d = [], []

    # Real J0437 re-extracted accumulators across ALL 1,391 cached epochs
    real_flat_deltas = []
    real_flat_deltas_disc = []
    real_flat_dt = [[], [], []]
    real_phases_disc = []
    real_phases_patch3 = []
    real_phases_bilin = []
    real_phases_sub2d = []
    real_freqs_mhz = []

    real_flat_epoch_means = []
    real_epoch_phases_disc = []
    real_epoch_phases_sub2d = []
    n_epochs_with_clean_triplet = 0

    # Independent >=5-raw-triplet 1,093-epoch subset accumulators
    indep_deltas = []
    indep_phases_disc = []
    indep_phases_sub2d = []

    # High-SNR clean real triplets (min leg global_snr >= 6.0 on flattened spectrum)
    real_hi_deltas = []
    real_hi_phases_disc = []
    real_hi_phases_sub2d = []

    # Well-separated real triplets (min |tau_pred| > 50 ns)
    real_far_deltas = []
    real_far_phases_disc = []
    real_far_phases_sub2d = []

    n_loaded = 0
    n_indep_loaded = 0

    # Subsample stride for expensive synthetic Gate A/B trials so ~2,500 trials span all 1,391 epochs evenly
    gate_trial_cap_per_epoch = 3

    for ep in pe:
        ename = ep["epoch"]
        is_indep_raw = len(ep.get("triplets") or []) >= 5
        npz = DATA_DIR / f"{ename}.npz"
        if not npz.exists():
            m = list(DATA_DIR.glob(f"{ename.replace('_secondary', '')}*.npz"))
            npz = m[0] if m else None
        if npz is None or not npz.exists():
            continue
        try:
            with np.load(npz, allow_pickle=False) as z:
                S_raw = z["secondary"].astype(float)
                tau_us = z["tau_us"].astype(float)
                fD_mHz = z["fD_mHz"].astype(float)
                arclets = z["arclets"].astype(float) if "arclets" in z else None
                Sc_raw = z["secondary_complex"].copy() if "secondary_complex" in z else None
                phase_pd = bool(z["phase_postdarkened"]) if "phase_postdarkened" in z else False
                nu_mhz = float(z["frequency_mhz"]) if "frequency_mhz" in z else 1376.4
        except Exception:
            continue

        if S_raw.shape == (len(tau_us), len(fD_mHz)):
            S_raw = S_raw.T
            if Sc_raw is not None and Sc_raw.shape == (len(tau_us), len(fD_mHz)):
                Sc_raw = Sc_raw.T
        if S_raw.shape != (len(fD_mHz), len(tau_us)) or arclets is None or len(arclets) < 3:
            continue

        n_loaded += 1
        if is_indep_raw:
            n_indep_loaded += 1

        S_flat = flatten_secondary_spectrum(S_raw)
        global_bg_flat = float(np.median(S_flat))
        Sc, Sc_base, grid_meta = prepare_complex_spectra(Sc_raw, phase_pd)

        tau_bounds = (float(tau_us[0]), float(tau_us[-1]))
        if tau_bounds[0] > tau_bounds[1]:
            tau_bounds = (float(tau_us.min()), float(tau_us.max()))
        fD_bounds = (float(fD_mHz[0]), float(fD_mHz[-1]))
        if fD_bounds[0] > fD_bounds[1]:
            fD_bounds = (float(fD_mHz.min()), float(fD_mHz.max()))

        d_tau = float(np.median(np.abs(np.diff(tau_us))))
        d_fD = float(np.median(np.abs(np.diff(fD_mHz))))
        ridge_mask_us = max(5.0 * d_tau, 0.020)
        fD_ridge_mask = max(3.0 * d_fD, 0.05)
        dup_tol_us = 2.0 * d_tau
        fD_span = fD_bounds[1] - fD_bounds[0]

        ep_d = []
        ep_psi_disc = []
        ep_psi_sub2d = []

        # 1. Re-extract REAL triplets on the flattened, dual-ridge-masked spectrum
        for t in ep["triplets"]:
            i0, i1, i2 = t["triplet"]
            if max(i0, i1, i2) >= len(arclets):
                continue
            a0, a1, a2 = arclets[i0], arclets[i1], arclets[i2]
            p01 = float(a1[0] - a0[0])
            p12 = float(a2[0] - a1[0])
            p02 = float(a2[0] - a0[0])
            f01 = float(a1[1] - a0[1])
            f12 = float(a2[1] - a1[1])
            f02 = float(a2[1] - a0[1])

            if min(abs(p01), abs(p12), abs(p02)) <= ridge_mask_us:
                continue
            if min(abs(f01), abs(f12), abs(f02)) <= fD_ridge_mask:
                continue

            c01 = fast_measure_cross_term_2d(
                S_flat, tau_us, fD_mHz, a0, a1, tau_bounds, fD_bounds, d_tau, d_fD, global_bg_flat
            )
            if c01 is None:
                continue
            c12 = fast_measure_cross_term_2d(
                S_flat, tau_us, fD_mHz, a1, a2, tau_bounds, fD_bounds, d_tau, d_fD, global_bg_flat
            )
            if c12 is None:
                continue
            c02 = fast_measure_cross_term_2d(
                S_flat, tau_us, fD_mHz, a0, a2, tau_bounds, fD_bounds, d_tau, d_fD, global_bg_flat
            )
            if c02 is None:
                continue

            # Non-duplicate enforcement (reject snapped pairs)
            if (
                abs(c01["tau_meas"] - c02["tau_meas"]) < dup_tol_us
                or abs(c01["tau_meas"] - c12["tau_meas"]) < dup_tol_us
                or abs(c12["tau_meas"] - c02["tau_meas"]) < dup_tol_us
            ):
                continue
            # Reject peaks that drifted into central ridge
            if min(abs(c01["tau_meas"]), abs(c12["tau_meas"]), abs(c02["tau_meas"])) <= 2.0 * d_tau:
                continue

            d_ns = float((c01["tau_meas"] + c12["tau_meas"] - c02["tau_meas"]) * 1e3)
            d_disc_ns = float((c01["tau_disc"] + c12["tau_disc"] - c02["tau_disc"]) * 1e3)
            real_flat_deltas.append(d_ns)
            real_flat_deltas_disc.append(d_disc_ns)
            real_flat_dt[0].append(float((c01["tau_meas"] - p01) * 1e3))
            real_flat_dt[1].append(float((c12["tau_meas"] - p12) * 1e3))
            real_flat_dt[2].append(float((c02["tau_meas"] - p02) * 1e3))
            if np.isfinite(nu_mhz) and nu_mhz > 0:
                real_freqs_mhz.append(nu_mhz)
            ep_d.append(d_ns)

            ph01 = extract_phases_multi(Sc, Sc_base, grid_meta, c01)
            ph12 = extract_phases_multi(Sc, Sc_base, grid_meta, c12)
            ph02 = extract_phases_multi(Sc, Sc_base, grid_meta, c02)

            psi_disc = wrap_closure(ph01[0], ph12[0], ph02[0])
            psi_patch = wrap_closure(ph01[1], ph12[1], ph02[1])
            psi_bilin = wrap_closure(ph01[2], ph12[2], ph02[2])
            psi_sub2d = wrap_closure(ph01[3], ph12[3], ph02[3])

            if np.isfinite(psi_disc):
                real_phases_disc.append(psi_disc)
                ep_psi_disc.append(psi_disc)
            if np.isfinite(psi_patch):
                real_phases_patch3.append(psi_patch)
            if np.isfinite(psi_bilin):
                real_phases_bilin.append(psi_bilin)
            if np.isfinite(psi_sub2d):
                real_phases_sub2d.append(psi_sub2d)
                ep_psi_sub2d.append(psi_sub2d)

            if is_indep_raw:
                indep_deltas.append(d_ns)
                if np.isfinite(psi_disc):
                    indep_phases_disc.append(psi_disc)
                if np.isfinite(psi_sub2d):
                    indep_phases_sub2d.append(psi_sub2d)

            min_snr = min(c01["snr"], c12["snr"], c02["snr"])
            if min_snr >= 6.0:
                real_hi_deltas.append(d_ns)
                if np.isfinite(psi_disc):
                    real_hi_phases_disc.append(psi_disc)
                if np.isfinite(psi_sub2d):
                    real_hi_phases_sub2d.append(psi_sub2d)
            if min(abs(p01), abs(p12), abs(p02)) > 0.050:
                real_far_deltas.append(d_ns)
                if np.isfinite(psi_disc):
                    real_far_phases_disc.append(psi_disc)
                if np.isfinite(psi_sub2d):
                    real_far_phases_sub2d.append(psi_sub2d)

        if len(ep_d) >= 1:
            n_epochs_with_clean_triplet += 1
        if len(ep_d) >= 3:
            real_flat_epoch_means.append(float(np.mean(ep_d)))
        if len(ep_psi_disc) >= 3:
            real_epoch_phases_disc.append(float(np.angle(np.mean(np.exp(1j * np.array(ep_psi_disc))))))
        if len(ep_psi_sub2d) >= 3:
            real_epoch_phases_sub2d.append(float(np.angle(np.mean(np.exp(1j * np.array(ep_psi_sub2d))))))

        # 2. Validation Gates A & B across all 1,391 flattened spectra
        bg_c_rms = float(np.median(np.abs(Sc_base))) if Sc_base is not None else 1.0
        for t in ep["triplets"][:gate_trial_cap_per_epoch]:
            p01, p12, p02 = float(t["tau_01_pred"]), float(t["tau_12_pred"]), float(t["tau_02_pred"])
            if min(abs(p01), abs(p12), abs(p02)) <= ridge_mask_us:
                continue
            f1 = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18 * fD_span, 0.38 * fD_span))
            f2 = float(-np.sign(f1) * rng.uniform(0.18 * fD_span, 0.38 * fD_span))
            a0 = np.array([0.0, 0.0, 1.0])
            a1 = np.array([p01, f1, 1.0])
            a2 = np.array([p02, f2, 1.0])
            if min(abs(a1[1] - a0[1]), abs(a2[1] - a1[1]), abs(a2[1] - a0[1])) <= fD_ridge_mask:
                continue
            n_gate_a_trials += 1

            # Gate A1: Pure flattened background null under full production SNR gate
            n01 = fast_measure_cross_term_2d(
                S_flat, tau_us, fD_mHz, a0, a1, tau_bounds, fD_bounds, d_tau, d_fD, global_bg_flat
            )
            n12 = (
                fast_measure_cross_term_2d(
                    S_flat, tau_us, fD_mHz, a1, a2, tau_bounds, fD_bounds, d_tau, d_fD, global_bg_flat
                )
                if n01 is not None
                else None
            )
            n02 = (
                fast_measure_cross_term_2d(
                    S_flat, tau_us, fD_mHz, a0, a2, tau_bounds, fD_bounds, d_tau, d_fD, global_bg_flat
                )
                if n12 is not None
                else None
            )
            if (
                n01 is not None
                and n12 is not None
                and n02 is not None
                and abs(n01["tau_meas"] - n02["tau_meas"]) >= dup_tol_us
                and abs(n01["tau_meas"] - n12["tau_meas"]) >= dup_tol_us
                and abs(n12["tau_meas"] - n02["tau_meas"]) >= dup_tol_us
                and min(abs(n01["tau_meas"]), abs(n12["tau_meas"]), abs(n02["tau_meas"])) > 2.0 * d_tau
            ):
                null_bg_flat.append(float((n01["tau_meas"] + n12["tau_meas"] - n02["tau_meas"]) * 1e3))
                null_bg_dt[0].append(float((n01["tau_meas"] - p01) * 1e3))
                null_bg_dt[1].append(float((n12["tau_meas"] - p12) * 1e3))
                null_bg_dt[2].append(float((n02["tau_meas"] - p02) * 1e3))

            # Gate A2: Unthresholded local window argmax across ALL empty background triangles
            u01 = measure_unthresholded_subpixel_tau(S_flat, tau_us, fD_mHz, p01, f1)
            u12 = measure_unthresholded_subpixel_tau(S_flat, tau_us, fD_mHz, p12, f2 - f1)
            u02 = measure_unthresholded_subpixel_tau(S_flat, tau_us, fD_mHz, p02, f2)
            if np.all(np.isfinite([u01, u12, u02])):
                null_bg_unthresh.append(float((u01 + u12 - u02) * 1e3))
                null_bg_unthresh_dt[0].append(float((u01 - p01) * 1e3))
                null_bg_unthresh_dt[1].append(float((u12 - p12) * 1e3))
                null_bg_unthresh_dt[2].append(float((u02 - p02) * 1e3))

            # Gate B: Exact-telescoping (delta === 0, psi === 0) synthetic injection onto S_flat & Sc
            th_rays = rng.uniform(-np.pi, np.pi, 3)
            legs = [
                (a1[0] - a0[0], a1[1] - a0[1], th_rays[1] - th_rays[0]),
                (a2[0] - a1[0], a2[1] - a1[1], th_rays[2] - th_rays[1]),
                (a2[0] - a0[0], a2[1] - a0[1], th_rays[2] - th_rays[0]),
            ]
            sig_t, sig_f = 1.2 * d_tau, 1.2 * d_fD
            for snr_mult, d_bucket, pd_bucket, ps_bucket in (
                (5.0, inj_snr5_flat, inj_snr5_phase_disc, inj_snr5_phase_sub2d),
                (50.0, inj_snr50_flat, inj_snr50_phase_disc, inj_snr50_phase_sub2d),
            ):
                S_inj = S_flat.copy()
                Sc_base_inj = Sc_base.copy() if Sc_base is not None else None
                for tp, fp, ph_true in legs:
                    ti = int(np.argmin(np.abs(tau_us - tp)))
                    fi = int(np.argmin(np.abs(fD_mHz - fp)))
                    t_sl = slice(max(0, ti - 8), min(len(tau_us), ti + 9))
                    f_sl = slice(max(0, fi - 8), min(len(fD_mHz), fi + 9))
                    TT, FF = np.meshgrid(tau_us[t_sl], fD_mHz[f_sl])
                    env_power = np.exp(-0.5 * (((TT - tp) / sig_t) ** 2 + ((FF - fp) / sig_f) ** 2))
                    S_inj[f_sl, t_sl] += snr_mult * env_power
                    if Sc_base_inj is not None:
                        # Amplitude envelope sqrt(power) in baseband complex spectrum with exact factorizable phase
                        Sc_base_inj[f_sl, t_sl] += np.sqrt(snr_mult) * bg_c_rms * np.sqrt(env_power) * np.exp(
                            1j * ph_true
                        )

                bg_inj = float(np.median(S_inj))
                s01 = fast_measure_cross_term_2d(
                    S_inj, tau_us, fD_mHz, a0, a1, tau_bounds, fD_bounds, d_tau, d_fD, bg_inj
                )
                s12 = (
                    fast_measure_cross_term_2d(
                        S_inj, tau_us, fD_mHz, a1, a2, tau_bounds, fD_bounds, d_tau, d_fD, bg_inj
                    )
                    if s01 is not None
                    else None
                )
                s02 = (
                    fast_measure_cross_term_2d(
                        S_inj, tau_us, fD_mHz, a0, a2, tau_bounds, fD_bounds, d_tau, d_fD, bg_inj
                    )
                    if s12 is not None
                    else None
                )
                if s01 is not None and s12 is not None and s02 is not None:
                    d_bucket.append(float((s01["tau_meas"] + s12["tau_meas"] - s02["tau_meas"]) * 1e3))
                    if Sc_base_inj is not None:
                        npad_t, npad_l, t_mid, l_mid, f_time, f_lam = grid_meta
                        Sc_inj = Sc_base_inj * np.exp(
                            -1j * 2.0 * np.pi * (f_time[:, None] * t_mid + f_lam[None, :] * l_mid)
                        )
                        ip01 = extract_phases_multi(Sc_inj, Sc_base_inj, grid_meta, s01)
                        ip12 = extract_phases_multi(Sc_inj, Sc_base_inj, grid_meta, s12)
                        ip02 = extract_phases_multi(Sc_inj, Sc_base_inj, grid_meta, s02)
                        p_d = wrap_closure(ip01[0], ip12[0], ip02[0])
                        p_s = wrap_closure(ip01[3], ip12[3], ip02[3])
                        if np.isfinite(p_d):
                            pd_bucket.append(p_d)
                        if np.isfinite(p_s):
                            ps_bucket.append(p_s)

    nu_med_mhz = float(np.median(real_freqs_mhz)) if real_freqs_mhz else 1376.4
    # Empirical SNR=5 complex envelope coherence from Gate B for calibrated subpixel phase bound
    env_coh_snr5 = (
        float(np.abs(np.mean(np.exp(1j * np.asarray(inj_snr5_phase_sub2d)))))
        if len(inj_snr5_phase_sub2d) > 0
        else 1.0
    )

    elapsed_s = float(time.perf_counter() - t_start)

    out = {
        "step": "069",
        "title": "Full-archive (1,391-epoch) detrended, dual-ridge-masked, non-duplicate J0437 re-extraction with 2D subpixel complex-plane phase interpolation",
        "flattening_method": "peak_masked_2D_separable_col_row_and_local_21x31_median_filter",
        "phase_interpolation_methods": [
            "discrete_argmax_pixel",
            "complex_patch_3x3_mean",
            "subpixel_2d_bilinear_complex_raw",
            "subpixel_2d_biquadratic_window_centered_complex",
        ],
        "n_catalog_closure_epochs": len(pe),
        "n_npz_epochs_loaded": n_loaded,
        "n_independent_ge5_epochs_loaded": n_indep_loaded,
        "n_epochs_with_ge1_clean_triplet": n_epochs_with_clean_triplet,
        "n_epochs_with_ge3_clean_triplets": len(real_flat_epoch_means),
        "median_frequency_mhz": nu_med_mhz,
        "runtime_seconds": elapsed_s,
        "validation_gates_on_flattened_spectra": {
            "gate_A_pure_background_null": {
                "n_background_trials": n_gate_a_trials,
                "false_positive_rate": float(len(null_bg_flat) / max(n_gate_a_trials, 1)),
                **summarize_delays(null_bg_flat),
                "mean_dt_legs_ns": [float(np.mean(x)) if x else None for x in null_bg_dt],
            },
            "gate_A2_unthresholded_background_gradient_null": {
                **summarize_delays(null_bg_unthresh),
                "mean_dt_legs_ns": [float(np.mean(x)) if x else None for x in null_bg_unthresh_dt],
            },
            "gate_B_exact_zero_injection_snr5": {
                **summarize_delays(inj_snr5_flat),
                "phase_discrete_argmax_rms_rad": float(np.sqrt(np.mean(np.square(inj_snr5_phase_disc))))
                if inj_snr5_phase_disc
                else None,
                "phase_subpixel_2d_complex_rms_rad": float(np.sqrt(np.mean(np.square(inj_snr5_phase_sub2d))))
                if inj_snr5_phase_sub2d
                else None,
                "phase_subpixel_2d_recovery_Rbar": env_coh_snr5,
                "phase_subpixel_2d_mean_rad": float(
                    np.angle(np.mean(np.exp(1j * np.asarray(inj_snr5_phase_sub2d))))
                )
                if inj_snr5_phase_sub2d
                else None,
            },
            "gate_B_exact_zero_injection_snr50": {
                **summarize_delays(inj_snr50_flat),
                "phase_discrete_argmax_rms_rad": float(np.sqrt(np.mean(np.square(inj_snr50_phase_disc))))
                if inj_snr50_phase_disc
                else None,
                "phase_subpixel_2d_complex_rms_rad": float(np.sqrt(np.mean(np.square(inj_snr50_phase_sub2d))))
                if inj_snr50_phase_sub2d
                else None,
                "phase_subpixel_2d_recovery_Rbar": float(
                    np.abs(np.mean(np.exp(1j * np.asarray(inj_snr50_phase_sub2d))))
                )
                if inj_snr50_phase_sub2d
                else None,
                "phase_subpixel_2d_mean_rad": float(
                    np.angle(np.mean(np.exp(1j * np.asarray(inj_snr50_phase_sub2d))))
                )
                if inj_snr50_phase_sub2d
                else None,
            },
        },
        "real_j0437_detrended_reextraction": {
            "all_clean_triplets_delay": {
                **summarize_delays(real_flat_deltas),
                "mean_dt_legs_ns": [float(np.mean(x)) if x else None for x in real_flat_dt],
            },
            "all_clean_triplets_delay_discrete_argmax": summarize_delays(real_flat_deltas_disc),
            "all_clean_triplets_phase": summarize_phases(
                real_phases_sub2d, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
            "all_clean_triplets_phase_subpixel_2d_biquadratic": summarize_phases(
                real_phases_sub2d, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
            "all_clean_triplets_phase_subpixel_2d_bilinear_raw": summarize_phases(
                real_phases_bilin, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
            "all_clean_triplets_phase_patch_3x3": summarize_phases(
                real_phases_patch3, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
            "all_clean_triplets_phase_discrete_argmax": summarize_phases(
                real_phases_disc, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
            "independent_1093_subset_delay": summarize_delays(indep_deltas),
            "independent_1093_subset_phase_subpixel_2d": summarize_phases(
                indep_phases_sub2d, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
            "independent_1093_subset_phase_discrete": summarize_phases(
                indep_phases_disc, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
            "epoch_level_delay": summarize_delays(real_flat_epoch_means),
            "epoch_level_phase": summarize_phases(
                real_epoch_phases_sub2d, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
            "epoch_level_phase_discrete_argmax": summarize_phases(
                real_epoch_phases_disc, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
            "high_snr_ge6_delay": summarize_delays(real_hi_deltas),
            "high_snr_ge6_phase_subpixel_2d": summarize_phases(
                real_hi_phases_sub2d, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
            "high_snr_ge6_phase_discrete": summarize_phases(
                real_hi_phases_disc, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
            "far_from_ridge_gt50ns_delay": summarize_delays(real_far_deltas),
            "far_from_ridge_gt50ns_phase": summarize_phases(
                real_far_phases_sub2d, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
            "far_from_ridge_gt50ns_phase_discrete": summarize_phases(
                real_far_phases_disc, nu_ref_mhz=nu_med_mhz, env_coherence=env_coh_snr5
            ),
        },
        "provenance": {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
