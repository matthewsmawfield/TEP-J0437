#!/usr/bin/env python3
"""STEP 071: NONZERO-INJECTION TRANSFER CALIBRATION

Canonical production implementation of the adversarial nonzero-injection
stress test for Step 069.

Tests whether the detrended J0437 re-extraction can recover deliberately
nonzero delay and phase closures, both when injected after flattening
(as in the existing Gate B) and when injected into the raw power spectrum
before the flattening operator is applied.
"""
import json, sys, time
from pathlib import Path
import numpy as np

REPO = Path('/Users/matthewsmawfield/www/Temporal Equivalence Principle/TEP-J0437')
sys.path.insert(0, str(REPO/'scripts/steps'))
import step_069_detrended_j0437_reextraction as s69
import step_003_closure_delays_final as s003

DATA_DIR = REPO/'data/secondary/j0437'
RESULTS = REPO/'results'
OUT = RESULTS/'step_071_nonzero_injection_transfer_calibration.json'


def angdiff(a, b):
    return float(np.angle(np.exp(1j*(a-b))))


def add_power_bump(S, tau_us, fD_mHz, tp, fp, amp_power, sig_t, sig_f):
    ti = int(np.argmin(np.abs(tau_us-tp)))
    fi = int(np.argmin(np.abs(fD_mHz-fp)))
    t_sl = slice(max(0,ti-8), min(len(tau_us),ti+9))
    f_sl = slice(max(0,fi-8), min(len(fD_mHz),fi+9))
    TT,FF = np.meshgrid(tau_us[t_sl], fD_mHz[f_sl])
    env = np.exp(-0.5*(((TT-tp)/sig_t)**2 + ((FF-fp)/sig_f)**2))
    S[f_sl,t_sl] += amp_power*env
    return env


def measure_triplet(S, tau_us, fD_mHz, a0,a1,a2,bounds,d_tau,d_fD,bg):
    tau_bounds,fD_bounds=bounds
    c01=s69.fast_measure_cross_term_2d(S,tau_us,fD_mHz,a0,a1,*tau_bounds,*fD_bounds,d_tau,d_fD,bg) if False else None
    # The above starred form is only for readability; call explicitly below.
    c01=s69.fast_measure_cross_term_2d(S,tau_us,fD_mHz,a0,a1,tau_bounds,fD_bounds,d_tau,d_fD,bg)
    if c01 is None: return None
    c12=s69.fast_measure_cross_term_2d(S,tau_us,fD_mHz,a1,a2,tau_bounds,fD_bounds,d_tau,d_fD,bg)
    if c12 is None: return None
    c02=s69.fast_measure_cross_term_2d(S,tau_us,fD_mHz,a0,a2,tau_bounds,fD_bounds,d_tau,d_fD,bg)
    if c02 is None: return None
    return c01,c12,c02,float((c01['tau_meas']+c12['tau_meas']-c02['tau_meas'])*1e3)


def circ_stats(vals, truth):
    vals=np.asarray(vals,float)
    vals=vals[np.isfinite(vals)]
    if len(vals)==0: return {'n':0}
    err=np.array([angdiff(v,truth) for v in vals])
    z=np.mean(np.exp(1j*err))
    return {'n':int(len(vals)),'mean_error_rad':float(np.angle(z)),'Rbar_error':float(abs(z)),
            'rms_error_rad':float(np.sqrt(np.mean(err**2))),
            'frac_abs_err_lt_0p2':float(np.mean(np.abs(err)<0.2)),
            'frac_abs_err_lt_0p5':float(np.mean(np.abs(err)<0.5))}


def lin_stats(vals, truth):
    vals=np.asarray(vals,float); vals=vals[np.isfinite(vals)]
    if len(vals)==0: return {'n':0}
    err=vals-truth
    return {'n':int(len(vals)),'mean_error_ns':float(np.mean(err)),'median_error_ns':float(np.median(err)),
            'std_error_ns':float(np.std(err,ddof=1)) if len(err)>1 else 0.0,
            'frac_abs_err_lt_1ns':float(np.mean(np.abs(err)<1.0)),
            'frac_abs_err_lt_2ns':float(np.mean(np.abs(err)<2.0)),
            'mean_recovered_ns':float(np.mean(vals))}


def main():
    t0=time.perf_counter()
    pe=json.loads((RESULTS/'step_003_closure_final_per_epoch_j0437.json').read_text())
    rng=np.random.default_rng(90437)
    # Evenly sample the archive; enough to test pipeline behaviour without rerunning all 1391 epochs.
    idxs=np.linspace(0,len(pe)-1,120,dtype=int)
    rec=[]
    phase_rec=[]
    rawscale=[]
    nload=0; ntrials=0
    for idx in idxs:
        ep=pe[int(idx)]; ename=ep['epoch']
        npz=DATA_DIR/f'{ename}.npz'
        if not npz.exists():
            m=list(DATA_DIR.glob(f"{ename.replace('_secondary','')}*.npz")); npz=m[0] if m else None
        if npz is None or not npz.exists(): continue
        try:
            with np.load(npz,allow_pickle=False) as z:
                S_raw=z['secondary'].astype(float)
                tau_us=z['tau_us'].astype(float); fD_mHz=z['fD_mHz'].astype(float)
                arclets=z['arclets'].astype(float) if 'arclets' in z else None
                Sc_raw=z['secondary_complex'].copy() if 'secondary_complex' in z else None
                phase_pd=bool(z['phase_postdarkened']) if 'phase_postdarkened' in z else False
        except Exception:
            continue
        if S_raw.shape==(len(tau_us),len(fD_mHz)):
            S_raw=S_raw.T
            if Sc_raw is not None and Sc_raw.shape==(len(tau_us),len(fD_mHz)): Sc_raw=Sc_raw.T
        if S_raw.shape!=(len(fD_mHz),len(tau_us)) or arclets is None or len(arclets)<3: continue
        nload+=1
        S_flat=s69.flatten_secondary_spectrum(S_raw)
        global_bg_flat=float(np.median(S_flat))
        Sc,Sc_base,grid_meta=s69.prepare_complex_spectra(Sc_raw,phase_pd)
        tau_bounds=(float(np.min(tau_us)),float(np.max(tau_us)))
        fD_bounds=(float(np.min(fD_mHz)),float(np.max(fD_mHz)))
        d_tau=float(np.median(np.abs(np.diff(tau_us)))); d_fD=float(np.median(np.abs(np.diff(fD_mHz))))
        sig_t,sig_f=1.2*d_tau,1.2*d_fD
        ridge_mask_us=max(5*d_tau,0.020); fD_ridge_mask=max(3*d_fD,0.05)
        fD_span=fD_bounds[1]-fD_bounds[0]
        # one randomized valid geometry per epoch, anchored on catalogue delays
        for t in ep.get('triplets',[]):
            i0,i1,i2=t['triplet']
            if max(i0,i1,i2)>=len(arclets): continue
            aa0,aa1,aa2=arclets[i0],arclets[i1],arclets[i2]
            p01=float(aa1[0]-aa0[0]); p12=float(aa2[0]-aa1[0]); p02=float(aa2[0]-aa0[0])
            if min(abs(p01),abs(p12),abs(p02))<=ridge_mask_us: continue
            f1=float(rng.choice([-1.0,1.0])*rng.uniform(0.18*fD_span,0.38*fD_span))
            f2=float(-np.sign(f1)*rng.uniform(0.18*fD_span,0.38*fD_span))
            if min(abs(f1),abs(f2-f1),abs(f2))<=fD_ridge_mask: continue
            a0=np.array([0.0,0.0,1.0]); a1=np.array([p01,f1,1.0]); a2=np.array([p02,f2,1.0])
            ntrials+=1
            # Delay closure injections. Test both concentrated leg12 displacement and a
            # distributed realization whose per-leg offsets remain well inside the search window.
            for delta_ns in (-2.5,-5.0,-10.0):
                delta_us=delta_ns/1000.0
                geometries={
                    # concentrated: all closure in leg12 (stressful, but can hit search edge at 10 ns)
                    'concentrated':[(p01,f1),(p12+delta_us,f2-f1),(p02,f2)],
                    # distributed: closure = e01+e12-e02 while no leg carries the full displacement
                    'distributed':[(p01+delta_us/3.0,f1),(p12+delta_us/3.0,f2-f1),(p02-delta_us/3.0,f2)],
                }
                for realization,legs in geometries.items():
                    for snr in (5.0,50.0):
                        # A. existing post-flattening validation route
                        Si=S_flat.copy()
                        for tp,fp in legs:
                            add_power_bump(Si,tau_us,fD_mHz,tp,fp,snr,sig_t,sig_f)
                        out=measure_triplet(Si,tau_us,fD_mHz,a0,a1,a2,(tau_bounds,fD_bounds),d_tau,d_fD,float(np.median(Si)))
                        base={'route':'postflat','realization':realization,'delta_true_ns':delta_ns,'snr':snr,'attempted':1}
                        if out:
                            c01,c12,c02,dm=out
                            base.update({'meas_ns':dm,'snr_legs':[c01['snr'],c12['snr'],c02['snr']],'valid':1})
                        rec.append(base)
                        # B. adversarial raw-then-flattened route. Amplitude normalized by raw global median,
                        # the closest scaling analogue of the existing post-flat injection.
                        Sr=S_raw.copy()
                        raw_amp=snr*float(np.median(S_raw))
                        for tp,fp in legs:
                            add_power_bump(Sr,tau_us,fD_mHz,tp,fp,raw_amp,sig_t,sig_f)
                        Srflat=s69.flatten_secondary_spectrum(Sr)
                        out=measure_triplet(Srflat,tau_us,fD_mHz,a0,a1,a2,(tau_bounds,fD_bounds),d_tau,d_fD,float(np.median(Srflat)))
                        base={'route':'raw_then_flat','realization':realization,'delta_true_ns':delta_ns,'snr':snr,'attempted':1}
                        if out:
                            c01,c12,c02,dm=out
                            base.update({'meas_ns':dm,'snr_legs':[c01['snr'],c12['snr'],c02['snr']],'valid':1})
                            rawscale.append({'snr_target':snr,'snr_meas_median':float(np.median([c01['snr'],c12['snr'],c02['snr']]))})
                        rec.append(base)
            # Nonzero phase closure injection, postflat complex route. Put all closure in leg12.
            if Sc_base is not None:
                for psi_true in (np.pi/3.0, 2.0*np.pi/3.0):
                    th=rng.uniform(-np.pi,np.pi,3)
                    # telescope baseline plus a physical non-telescoping correction on leg12
                    ph01=th[1]-th[0]
                    ph12=th[2]-th[1]+psi_true
                    ph02=th[2]-th[0]
                    for snr in (5.0,50.0):
                        Scbi=Sc_base.copy()
                        for tp,fp,ph in ((p01,f1,ph01),(p12,f2-f1,ph12),(p02,f2,ph02)):
                            ti=int(np.argmin(np.abs(tau_us-tp))); fi=int(np.argmin(np.abs(fD_mHz-fp)))
                            t_sl=slice(max(0,ti-8),min(len(tau_us),ti+9)); f_sl=slice(max(0,fi-8),min(len(fD_mHz),fi+9))
                            TT,FF=np.meshgrid(tau_us[t_sl],fD_mHz[f_sl])
                            env=np.exp(-0.5*(((TT-tp)/sig_t)**2+((FF-fp)/sig_f)**2))
                            bgc=float(np.median(np.abs(Sc_base)))
                            Scbi[f_sl,t_sl]+=np.sqrt(snr)*bgc*np.sqrt(env)*np.exp(1j*ph)
                        # measure positions on corresponding postflat power injection
                        Si=S_flat.copy()
                        for tp,fp in ((p01,f1),(p12,f2-f1),(p02,f2)):
                            add_power_bump(Si,tau_us,fD_mHz,tp,fp,snr,sig_t,sig_f)
                        out=measure_triplet(Si,tau_us,fD_mHz,a0,a1,a2,(tau_bounds,fD_bounds),d_tau,d_fD,float(np.median(Si)))
                        if not out: continue
                        c01,c12,c02,_=out
                        npad_t,npad_l,t_mid,l_mid,f_time,f_lam=grid_meta
                        Sc_inj=Scbi*np.exp(-1j*2*np.pi*(f_time[:,None]*t_mid+f_lam[None,:]*l_mid))
                        p1=s69.extract_phases_multi(Sc_inj,Scbi,grid_meta,c01)[3]
                        p2=s69.extract_phases_multi(Sc_inj,Scbi,grid_meta,c12)[3]
                        p3=s69.extract_phases_multi(Sc_inj,Scbi,grid_meta,c02)[3]
                        psi=s69.wrap_closure(p1,p2,p3)
                        if np.isfinite(psi):
                            phase_rec.append({'psi_true_rad':float(psi_true),'snr':snr,'meas_rad':psi})
            break
    # aggregate, preserving invalid/attempted injections rather than only successful detections
    agg={}
    for route in ('postflat','raw_then_flat'):
        for realization in ('concentrated','distributed'):
            for delta in (-2.5,-5.0,-10.0):
                for snr in (5.0,50.0):
                    rows=[r for r in rec if r['route']==route and r['realization']==realization and r['delta_true_ns']==delta and r['snr']==snr]
                    vals=[r['meas_ns'] for r in rows if 'meas_ns' in r]
                    key=f'{route}_{realization}_delta_{delta:g}_snr{snr:g}'
                    agg[key]=lin_stats(vals,delta)
                    agg[key]['attempted']=len(rows)
                    agg[key]['valid_measurements']=len(vals)
                    agg[key]['acceptance_rate']=float(len(vals)/len(rows)) if rows else 0.0
    pagg={}
    for psi in (np.pi/3.0,2*np.pi/3.0):
        for snr in (5.0,50.0):
            vals=[r['meas_rad'] for r in phase_rec if abs(r['psi_true_rad']-psi)<1e-9 and r['snr']==snr]
            pagg[f'phase_psi_{psi:.3f}_snr{snr:g}']=circ_stats(vals,psi)
    scale={}
    for snr in (5.0,50.0):
        vals=[x['snr_meas_median'] for x in rawscale if x['snr_target']==snr]
        scale[str(snr)]={'n':len(vals),'median_measured_flat_snr':float(np.median(vals)) if vals else None,
                         'q10_q90':[float(x) for x in np.quantile(vals,[.1,.9])] if vals else None}
    out={'n_epochs_loaded':nload,'n_geometries':ntrials,'runtime_seconds':time.perf_counter()-t0,
         'delay_recovery':agg,'phase_recovery':pagg,'raw_injection_snr_scaling':scale,
         'interpretation':'errors are recovered minus true; large attenuation or high invalidity means the estimator/validation is signal-blind'}
    OUT.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    main()
