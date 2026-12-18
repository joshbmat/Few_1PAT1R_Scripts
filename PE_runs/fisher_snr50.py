'''
Fisher matrix at the injection of a PE config, with the set-up of PE_response.py.

Usage (in lisatools.sif, with /home/ucl/cp3/bdepoort/LISA bound):
    python fisher_snr50.py --config config/test_inj_1PA_rec_1PA_eps3_Ollie.yaml

Mirrors the PE likelihood:
- Recovery waveform model (Circ1PAT1R, with the config's evolve_chi1 / include_1PA_amps)
  at the injected parameters.
- 2nd generation XYZ TDI from lisatools.response, same settings 
- Full 3x3 XYZ cross-spectral matrix from the Mojito light noise brick
- d_L rescaled to arrive at SNR=50
'''

import argparse
import json
import logging
import os

import cupy as cp
import h5py
import numpy as np
from few.waveform import Circ1PAT1R

from lisaconstants import ASTRONOMICAL_YEAR
from lisaorbits import OEMOrbits
from lisatools.detector import Orbits
from lisatools.response import TDIConfig
from scipy.signal.windows import tukey

from src.io import param_load
from src.noise import _interp_covariance, load_mojito_xyz_covariance
from stableemrifisher.fisher import StableEMRIFisher

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("fisher_snr50")

LISA_DIR = os.environ.get("LISA_DIR", "/home/ucl/cp3/bdepoort/LISA")
FMIN = 1e-5  

# config names -> StableEMRIFisher names, in the order FEW expects them
SEF_NAMES = {
    "M": "m1", "mu": "m2", "a": "a", "p0": "p0", "e0": "e0", "x_I0": "xI0",
    "d_L": "dist", "theta_S": "qS", "phi_S": "phiS", "theta_K": "qK",
    "phi_K": "phiK", "Phi_phi0": "Phi_phi0", "Phi_theta0": "Phi_theta0",
    "Phi_r0": "Phi_r0",
}

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True, help="PE YAML config.")
parser.add_argument("--noise-file", default=os.path.join(
    LISA_DIR, "NOISE_731d_2.5s_L1_source0_0_20251206T220508924302Z.h5"))
parser.add_argument("--orbit-file", default=os.path.join(
    LISA_DIR, "esa-trailing-orbits-mojito_validation_test_2.h5"))
parser.add_argument("--outdir", default=None,
                    help="Default: PE_runs/fisher_snr50/<Sampler.name>.")
parser.add_argument("--der-order", type=int, default=4)
parser.add_argument("--ndelta", type=int, default=8)
args = parser.parse_args()

# Load parameters
cfg = param_load(args.config)
emri = cfg["Injection"]["EMRI"]
rec = cfg["Recovery"]["Waveform"]
resp = cfg["Response"]
if rec["model"] != "1PAT1R":
    raise ValueError(f"Recovery model {rec['model']!r}: this script handles 1PAT1R only.")
if float(emri.get("z", 0.0) or 0.0) != 0.0:
    raise ValueError("Config has a non-zero z; masses must be detector-frame (as in PE_response.py).")
snr_target = float(cfg["Injection"]["Waveform"]["SNR"])

name = cfg["Sampler"]["name"]
home = os.path.dirname(os.path.abspath(__file__))
outdir = args.outdir or os.path.join(home, "fisher_snr50", name)
os.makedirs(outdir, exist_ok=True)

# ---------------- timing, as in PE_response.py ----------------
with h5py.File(args.noise_file, "r") as f:
    t0_l1 = float(f["tdis/sampling"].attrs["t0"])
    mojito_dt = float(f["tdis/sampling"].attrs["dt"])
    central_freq = float(f.attrs["laser_frequency"])

DT = float(rec["dt"])
offset = float(resp["offset"])
n_delay = int(resp["n_samples_delay"])
T_response = float(rec["T"]) + (2 * offset + 2 * n_delay * DT) / ASTRONOMICAL_YEAR
t_init = t0_l1 - n_delay * mojito_dt - offset
t0_orbits = float(OEMOrbits.from_included("esa-trailing").t_start) + 10.0
logger.info(f"t0_L1={t0_l1}, t_init={t_init}, T_response={T_response} yr")

# ---------------- noise: XYZ cross-spectral matrix ----------------
noise_freqs, xyz_cov = load_mojito_xyz_covariance(args.noise_file, central_freq)


NOTCH_TOL = 1e-8     # bins whose coherence matrix has min eigenvalue <= this are masked
NOTCH_SCALE = 1e30   # masked bins get NOTCH_SCALE * max PSD on the diagonal: no weight
_csd_cache = {}


def _notch_mask(cov, chunk=1_000_000):
    """True where the (N_f, 3, 3) interpolated CSD is not positive definite.

    Tested on the coherence matrix S_ij / sqrt(S_ii S_jj), as SEF whitens it.
    The cubic spline of the Mojito estimate undershoots around the TDI notches
    (deepest at c/2L ~ 0.06 Hz), giving negative PSDs there.
    """
    diag = np.real(np.diagonal(cov, axis1=1, axis2=2))      # (N_f, 3)
    bad = np.any(diag <= 0.0, axis=1)
    for s in range(0, len(cov), chunk):
        sl = slice(s, s + chunk)
        ok = ~bad[sl]
        d = 1.0 / np.sqrt(diag[sl][ok])
        coh = cov[sl][ok] * d[:, :, None] * d[:, None, :]
        coh = 0.5 * (coh + np.conj(coh.transpose(0, 2, 1)))
        idx = np.flatnonzero(ok) + s
        bad[idx] = np.linalg.eigvalsh(coh)[:, 0] <= NOTCH_TOL
    return bad


def noise_csd(f, **kwargs):
    """(3, 3, N_f) one-sided CSD; outside the estimate's grid it is held constant.

    Bins where the interpolated matrix is not positive definite are treated as
    notches: replaced by a huge diagonal, so they carry no weight. The PE
    likelihood (build_inv_covariance) inverts these bins unchecked.
    """
    key = (len(f), float(f[0]), float(f[-1]))
    if key in _csd_cache:
        return _csd_cache[key]
    f_clip = np.clip(f, noise_freqs[0], noise_freqs[-1])
    cov = _interp_covariance(noise_freqs, xyz_cov, f_clip)     # (N_f, 3, 3)
    bad = _notch_mask(cov)
    if bad.any():
        big = NOTCH_SCALE * np.max(np.real(np.diagonal(cov[~bad], axis1=1, axis2=2)))
        cov[bad] = big * np.eye(3)
        fb = np.asarray(f)[bad]
        in_band = fb >= FMIN
        logger.info(f"Noise: masked {bad.sum()} non-positive-definite bins "
                    f"({in_band.sum()} at f >= {FMIN:g} Hz), "
                    f"f in [{fb[in_band].min() if in_band.any() else np.nan:.6g}, "
                    f"{fb[in_band].max() if in_band.any() else np.nan:.6g}] Hz")
    out = cp.asarray(np.ascontiguousarray(cov.transpose(1, 2, 0)))
    _csd_cache.clear()
    _csd_cache[key] = out
    return out


# ---------------- waveform + response ----------------
orbits = Orbits(filename=args.orbit_file, force_backend="cuda12x",
                linear_interp_setup=True, t0=t0_orbits)

sef = StableEMRIFisher(
    waveform_class=Circ1PAT1R,
    waveform_class_kwargs=dict(
        inspiral_kwargs={**(rec.get("inspiral_kwargs") or {}),
                         "evolve_primary": bool(rec["evolve_chi1"])},
        amplitude_kwargs={**(rec.get("amplitude_kwargs") or {}),
                          "zero_PA_amps_only": not bool(rec["include_1PA_amps"])},
        sum_kwargs={"pad_output": True, **(rec.get("summation_kwargs") or {})},
    ),
    waveform_generator_kwargs=dict(frame="detector", return_list=False),
    ResponseWrapper="lisatools",
    ResponseWrapper_kwargs=dict(
        Tobs=T_response,
        dt=DT,
        index_lambda=8,  # phiS; chi2 is appended after Phi_r0 by SEF
        index_beta=7,    # qS
        t0=t_init,
        t_buffer=float(resp["t_buffer"]),
        flip_hx=bool(resp["flip_hx"]),
        is_ecliptic_latitude=bool(resp["is_ecliptic_latitude"]),
        remove_garbage=False,
        force_backend="cuda12x",
        orbits=orbits,
        order=int(resp["order"]),
        tdi=TDIConfig(resp["tdi_gen"]),
        tdi_chan=resp["tdi_chan"],
    ),
    noise_model=noise_csd,
    noise_kwargs={},
    deriv_type="stable",
    use_gpu=True,
    # the response sets T itself, so SEF's plunge chop would not reach the waveform;
    # the PE likelihood does not chop either
    plunge_check=False,
)

wave_params = {SEF_NAMES[k]: float(emri[k]) for k in SEF_NAMES}
chi2 = float(emri["chi2"])

# ---------------- window and SNR rescaling ----------------
h_ref = sef.derivative.generate(*wave_params.values(), chi2, T=T_response, dt=DT)
nonzero = cp.where(cp.any(h_ref != 0.0, axis=0))[0]
n_inj = int(nonzero[-1]) + 1 if nonzero.size else h_ref.shape[1]
window = cp.zeros(h_ref.shape[1])
window[:n_inj] = cp.asarray(tukey(n_inj, alpha=0.01))
del h_ref

snr_ref = sef.compute_snr(*wave_params.values(), chi2, window=window, fmin=FMIN,
                          use_gpu=True, T=T_response, dt=DT)
# signal content around the TDI notches, where the PE likelihood's noise is ill-defined
F_NOTCH = 0.03  # Hz, ~c/4L, first notch of 2nd-generation XYZ
snr_hi = sef.compute_snr(*wave_params.values(), chi2, window=window, fmin=F_NOTCH,
                         use_gpu=True, T=T_response, dt=DT)
logger.info(f"SNR^2 fraction above {F_NOTCH} Hz: {(snr_hi / snr_ref)**2:.3e}")

d_L_ref = wave_params["dist"]
wave_params["dist"] = d_L_ref * snr_ref / snr_target
logger.info(f"SNR {snr_ref:.3f} at d_L={d_L_ref} Gpc -> d_L={wave_params['dist']:.6f} Gpc "
            f"for SNR {snr_target}")

# ---------------- Fisher matrix ----------------
# the parameters sampled in the PE run (fixed: x_I0, e0, Phi_theta0, Phi_r0)
param_names = ["m1", "m2", "a", "p0", "chi2", "dist", "qS", "phiS", "qK", "phiK", "Phi_phi0"]

fisher = sef(
    wave_params,
    add_param_args={"chi2": chi2},
    param_names=param_names,
    window=window,
    fmin=FMIN,
    der_order=args.der_order,
    Ndelta=args.ndelta,
    stability_plot=True,
    filename=outdir,
    stats_for_nerds=True,
)
snr = float(np.sqrt(sef.SNR2))
cov = np.linalg.inv(fisher)
sigma = np.sqrt(np.diag(cov))
truth = np.array([sef.wave_params[p] for p in param_names])

for p, v, s in zip(param_names, truth, sigma):
    logger.info(f"{p:9s} = {v:.10g} +/- {s:.3g}")
logger.info(f"SNR (Fisher waveform) = {snr:.3f}; positive definite: "
            f"{sef.fisher_check['positive_definite']}")

out = os.path.join(outdir, f"fisher_{name}_SNR{snr_target:g}.h5")
with h5py.File(out, "w") as f:
    f["fisher"], f["covariance"], f["injection"] = fisher, cov, truth
    f["param_names"] = np.array(param_names, dtype="S")
    f.attrs.update(
        config=os.path.abspath(args.config), noise_file=args.noise_file,
        orbit_file=args.orbit_file, SNR=snr, SNR_target=snr_target,
        SNR_at_reference=snr_ref, d_L_reference=d_L_ref,
        der_order=args.der_order, deltas=json.dumps(sef.deltas),
        wave_params=json.dumps(sef.wave_params),
    )
logger.info(f"Written {out}")
