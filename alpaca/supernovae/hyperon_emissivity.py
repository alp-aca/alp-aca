"""SN/PNS ALP emissivity from B1 -> B2 a hyperon transitions (Sigma->d ALP couplings).

Use:   from sn_hyperon_alp_emissivity import epsilon
       epsilon(cA_over_fa, cV_over_fa, ma, T)  # GeV^-1, GeV^-1, GeV, GeV -> {channel: erg/s/g}

Inputs: Alda:2026nrd Sec. V pointlike LO baryon couplings (memory/alp/baryon/
finite-mixing-baryon-couplings.md), Lambda = d_mu a/f_a  B2bar gamma^mu (c^V + c^A g5) B1;
Camalich et al. arXiv:2002.04623 Sec. III.D for the PNS model and emissivity
formula (their Eq. 13), generalised to m_a != 0 and to Sigma^0, Sigma^+.

Units: every dimensionful quantity is in GeV or a power of GeV (masses, momenta,
temperatures, chemical potentials, m_a in GeV; c/f_a in GeV^-1; densities in GeV^3;
widths in GeV; volume emission rates in GeV^5), except epsilon (erg s^-1 g^-1).

Assumptions:
* Only the sd entries of the ALP sources are on: c^{VS}_{ds}=c^{VS}_{sd} (input
  cV_over_fa, divided by f_a) and c^{AP}_{ds}=c^{AP}_{sd} (input cA_over_fa), real.
  Off-diagonal sources are traceless, so c_GA=0, there is no pi0/eta mixing, and
  M_a^{-1}(C)_{ds} = -m_K^2/(m_K^2-m_a^2) c^{AP}_{ds} with m_K^2 = B0 (m_d+m_s).
  Pole-normalisation correction O(f_pi^2/f_a^2) dropped.
* Free (non-interacting) finite-T Fermi gases n,p,Lambda,Sigma^{0,+,-},e,nu_e with
  chemical equilibrium mu_i = B_i mu_n + Q_i (mu_nu - mu_e); fixed baryon density,
  charge neutrality and lepton fraction Y_L.  Hyperon-nucleon interactions ignored.
* Spin-summed |M|^2 is parity-even, so V and A do not interfere in Gamma.
* ALP escapes freely (no trapping/absorption) and carries energy E_a.
"""

import functools

from ..constants import GammaLambda, GammaSigma0, GammaSigma_plus, me, mLambda, mneutron, mproton, mSigma0, mSigma_minus, mSigma_plus, hbarc_GeVnm, hbar_GeVps, e_C, c_nm_per_ps

from ..decays import branching_ratio
from ..rge import ALPcouplings
from ..decays.decays import canonical_transition, parse
from ..biblio import citations

decay_width_brayons = {
    "Lambda": GammaLambda,
    "Sigma0": GammaSigma0,
    "Sigma+": GammaSigma_plus,
}

import numpy as np
from scipy.optimize import fsolve

# ----------------------------------------------------------------- constants (GeV)
GEV_TO_ERG = e_C*1e16 #1.602176634e-3
HBARC_GEV_FM = hbarc_GeVnm *1e6# GeV fm
HBARC_GEV_CM = HBARC_GEV_FM * 1e-13  # GeV cm
HBAR_GEV_S = hbar_GeVps*1e-12  # GeV s
GEV_TO_G = 1e6 * e_C/c_nm_per_ps**2
NB_NUC = 0.16 * HBARC_GEV_FM**3  # 0.16 fm^-3 in GeV^3
M_NUCLEON_MASS_DENSITY = 0.5*(mproton+mneutron)  # GeV, converts n_B to a mass density
MASS = {
    "neutron": mneutron,
    "proton": mproton,
    "Lambda": mLambda,
    "Sigma0": mSigma0,
    "Sigma+": mSigma_plus,
    "Sigma-": mSigma_minus,
}
BARYON_Q = {"neutron": 0, "proton": 1, "Lambda": 0, "Sigma0": 0, "Sigma+": 1, "Sigma-": -1}

channels = ['Lambda -> alp neutron', 'Sigma0 -> alp neutron', 'Sigma+ -> alp proton']

# ----------------------------------------------------------------- PNS gas model
def fermi(x):
    return 0.5 * (1.0 - np.tanh(0.5 * x))


_GL_X, _GL_W = np.polynomial.legendre.leggauss(240)


def density(m, mu, T, g, pmax=3.0):
    """Particle minus antiparticle number density in GeV^3 of a free Fermi gas."""
    p = 0.5 * pmax * (_GL_X + 1)
    w = 0.5 * pmax * _GL_W
    e = np.sqrt(p**2 + m**2)
    integ = p**2 * (fermi((e - mu) / T) - fermi((e + mu) / T))
    return g / (2 * np.pi**2) * np.sum(w * integ)


def solve_equilibrium(T, nB, YL, species):
    """Chemical potentials (GeV) of the PNS gas at temperature T (GeV), baryon density
    nB (GeV^3) and lepton fraction YL."""

    def mus(v):
        mu_n, mu_e, mu_nu = v
        return {s: mu_n + BARYON_Q[s] * (mu_nu - mu_e) for s in species}, mu_e, mu_nu

    def eqs(v):
        mu, mu_e, mu_nu = mus(v)
        nbar = sum(density(MASS[s], mu[s], T, 2) for s in species)
        ncharge = sum(BARYON_Q[s] * density(MASS[s], mu[s], T, 2) for s in species)
        ne = density(me, mu_e, T, 2)
        nnu = density(0.0, mu_nu, T, 1)
        return [(nbar - nB) / nB, (ncharge - ne) / nB, ((ne + nnu) / nB - YL)]

    sol, info, ier, msg = fsolve(eqs, [0.98, 0.20, 0.15], full_output=True, xtol=1e-12)
    if ier != 1 or max(abs(np.array(eqs(sol)))) > 1e-8:
        raise RuntimeError(f"equilibrium solve failed: {msg}")
    mu, mu_e, mu_nu = mus(sol)
    return {
        "mu": mu,
        "mu_e": mu_e,
        "mu_nu": mu_nu,
        "nB": nB,
        "n": {s: density(MASS[s], mu[s], T, 2) for s in species},
    }


# ------------------------------------------------------------------ emissivity
def volume_emission_rate(initial, final, ma, couplings: ALPcouplings, fa, T, mu_i, mu_f, boltzmann=False, npts=200):
    """Energy emitted in ALPs per unit time and volume, Q, in GeV^5.

    Q = g_i int d^3p/(2pi)^3 f_i(E) (m1/E) Gamma
          * 1/(E+ - E-) int_{E-}^{E+} dE_f (E - E_f) [1 - f_f(E_f)],
    with E_a = E - E_f by energy conservation; the final-baryon lab energy is flat on
    [E-, E+] because the rest-frame decay is isotropic.  For ma=0 this is Eq. (13) of
    2002.04623 (their prefactor m_n^3 is m_1^3 here: boost of the initial-baryon frame).
    T, mu_i, mu_f in GeV.
    """
    m1, m2 = MASS[initial], MASS[final]
    process = initial + " -> " + final + " a"
    gamma = branching_ratio(process, ma, couplings, fa) * decay_width_brayons[initial]
    if gamma == 0.0:
        return 0.0
    lam = (m1**2 - (m2 + ma) ** 2) * (m1**2 - (m2 - ma) ** 2)
    kstar = np.sqrt(lam) / (2 * m1)
    estar = (m1**2 + m2**2 - ma**2) / (2 * m1)
    pmax = 2.5
    p = 0.5 * pmax * (_GL_X + 1)
    wp = 0.5 * pmax * _GL_W
    e = np.sqrt(p**2 + m1**2)
    ep = (e * estar + p * kstar) / m1  # E_f maximum
    em = (e * estar - p * kstar) / m1  # E_f minimum
    t, wt = np.polynomial.legendre.leggauss(npts)
    ef = 0.5 * (ep - em)[:, None] * (t[None, :] + 1) + em[:, None]
    wf = 0.5 * (ep - em)[:, None] * wt[None, :]
    f_f = fermi((ef - mu_f) / T)
    avg = np.sum(wf * (e[:, None] - ef) * (1 - f_f), axis=1) / (ep - em)
    f_i = np.exp(-(e - mu_i) / T) if boltzmann else fermi((e - mu_i) / T)
    integrand = 2 / (2 * np.pi**2) * p**2 * f_i * (m1 / e) * avg
    return float(gamma * np.sum(wp * integrand))


@functools.lru_cache(maxsize=32)
def _equilibrium(T, nB, YL, lambda_only_gas):
    """Cached PNS composition: chemical potentials (GeV) of all baryons, mass density (g/cm^3)."""
    species = ("n", "p", "Lambda") if lambda_only_gas else tuple(MASS)
    eq = solve_equilibrium(T, nB, YL, list(species))
    shift = eq["mu_nu"] - eq["mu_e"]
    mu = {s: eq["mu"].get(s, eq["mu"]["neutron"] + BARYON_Q[s] * shift) for s in MASS}
    rho = nB / HBARC_GEV_CM**3 * M_NUCLEON_MASS_DENSITY * GEV_TO_G
    return mu, rho


def energy_loss(process: str, ma: float, couplings: ALPcouplings, fa: float, T: float,
    nB: float =NB_NUC, YL: float=0.3, lambda_only_gas: bool = False, boltzmann: bool=False):
    """ALP energy-loss rate per unit mass of the PNS, erg s^-1 g^-1, per channel.

    Inputs
      process    : Baryonic decay, str
      ma         : ALP mass, GeV
      couplings  : ALPcouplings
      fa         : ALP decay constant, GeV
      T          : PNS temperature, GeV
    Keyword options
      nB (GeV^3), YL : baryon density (default 0.16 fm^-3) and lepton fraction
      lambda_only_gas : n,p,e,nu,Lambda only gas (the 2002.04623 setup; Sigma channels
                        are then still evaluated with mu_Sigma0 = mu_n, mu_Sigma+ = mu_p)
      boltzmann : Boltzmann instead of Fermi-Dirac initial hyperon distribution
    Returns
      dict {"Lambda->n a": eps, "Sigma0->n a": eps, "Sigma+->p a": eps}; zero for a
      channel when ma >= m_initial - m_final.
    """
    citations.register_inspire('Alda:2026nrd')
    citations.register_inspire('MartinCamalich:2020dfe')
    citations.register_inspire('Raffelt:1990yz')
    mu, rho = _equilibrium(float(T), float(nB), float(YL), bool(lambda_only_gas))
    mu_final = {"neutron": mu["neutron"], "proton": mu["proton"]}

    transition = canonical_transition(process)
    if transition not in channels:
        raise ValueError(f'Unknown baryonic cooling channel {transition}')
    ini, final = parse(transition)
    ini = ini[0]
    fin = final[1]

    q = volume_emission_rate(ini, fin, ma, couplings, fa, T, mu[ini], mu_final[fin], boltzmann=boltzmann)  # GeV^5
    q_cgs = q * GEV_TO_ERG / HBARC_GEV_CM**3 / HBAR_GEV_S  # erg s^-1 cm^-3
    return float(q_cgs / rho)
