"""LO strong widths of K+ -> pi+ pi0 a and K_L -> pi0 pi0 a (GeV units).

Amplitudes derive from scripts/derive_kplus_pi_pi_alp_generic_pi0.py and
scripts/derive_k0_pi0_pi0_alp.py (see memory/alp/three-pseudoscalar/
kplus-piplus-pi0-alp-lo.md and k0-pi0-pi0-alp-lo.md). Tree level, O(1/f_a),
no weak vertices. m_{K0}^2=B_0(m_s+m_d) at LO is replaced by the PDG K0 mass.
All final particles are labelled (1,2,3)=(pi, pi0, a); amplitudes are written
in the Mandelstam variables s12=(p1+p2)^2 and s23=(p2+p3)^2, and the width is
a double integral over them.
"""
import numpy as np
from ...constants import fpi, epsilonKaon, phiepsilonKaon, mK, mpi0, mpi_pm, mKL
from ...chiPT.pseudoscalar_diag import fit_results, cqA
from ...common import kallen
from ...rge import ALPcouplings
from ...biblio import citations

F_PI = fpi/2**0.5  # GeV; project normalisation f_pi ~ 93 MeV (tr(l_i l_j)=2 delta_ij)
M_K0 = fit_results['B0md'] + fit_results['B0ms']           # LO chiral prediction, not physical mass
EPS_K = epsilonKaon*np.exp(1j*phiepsilonKaon)

def _integral(amp2, M, m1, m2, m3, order=32):
    """Integral of amp2(s12, s23) over the Dalitz region (no 1/S, no prefactor)."""
    lo, hi = (m1+m2)**2, (M-m3)**2
    if hi <= lo:
        return 0.0
    x, w = np.polynomial.legendre.leggauss(order)
    theta = 0.25*np.pi*(x+1)                  # s12 = lo+(hi-lo) sin^2(theta)
    s12 = lo + (hi-lo)*np.sin(theta)**2
    ds12 = (hi-lo)*np.sin(2*theta)*0.25*np.pi*w
    mid = (m2**2+m3**2 + (s12+m2**2-m1**2)*(M**2-s12-m3**2)/(2*s12))
    half = np.sqrt(np.maximum(kallen(s12, m1**2, m2**2)
                              * kallen(M**2, s12, m3**2), 0))/(2*s12)
    s23 = mid[:, None] + half[:, None]*x[None, :]
    values = amp2(s12[:, None], s23)
    return float(np.sum(ds12*np.sum(w[None, :]*half[:, None]*values, axis=1)))


def _width(amp2, M, m1, m2, m3, symmetry, order=32):
    return _integral(amp2, M, m1, m2, m3, order)/(symmetry*256*np.pi**3*M**3)


def _alp_dot_momenta(s12, s23, M, m1, m2, ma):
    s13 = M**2 + m1**2 + m2**2 + ma**2 - s12 - s23
    return (s13-m1**2-ma**2)/2, (s23-m2**2-ma**2)/2     # q.p1, q.p2


def kplus_pipi0_amplitude(s12, s23, c_ds, ma, fa, d_u, d_d, d_s):
    """M(K+ -> pi+(p1) pi0(p2) a(q)); depends on c_sd = conj(c_ds)."""
    c_sd = np.conj(c_ds)
    qp1, qp2 = _alp_dot_momenta(s12, s23, mK, mpi_pm, mpi0, ma)
    d_u, d_d, d_s = np.diag(fit_results['lam_pi0'])
    return (M_K0**2*c_sd/(fa*F_PI*(M_K0**2-ma**2))
            * (d_d*qp1 + d_u*qp2 - d_s*(qp1+qp2+ma**2)))


def kl_pi0pi0_amplitude(s12, s23, c_ds, ma, fa, d_u, d_d, d_s):
    """M(K_L -> pi0(p1) pi0(p2) a(q)) with complex eps_K (chiral-field phases)."""
    c_sd = np.conj(c_ds)
    qp1, qp2 = _alp_dot_momenta(s12, s23, mKL, mpi0, mpi0, ma)
    F = (d_d-d_s)**2*(qp1+qp2) - 2*d_d*d_s*ma**2
    coupling = (1+EPS_K)*c_sd + (1-EPS_K)*c_ds
    return (coupling/(2*np.sqrt(1+abs(EPS_K)**2))
            * M_K0**2*F/(fa*F_PI*(M_K0**2-ma**2)))


def kplus_pipi0_width(ma, couplings: ALPcouplings, fa):
    """Gamma(K+ -> pi+ pi0 a) in GeV; c_ds may be complex, fa in GeV."""
    citations.register_inspire('Alda:2026nrd')
    if mK < 2*mpi0 + ma:
        return 0.0
    c_ds = cqA(couplings)[1,2]
    if c_ds == 0.0:
        return 0.0
    d_u, d_d, d_s = np.diag(fit_results['lam_pi0'])
    amp2 = lambda s12, s23: abs(kplus_pipi0_amplitude(s12, s23, c_ds, ma, fa, d_u, d_d, d_s))**2
    return _width(amp2, mK, mpi_pm, mpi0, ma, 1)


def kl_pi0pi0_width(ma, couplings: ALPcouplings, fa):
    """Gamma(K_L -> pi0 pi0 a) in GeV; includes the 1/2 identical-pion factor."""
    citations.register_inspire('Alda:2026nrd')
    if mKL < mpi0 + mpi_pm + ma:
        return 0.0
    c_ds = cqA(couplings)[1,2]
    if c_ds == 0.0:
            return 0.0
    d_u, d_d, d_s = np.diag(fit_results['lam_pi0'])
    amp2 = lambda s12, s23: abs(kl_pi0pi0_amplitude(s12, s23, c_ds, ma, fa, d_u, d_d, d_s))**2
    return _width(amp2, mK, mpi0, mpi0, ma, 2)

def _neutral_kaon_pipi_amplitude(s12, s23, c_ds, ma, fa, sign):
    """M(K_{L,S} -> pi+(p1) pi-(p2) a(q)); sign=+1 for K_L, -1 for K_S.

    Chiral-field phases (CP K0 = -K0bar), K_{L,S} = N[(1+eps)K0 +- (1-eps)K0bar].
    """
    c_sd = np.conj(c_ds)
    qp1, qp2 = _alp_dot_momenta(s12, s23, mKL, mpi_pm, mpi_pm, ma)
    return (M_K0**2/(fa*F_PI*np.sqrt(1+abs(EPS_K)**2)*(M_K0**2-ma**2))
            * ((1+EPS_K)*c_sd*qp2 + sign*(1-EPS_K)*c_ds*qp1))


def kl_pipi_amplitude(s12, s23, c_ds, ma, fa):
    return _neutral_kaon_pipi_amplitude(s12, s23, c_ds, ma, fa, +1)


def ks_pipi_amplitude(s12, s23, c_ds, ma, fa):
    return _neutral_kaon_pipi_amplitude(s12, s23, c_ds, ma, fa, -1)


def kl_pipi_width(ma, couplings: ALPcouplings, fa):
    """Gamma(K_L -> pi+ pi- a) in GeV (strong LO vertex only)."""
    citations.register_inspire('Alda:2026nrd')
    if mKL < 2 * mpi_pm + ma:
        return 0.0
    c_ds = cqA(couplings)[1,2]
    if c_ds == 0.0:
            return 0.0
    amp2 = lambda s12, s23: abs(kl_pipi_amplitude(s12, s23, c_ds, ma, fa))**2
    return _width(amp2, mKL, mpi_pm, mpi_pm, ma, 1)


def ks_pipi_width(ma, couplings: ALPcouplings, fa):
    """Gamma(K_S -> pi+ pi- a) in GeV (strong LO vertex only)."""
    citations.register_inspire('Alda:2026nrd')
    if mKL < 2 * mpi_pm + ma:
        return 0.0
    c_ds = cqA(couplings)[1,2]
    if c_ds == 0.0:
            return 0.0
    amp2 = lambda s12, s23: abs(ks_pipi_amplitude(s12, s23, c_ds, ma, fa))**2
    return _width(amp2, mKL, mpi_pm, mpi_pm, ma, 1)
