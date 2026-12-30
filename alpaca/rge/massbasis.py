import numpy as np
from ..common import diagonalise_yukawas

def match_run_flavour(couplings, ma: float, basis: str, **kwargs):
    """Couplings at mu = ma for a flavour-changing process: basis='RL_below' below the EW scale, basis='massbasis_ew' above.

    Above the EW scale the couplings are run in the weak basis and then rotated to the fermion mass basis (the
    'massbasis_ew' basis of ALPcouplings is only defined exactly at the EW scale). Returns the charged-fermion
    left- and right-handed couplings, cG and cgamma as a mapping.
    """
    if basis != 'massbasis_ew':
        return couplings.match_run(ma, basis, **kwargs)
    cc = couplings.match_run(ma, 'derivative_above', **kwargs)
    rotations = diagonalise_yukawas(cc.yu, cc.yd, cc.ye)
    out = {'cgamma': cc['cB'] + cc['cW'], 'cG': cc['cG']}
    for f, left, right in (('u', 'cqL', 'cuR'), ('d', 'cqL', 'cdR'), ('e', 'clL', 'ceR')):
        UL, _, UR = rotations[f]
        out[f'c{f}L'] = np.asarray(UL).conj().T @ np.asarray(cc[left]) @ np.asarray(UL)
        out[f'c{f}R'] = np.asarray(UR).conj().T @ np.asarray(cc[right]) @ np.asarray(UR)
    return out
