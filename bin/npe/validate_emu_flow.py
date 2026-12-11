'''
validate_emu_flow.py: posterior predictive check of an emulator flow
q_phi(theta_NLB | cosmo, theta_HOD) trained by train_emu.py, against the rockstar+HOD
evaluation set. Same check as validate_nlb_flow.py --ppc, P0(k) only.

    python validate_emu_flow.py --study-name qphi.EMU.exp1.maf.emb [--trial best|N] [--n-ppc 50]

Needs webonx, so run it where ALPT runs. Three rows of data/nlb_flow_hod_evalset.hdf5 are
picked exactly as in validate_nlb_flow.py (low ngs, closest to fiducial, high ngs: the same
rows with the default arguments). For each, n_ppc theta'_NLB ~ q_phi(. | cosmo, theta_HOD) are
drawn at the cosmology and HOD parameters of the row -- the emulator never sees its spectra --
and run through CSbox_alpt (once per cosmology, same IC seed as validate_nlb_flow.py) +
CSbox_galaxy. P0(k) is measured as in hodalpt.stats.measure, without the bispectrum.

The flow is sampled as in hodalpt.priors.pip_cosmo_NLB, but at the theta_HOD of the row:
pip_cosmo_NLB draws its own theta_HOD from the HOD prior.

The default rows may be from cosmologies the emulator was trained on (the split is printed);
--test-cosmo picks the three rows among the held-out test cosmologies of train_emu.py.

Cached in <study>/ppc.<trial>.h5 (a rerun resumes, and only replots once complete, unless
--reselect) and plotted in <study>/ppc_p0.<trial>.png; with --test-cosmo, in
ppc_testcosmo.<trial>.h5 and ppc_p0_testcosmo.<trial>.png
'''
import argparse
import os
import time
import traceback

import h5py
import numpy as np
import torch

from npe_utils import gauss_to_nlb_theta
from validate_nlb_flow import (LBOX, NGRID, NGS_FID, NLB_KEYS, PPC_LABELS, SEED_GAL, SEED_IC, ZSNAP,
                               load_trial, plot_ppc_p0, run_alpt, select_x_hod)

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description='P0 posterior predictive check of an emulator flow trial')
    p.add_argument('--study-name', required=True)
    p.add_argument('--trial', default='best', help="trial number, or 'best' (lowest validation loss)")
    p.add_argument('--studies-dir', default=os.path.join(HERE, 'studies'))
    p.add_argument('--hod-evalset', default=os.path.join(HERE, 'data', 'nlb_flow_hod_evalset.hdf5'))
    p.add_argument('--n-ppc', type=int, default=50, help='theta_NLB samples simulated per row')
    p.add_argument('--test-cosmo', action='store_true',
                   help='pick the rows among the test cosmologies of train_emu.py')
    p.add_argument('--ngs-percentiles', type=float, nargs=2, default=[12.5, 87.5],
                   help='ngs percentiles of the low and high rows')
    p.add_argument('--ngs-fid', type=float, default=NGS_FID)
    p.add_argument('--kmax', type=float, default=0.4, help='kmax of the NLB flow (dashed line in the figure)')
    p.add_argument('--dm-root', default=None,
                   help='where the ALPT fields go, ~3 GB per cosmology (default: $SCRATCH/nlb_flow_ppc_dm, '
                        'shared with validate_nlb_flow.py, or <study>/ppc_dm without $SCRATCH)')
    p.add_argument('--reselect', action='store_true', help='redo the row selection even if the cache is complete')
    p.add_argument('--keep-dm', action='store_true', help='keep the ALPT fields once the PPC is cached')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def sample_emu(qphi, norm, cosmo, theta_hod, n, device):
    '''n theta_NLB ~ q_phi(. | cosmo, theta_hod) as full physical (n, 80) vectors, using the two
    transforms of x_norm.npz (see train_emu.py): z-scored condition in, Gaussianized theta out.'''
    n_hod = len(norm['mean']) - len(cosmo)       # the flow conditions on the first n_hod HOD parameters
    x = (np.concatenate([cosmo, theta_hod[:n_hod]]) - norm['mean']) / (norm['std'] + 1e-8)
    y = qphi.sample((n,), x=torch.tensor(x[None], dtype=torch.float32).to(device),
                    show_progress_bars=False).cpu().numpy()
    aidx = norm['active_idx']
    bounds80 = np.ones((80, 2))
    bounds80[aidx] = norm['bounds'].T
    theta80 = np.zeros((n, 80))
    theta80[:, aidx] = gauss_to_nlb_theta(y, aidx, bounds80, log_idx=aidx[norm['log_cols']])
    return theta80


def measure_p0(xyz):
    '''P0(k) with the choices of hodalpt.stats.measure (shot noise subtracted).'''
    from nbodykit.lab import ArrayCatalog, FFTPower
    cat = ArrayCatalog({'Position': xyz}, BoxSize=LBOX)
    poles = FFTPower(cat, mode='2d', Nmesh=256, dk=0.005, kmin=0.008, Nmu=10, los=[0, 0, 1], poles=[0]).poles
    return poles['k'], poles['power_0'].real - poles.attrs['shotnoise']


def simulate_p0(theta80, dm_dir, seed0, nk):
    '''CSbox_galaxy + P0 for each row of theta80 (n, 80) on the fields in dm_dir.
    Returns k, ngs (n,), p0 (n, nk); a sample whose bias model or measurement fails is NaN.'''
    from hodalpt.sims import alpt as CS
    k, ngs, p0 = None, np.full(len(theta80), np.nan), np.full((len(theta80), nk), np.nan)
    for s, th in enumerate(theta80):
        try:
            t0 = time.time()
            xyz = CS.CSbox_galaxy(dict(zip(NLB_KEYS, th.reshape(5, 4, 4))), None, os.path.join(dm_dir, ''),
                                  Ngrid=NGRID, Lbox=LBOX, zsnap=ZSNAP, bias_model='nonlocal2', subgrid=True,
                                  silent=True, rsd=False, seed=seed0 + s * 1000)
            k, p0[s] = measure_p0(xyz)
            ngs[s] = len(xyz)
            print('  sample %i/%i: ngal = %i  (%.0f s)' % (s + 1, len(theta80), ngs[s], time.time() - t0), flush=True)
        except Exception:
            print('  sample %i/%i FAILED:' % (s + 1, len(theta80)), flush=True)
            traceback.print_exc()
    if k is None:
        raise RuntimeError('every PPC sample failed')
    return k, ngs, p0


def run_ppc(args, qphi, trial, test_name, device, cache):
    '''Fill the PPC cache: one group per panel, written when its samples are all simulated.'''
    norm = np.load(os.path.join(args.studies_dir, test_name + 'x_norm.npz'))
    test = np.load(os.path.join(args.studies_dir, test_name))
    with h5py.File(args.hod_evalset, 'r') as f:
        hod = {key: f[key][...] for key in ('theta', 'cosmo', 'ngs', 'p0', 'idx_cosmo', 'idx_real', 'i_lhc', 'k')}

    split = np.where(np.isin(hod['idx_cosmo'], test['test_cosmo']), 'test',
                     np.where(np.isin(hod['idx_cosmo'], test['val_cosmo']), 'validation', 'training'))
    usable = np.isfinite(hod['p0']).all(axis=1)
    if args.test_cosmo:
        usable &= split == 'test'
    rows = select_x_hod(hod['ngs'], hod['cosmo'], hod['idx_cosmo'], usable, args.ngs_percentiles, args.ngs_fid)

    dm_root = args.dm_root or (os.path.join(os.environ['SCRATCH'], 'nlb_flow_ppc_dm') if 'SCRATCH' in os.environ
                               else os.path.join(args.studies_dir, args.study_name, 'ppc_dm'))
    dm_root = os.path.abspath(dm_root)

    for p, row in enumerate(rows):
        i_lhc = int(hod['i_lhc'][row])
        print('PPC panel %i (%s): evalset row %i, LHC %i (a %s cosmology of the emulator), HOD draw %i, ngs = %i'
              % (p, PPC_LABELS[p], row, i_lhc, split[row], hod['idx_real'][row], hod['ngs'][row]), flush=True)
        with h5py.File(cache, 'a') as f:
            g = f.get('panel%i' % p)
            if g is not None and g.attrs['row'] == row and g['theta80'].shape[0] == args.n_ppc:
                print('  already in %s' % cache, flush=True)
                continue
            if g is not None:
                del f['panel%i' % p]   # made for another selection or n_ppc

        torch.manual_seed(args.seed + p)
        theta80 = sample_emu(qphi, norm, hod['cosmo'][row], hod['theta'][row], args.n_ppc, device)

        dm_dir = os.path.join(dm_root, str(i_lhc))
        made_dm = run_alpt(hod['cosmo'][row], dm_dir, seed=SEED_IC + i_lhc)
        k, ngs, p0 = simulate_p0(theta80, dm_dir, SEED_GAL + p * args.n_ppc * 1000, len(hod['k']))
        assert np.allclose(k, hod['k']), 'PPC and HOD k bins differ'

        with h5py.File(cache, 'a') as f:
            g = f.create_group('panel%i' % p)
            g.attrs.update(row=row, i_lhc=i_lhc, idx_real=int(hod['idx_real'][row]), split=str(split[row]),
                           label='%s (%s cosmology)' % (PPC_LABELS[p], split[row]))
            g['cosmo'], g['theta_hod'], g['theta80'] = hod['cosmo'][row], hod['theta'][row], theta80
            g['ngs'], g['p0'] = ngs, p0
            g['ngs_hod'], g['p0_hod'] = hod['ngs'][row], hod['p0'][row]
            if 'k' not in f:
                f['k'] = hod['k']
            f.attrs.update(kmax=args.kmax, study=args.study_name, trial=trial)
        if made_dm and not args.keep_dm:   # never delete fields this run did not make
            for fn in os.listdir(dm_dir):
                if fn.endswith('.dat') or fn.endswith('.DAT'):
                    os.remove(os.path.join(dm_dir, fn))


def ppc_complete(cache, n_ppc):
    if not os.path.isfile(cache):
        return False
    with h5py.File(cache, 'r') as f:
        return all('panel%i' % p in f and f['panel%i/theta80' % p].shape[0] == n_ppc for p in range(3))


def load_ppc(cache):
    with h5py.File(cache, 'r') as f:
        shared = dict(k=f['k'][...], kmax=float(f.attrs['kmax']))
        panels = []
        for p in range(3):
            g = f['panel%i' % p]
            panels.append({**{key: g[key][...] for key in g}, **dict(g.attrs)})
    return shared, panels


if __name__ == '__main__':
    args = parse_args()
    args.studies_dir = os.path.abspath(args.studies_dir)   # CSbox_alpt changes directory
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    qphi, trial, test_name = load_trial(args.studies_dir, args.study_name, args.trial, device)
    study_dir = os.path.join(args.studies_dir, args.study_name)

    tag = '_testcosmo' if args.test_cosmo else ''   # separate cache and figure for each row selection
    cache = os.path.join(study_dir, 'ppc%s.%i.h5' % (tag, trial))
    if args.reselect or not ppc_complete(cache, args.n_ppc):
        run_ppc(args, qphi, trial, test_name, device, cache)
    out_png = os.path.join(study_dir, 'ppc_p0%s.%i.png' % (tag, trial))
    plot_ppc_p0(*load_ppc(cache), out_png)
    print('wrote', out_png)
