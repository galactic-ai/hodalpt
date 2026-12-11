'''Corner plot of q_phi(Omega_m, sigma_8 | x) for one sim of the rockstar+HOD evalset.
Run from hodalpt/bin/npe.'''
import os

import h5py
import numpy as np
import torch
import corner
import matplotlib
matplotlib.use('Agg')

from npe_utils import cdf_transform
from validate_nlb_flow import load_trial, sample_test
from validate_sense import STUDIES, STUDY_NAME, TEST_NAME, BOUNDS, LABELS, HERE, load_set

IDX_COSMO, IDX_REAL = 302, 6
N_POSTERIOR = 10000

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)

qphi, trial, _ = load_trial(STUDIES, STUDY_NAME, 'best', device)
OUT = os.path.join(STUDIES, STUDY_NAME, 'corner.%i.cosmo%i.real%i.png' % (trial, IDX_COSMO, IDX_REAL))
norm = np.load(os.path.join(STUDIES, TEST_NAME + 'x_norm.npz'))

evalset = os.path.join(HERE, 'data', 'sense_flow_hod_evalset.hdf5')
with h5py.File(evalset, 'r') as f:
    row = (f['idx_cosmo'][...] == IDX_COSMO) & (f['idx_real'][...] == IDX_REAL)
assert row.sum() == 1, 'expected exactly one sim'
theta, x, _ = load_set(evalset, norm, rows=row)

samples = sample_test(qphi, torch.from_numpy(x), N_POSTERIOR, 1, device)   # (N_POSTERIOR, 1, 2)
samples = cdf_transform(samples, BOUNDS.T)[:, 0]   # Gaussianized -> (Omega_m, sigma_8)

fig = corner.corner(samples, labels=LABELS, range=BOUNDS, truths=theta[0], truth_color='C1',
                    quantiles=[0.16, 0.5, 0.84], show_titles=True, title_fmt='.3f',
                    levels=[0.68, 0.95], bins=40, smooth=1.0)
fig.savefig(OUT, dpi=150, bbox_inches='tight')
print('trial', trial, ' truth', theta[0])
print('posterior mean', samples.mean(axis=0), ' std', samples.std(axis=0))
print('wrote', OUT)