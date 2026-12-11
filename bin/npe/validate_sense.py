'''
validate_sense.py: validate a flow q_phi(Omega_m, sigma_8 | ngs, summaries) trained by
train_sense.py on two sets it never fit:

    ALPT test  the 200 cosmologies train_sense.py reserved from data/sense_flow_trainset.hdf5
    HOD LHC    the 900 rockstar+HOD cosmologies of data/sense_flow_hod_evalset.hdf5

    python validate_sense.py [--trial best|N] [--n-posterior 1000]

Writes two figures in the study directory:

    tarp.<trial>.png            TARP coverage of both sets, with a 95% band from
                                bootstrapping whole cosmologies (their sims are not independent)
    pp.<trial>.png              probability-probability plot of each parameter: the CDF of
                                where the truth falls in its marginal posterior, same band
    posterior_mean.<trial>.png  posterior mean against truth, for Omega_m and sigma_8, with
                                the posterior std of N_ERR random sims as error bars
'''
import argparse
import os

import h5py
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from npe_utils import cdf_transform
from validate_nlb_flow import load_trial, sample_test

HERE = os.path.dirname(os.path.abspath(__file__))
STUDIES = os.path.join(HERE, 'studies')

# ---- the configuration of train_sense.py ----
SUMSTAT, KMIN, KMAX = 'p0', 0.01, 0.4
STUDY_NAME = 'qphi.SENSE.exp1.maf.%s.%s.emb.noRSD' % (SUMSTAT, KMAX)
TEST_NAME  = 'test_data.SENSE.exp1.%s.%s.emb.npz' % (SUMSTAT, KMAX)
BOUNDS = np.array([[0.1, 0.5], [0.6, 1.0]])   # of (Omega_m, sigma_8) in the CDF transform
LIMS   = np.array([[0.19, 0.5], [0.6, 1.0]])  # plotted range: the prior
LABELS = [r'$\Omega_m$', r'$\sigma_8$']
ALPHA  = np.linspace(0, 1, 51)   # credibility levels of the TARP and P-P curves
N_ERR  = 100                     # sims drawn with error bars in the posterior mean plot


def load_set(fn, norm, rows=None):
    '''Truth (N, 2), flow input x (N, n_obs) and cosmology index (N,) of the sims in fn
    (those in the boolean mask rows, if given), x transformed as in train_sense.py with
    the statistics it saved in *x_norm.npz.'''
    with h5py.File(fn, 'r') as f:
        rows = slice(None) if rows is None else rows
        k = f['k'][...]
        cols = dict(pdf=f['cic_pdf_edges'][1:] <= norm['pdf_nmax'] + 0.5,
                    p0=(k >= KMIN) & (k <= KMAX),
                    q123=norm['klim'])
        keys = dict(pdf='cic_pdf', p0='p0', q123='q123')
        x_spec = np.hstack([f[keys[s]][rows][:, cols[s]] for s in SUMSTAT.split('+')])
        ngs = f['ngs'][rows].reshape(-1, 1)
        theta = f['cosmo'][rows][:, [0, 4]]
        idx_cosmo = f['idx_cosmo'][rows]

    if not norm['nolog']:
        ngs = np.log1p(ngs)
        x_spec = np.sign(x_spec) * np.log1p(np.abs(x_spec))
    if norm['ngs_zscore']:
        ngs = (ngs - norm['ngs_mean']) / (norm['ngs_std'] + 1e-8)
    if norm['spec_zscore']:
        x_spec = (x_spec - norm['mean']) / (norm['std'] + 1e-8)
    return theta, np.hstack([ngs, x_spec]).astype(np.float32), idx_cosmo


def tarp_credibility(samples, theta, rng):
    '''TARP (Lemos+ 2023) for samples (n_posterior, N, 2) and truth (N, 2): the fraction of
    the posterior samples of each sim closer than its truth to a random reference point.'''
    ref = rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1], theta.shape)
    closer = np.linalg.norm(samples - ref, axis=-1) < np.linalg.norm(theta - ref, axis=-1)
    return closer.mean(axis=0)


def bootstrap_cdf(f, idx_cosmo, rng, n_boot=200):
    '''Fraction of the sims with f < ALPHA, (n_boot, n_alpha): each row a resampling of
    the cosmologies with replacement. Uniform f, i.e. a calibrated posterior, gives ALPHA.'''
    cosmos, i_cosmo = np.unique(idx_cosmo, return_inverse=True)
    below = np.zeros((len(cosmos), len(ALPHA)))   # sims of each cosmology with f < ALPHA
    np.add.at(below, i_cosmo, f[:, None] < ALPHA)
    n_sims = np.bincount(i_cosmo)

    boot = rng.integers(len(cosmos), size=(n_boot, len(cosmos)))
    return below[boot].sum(axis=1) / n_sims[boot].sum(axis=1, keepdims=True)


def draw_cdf(ax, sets, key):
    '''Median and 95% bootstrap band of d[key] for each set, against the diagonal.'''
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='ideal')
    for name, d in sets.items():
        lo, med, hi = np.percentile(d[key], [2.5, 50, 97.5], axis=0)
        ax.fill_between(ALPHA, lo, hi, alpha=0.3, lw=0)
        ax.plot(ALPHA, med, lw=1.5, label=name)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(loc='upper left', frameon=False)


def plot_tarp(sets, out_path):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    draw_cdf(ax, sets, 'tarp')
    ax.set_xlabel('Credibility Level')
    ax.set_ylabel('Expected Coverage Probability')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_pp(sets, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for i, ax in enumerate(axes):
        draw_cdf(ax, sets, 'pp%i' % i)
        ax.set_xlabel('posterior CDF at true ' + LABELS[i])
        ax.set_ylabel('fraction of sims below')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_posterior_mean(sets, out_path):
    fig, axes = plt.subplots(len(sets), 2, figsize=(8, 4 * len(sets)), squeeze=False)
    for row, (name, d) in zip(axes, sets.items()):
        sub = np.random.default_rng(0).choice(len(d['theta']), N_ERR, replace=False)
        for i, ax in enumerate(row):
            ax.plot(d['theta'][:, i], d['mean'][:, i], '.', ms=2, alpha=0.3, rasterized=True)
            ax.errorbar(d['theta'][sub, i], d['mean'][sub, i], yerr=d['std'][sub, i],
                        fmt='.', ms=3, lw=0.6, color='C1', label=r'$\pm$ posterior std')
            ax.plot(LIMS[i], LIMS[i], 'k--', lw=1)
            ax.set_xlim(LIMS[i]); ax.set_ylim(LIMS[i])
            ax.set_xlabel('true ' + LABELS[i])
            ax.set_ylabel('posterior mean ' + LABELS[i])
            ax.set_title(name, fontsize=9)
            ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='TARP, P-P and posterior mean vs truth of a SENSE flow trial')
    p.add_argument('--trial', default='best', help="trial number, or 'best' (lowest validation loss)")
    p.add_argument('--n-posterior', type=int, default=1000, help='posterior samples per sim')
    args = p.parse_args()

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    qphi, trial, _ = load_trial(STUDIES, STUDY_NAME, args.trial, device)
    norm = np.load(os.path.join(STUDIES, TEST_NAME + 'x_norm.npz'))
    test = np.load(os.path.join(STUDIES, TEST_NAME))

    trainset = os.path.join(HERE, 'data', 'sense_flow_trainset.hdf5')
    with h5py.File(trainset, 'r') as f:
        is_test = np.isin(f['idx_cosmo'][...], test['test_cosmo'])
    sets = {'ALPT test': load_set(trainset, norm, rows=is_test),
            'HOD LHC': load_set(os.path.join(HERE, 'data', 'sense_flow_hod_evalset.hdf5'), norm)}
    assert np.allclose(sets['ALPT test'][1], test['x_test']), 'x differs from that of train_sense.py'

    for name, (theta, x, idx_cosmo) in sets.items():
        print('%s: %i sims of %i cosmologies' % (name, len(x), len(np.unique(idx_cosmo))), flush=True)
        samples = sample_test(qphi, torch.from_numpy(x), args.n_posterior, 500, device)
        samples = cdf_transform(samples, BOUNDS.T)   # Gaussianized -> (Omega_m, sigma_8)
        sets[name] = d = dict(theta=theta, mean=samples.mean(axis=0), std=samples.std(axis=0),
                              tarp=bootstrap_cdf(tarp_credibility(samples, theta, rng), idx_cosmo, rng))
        for i in range(2):   # P-P: where the truth falls in the marginal posterior of each parameter
            d['pp%i' % i] = bootstrap_cdf((samples[..., i] < theta[:, i]).mean(axis=0), idx_cosmo, rng)

        bias, scatter = (d['mean'] - theta).mean(axis=0), (d['mean'] - theta).std(axis=0)
        print('  posterior mean - truth: Omega_m %+.3f +/- %.3f, sigma_8 %+.3f +/- %.3f'
              % (bias[0], scatter[0], bias[1], scatter[1]))
        print('  mean posterior std:     Omega_m %.3f, sigma_8 %.3f' % tuple(d['std'].mean(axis=0)))
        print('  max |ECP - alpha| = %.3f' % np.abs(np.median(d['tarp'], axis=0) - ALPHA).max(), flush=True)

    study_dir = os.path.join(STUDIES, STUDY_NAME)
    for plot, fn in [(plot_tarp, 'tarp.%i.png'), (plot_pp, 'pp.%i.png'),
                     (plot_posterior_mean, 'posterior_mean.%i.png')]:
        plot(sets, os.path.join(study_dir, fn % trial))
        print('wrote', os.path.join(study_dir, fn % trial))
