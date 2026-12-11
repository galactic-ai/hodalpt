import os, sys
import numpy as np
import h5py
import torch
from torch import nn
# from torch.utils.tensorboard.writer import SummaryWriter
import optuna
# from npe_utils.py (in hodalpt/bin/npe)
from scipy.special import erf, erfinv

from sbi import utils as Ut
from sbi.neural_nets import posterior_nn
from sbi import inference as Inference

import matplotlib.pyplot as plt
#############CONFIG######################################################
output_dir = os.path.dirname(os.path.abspath(__file__))
studies_dir   = os.path.join(output_dir, 'studies')

infn = os.path.join(output_dir, 'data', 'sense_flow_trainset.hdf5')

sumstat     = 'p0+q123'# 'pdf+p0+q123' # sys.argv[1] # use p0, p2, q123

exp         = 1
kmin        = 0.01
kmax        = 0.3  # float(sys.argv[2])
kmax_bispec = 0.15
pdf_nmax    = 25   # keep CIC PDF bins N <= pdf_nmax; higher bins are empty in >2% of sims (>98% by N~80)
nf_model    = 'maf'
emb         = True # embedding network
n_trials    = 100
n_startup_trials = 15

ngs_zscore        = True   # z-score log1p(ngs); False = log1p only
spec_zscore       = False  # z-score log-transformed spectra; False = log1p only (preserves amplitude)

nolog             = False  # if True, skip log1p transform on ngs/spectra (ablation: test if logging causes inference artifacts)
run_tarp_ppc      = False   # auto-run tarp_ppc.py on the best trial once the study finishes


# tag of the data vector; kmax_bispec only matters when the bispectrum is used
tag = '%s.%s' % (sumstat, kmax)
if 'q123' in sumstat:
    tag += '.kmaxb%s' % kmax_bispec
tag += '.' + ['noemb', 'emb'][emb]

study_name = 'qphi.SENSE.exp%s.%s.%s.noRSD' % (exp, nf_model, tag)
test_name = 'test_data.SENSE.exp%s.%s.npz' % (exp, tag)
test_data_path = os.path.join(studies_dir, test_name)
study_dir = os.path.join(studies_dir, study_name)
os.makedirs(os.path.join(studies_dir, study_name), exist_ok=True)

##################################################################################
cuda = torch.cuda.is_available()
device = ("cuda:0" if cuda else "cpu")

seed = 12387
torch.manual_seed(seed)
if cuda:
    torch.cuda.manual_seed(seed)
##################################################################################
def load_data(f, kmin, kmax, has_p2=True, has_pdf=True, kmax_bispec=None):
    ''' has_p2=False for real-space (noRSD) files -- save_spectrum() in
    bias_fiducial_noRSD.py never writes 'p2' (no quadrupole without RSD), so
    p2 is returned as None rather than read.

    kmax applies to P(k); kmax_bispec (default: kmax) is the largest k allowed
    for any side of a bispectrum triangle.
    '''
    if kmax_bispec is None:
        kmax_bispec = kmax
    theta = f['theta'][...]
    cosmo = f['cosmo'][...]
    k = f['k'][...]
    p0 = f['p0'][...]
    p2 = f['p2'][...] if has_p2 else None
    b123 = f['b123'][...]
    q123 = f['q123'][...]
    pdf =  f['cic_pdf'][...] if has_pdf else None
    i_k1 = f['i_k1'][...]
    i_k2 = f['i_k2'][...]
    i_k3 = f['i_k3'][...]
    ngs = f['ngs'][()]

    klim_pk = ((k >= kmin) & (k <= kmax))
    p0 = p0[:, klim_pk]
    if has_p2:
        p2 = p2[:, klim_pk]

    k_fund = 2 * np.pi / 1000.
    # i_k1/i_k2/i_k3 are (N_triangles,): one triangle config shared by all sims
    k1 = i_k1 * k_fund
    k2 = i_k2 * k_fund
    k3 = i_k3 * k_fund

    mask  = k <= kmax

    klim = (k1 > kmin) & (k2 > kmin) & (k3 > kmin) & \
            (k1 <= kmax_bispec)  & (k2 <= kmax_bispec)  & (k3 <= kmax_bispec)

    b123 = b123[:, klim]   # compress to valid triangles only; shape (N, N_valid)
    q123 = q123[:, klim]   # avoids masked fill-value corruption downstream
    return theta, cosmo, ngs, p0, p2, q123, pdf, klim, k[mask]

def inv_cdf_transform(x, bounds, eps=1e-6):
    """ Transform from a Uniform with bounds (which is x) to a Gaussian.
    The unit-interval coordinate is clipped to [eps, 1-eps] so a point sitting
    exactly on a bound maps to a finite value (~+/-4.75) instead of +/-inf.
    """
    u = np.clip((x - bounds[0]) / (bounds[1] - bounds[0]), eps, 1. - eps)
    return _inv_gaussian_cdf(u, 0, 1)

def _inv_gaussian_cdf(x, mu, sigma):
    """ Inverse CDF of a Gaussian distribution.

    :math:`F^{-1}(x) = \\mu + \\sigma \\sqrt{2} \\text{erfinv}(2 \\times x - 1)`

    """
    return mu + sigma * np.sqrt(2) * erfinv(2 * x - 1)

def cdf_transform(x, bounds):
    """ Transform from a Gaussian (which is x) to a Uniform with bounds as input.
    """
    return _gaussian_cdf(x, 0, 1) * (bounds[1] - bounds[0]) + bounds[0]

def _gaussian_cdf(x, mu, sigma):
    """ CDF of a Gaussian distribution.

    :math:`F(x) = \\frac{1}{2}(1 + erf(\\frac{x - \\mu}{\\sigma}))`
    """
    return 0.5 * (1 + erf((x - mu) / (np.sqrt(2) * sigma)))

##################################################################################
# load/split data 
##################################################################################


f = h5py.File(infn)
theta_nlb, cosmo, ngs, p0, _, q123, pdf, klim, k = load_data(f, kmin, kmax, has_p2=False, has_pdf=True, kmax_bispec=kmax_bispec)
pdf = pdf[:, f['cic_pdf_edges'][1:] <= pdf_nmax + 0.5]   # drop the sparse high-count tail
idx_cosmo = f['idx_cosmo'][...]   # (N,) cosmology of each row; up to 25 PIP realizations share one DM field

theta = np.vstack([cosmo[:,0], cosmo[:,4]]).T
bounds = np.array([[0.1, 0.5], [0.6, 1.0]])
assert np.all(theta >= bounds[:, 0]) and np.all(theta <= bounds[:, 1]), \
    'theta outside the CDF-transform bounds'
theta_t = inv_cdf_transform(theta, bounds.T)


######## data preparation ########################################
ngs_log  = np.abs(ngs.reshape(-1, 1)) if nolog else np.log1p(np.abs(ngs.reshape(-1, 1)))           # (N, 1)
ngs_mean = float(ngs_log.mean())
ngs_std  = float(ngs_log.std())
ngs_col  = (ngs_log - ngs_mean) / (ngs_std + 1e-8) if ngs_zscore else ngs_log

# --- single-summary branches (ablation runs) ---
if sumstat == 'p0':
    x_spec = p0
if sumstat == 'q123':
    x_spec = q123
if sumstat == 'p0+q123':
    x_spec = np.hstack([p0, q123])
if sumstat == 'pdf+p0':
    x_spec = np.hstack([pdf, p0])
if sumstat == 'pdf+p0+q123':
    x_spec = np.hstack([pdf, p0, q123])

x_spec_t = x_spec if nolog else np.sign(x_spec) * np.log1p(np.abs(x_spec))
x_mean   = x_spec_t.mean(axis=0)
x_std    = x_spec_t.std(axis=0)
X_spec_t = (x_spec_t - x_mean) / (x_std + 1e-8) if spec_zscore else x_spec_t
X_t      = np.hstack([ngs_col, X_spec_t])

assert np.isfinite(theta_t).all() and np.isfinite(X_t).all()

# save norm stats and whitening flags for PPC/TARP
np.savez(os.path.join(studies_dir, str(test_name)+'x_norm.npz'),
         mean=x_mean, std=x_std, klim=klim, pdf_nmax=pdf_nmax,
         ngs_mean=ngs_mean, ngs_std=ngs_std,
         ngs_zscore=ngs_zscore, spec_zscore=spec_zscore, nolog=nolog)

# hold out whole cosmologies: the realizations of one cosmology share a DM field, so
# a row-wise split would put siblings of every test row in the training set
n_test_cosmo = 200
rng = np.random.default_rng(seed)   # seeded: the same split on every (re)run of the study
test_cosmo = np.sort(rng.choice(np.unique(idx_cosmo), n_test_cosmo, replace=False))
is_test = np.isin(idx_cosmo, test_cosmo)
itrain  = rng.permutation(np.flatnonzero(~is_test))
itest   = np.flatnonzero(is_test)

y_train = torch.tensor(theta_t[itrain].astype(np.float32))
x_train = torch.tensor(X_t[itrain].astype(np.float32))

y_test = torch.tensor(theta_t[itest].astype(np.float32))
x_test = torch.tensor(X_t[itest].astype(np.float32))

np.savez(test_data_path, x_test=x_test, y_test=y_test, test_cosmo=test_cosmo,
         idx_cosmo_test=idx_cosmo[itest], idx_real_test=f['idx_real'][...][itest])
print('reserving %i cosmologies (%i sims) for testing at %s' % (n_test_cosmo, len(itest), test_data_path))

##################################################################################
# OPTUNA (same structure as npe_emulator.py)
##################################################################################
n_jobs           = 1
storage          = 'sqlite:///%s/%s.db' % (study_dir, study_name)


n_blocks_min, n_blocks_max = 1, 8        # MADE blocks per transform
n_transf_min, n_transf_max = 2, 20       # number of flow transforms
n_hidden_min, n_hidden_max = 32, 512    # hidden units per layer (log-scale)
n_lr_min,     n_lr_max     = 1e-4, 1e-2  # standard Adam LR search range (log-scale) (clipped min to 1e-4 from -5)

n_emb_min, n_emb_max = 8, 512   # embedding output dim (log-scale)

n_params = y_train.shape[1]
n_obs    = x_train.shape[1]
# theta_t is N(0,1) per dimension (uniform LHC pushed through the inverse CDF),
# so that is the matching prior in transformed space. Map posterior samples back
# to physical units with cdf_transform(samples, bounds.T).
prior = torch.distributions.MultivariateNormal(
    loc=torch.zeros(n_params),
    covariance_matrix=torch.eye(n_params),
)

# validate on whole cosmologies, for the same reason as the test split: sbi's own
# row-wise split leaks siblings (identical theta) into the fit set, so the flow can
# memorize theta and the validation loss comes out far too low
train_cosmo = idx_cosmo[itrain]   # cosmology of each row of x_train
val_cosmo = rng.choice(np.unique(train_cosmo), int(0.08 * len(np.unique(train_cosmo))), replace=False)
is_val = np.isin(train_cosmo, val_cosmo)
ifit = torch.tensor(np.flatnonzero(~is_val))   # indices into x_train
ival = torch.tensor(np.flatnonzero(is_val))
val_fraction = len(ival) / len(train_cosmo)
print('validating on %i cosmologies (%i sims), fitting on %i sims' % (len(val_cosmo), len(ival), len(ifit)))

batch_min, batch_max = 32, min(1024, len(ifit), len(ival))   # capped at 1024; sbi drops the validation set if a batch exceeds it


class GroupedNPE(Inference.NPE):
    ''' NPE that fits on ifit and validates on ival, instead of sbi's random row-wise split
    '''
    def get_dataloaders(self, starting_round=0, training_batch_size=200,
                        validation_fraction=0.1, resume_training=False, dataloader_kwargs=None):
        self.train_indices, self.val_indices = ifit, ival
        # resume_training=True only tells sbi to keep the indices set above
        return super().get_dataloaders(starting_round, training_batch_size, validation_fraction,
                                       resume_training=True, dataloader_kwargs=dataloader_kwargs)


def Objective(trial):
    ''' objective function for optuna
    '''
    n_blocks   = trial.suggest_int("n_blocks", n_blocks_min, n_blocks_max)
    n_transf   = trial.suggest_int("n_transf", n_transf_min, n_transf_max)
    n_hidden   = trial.suggest_int("n_hidden", n_hidden_min, n_hidden_max, log=True)
    lr         = trial.suggest_float("lr", n_lr_min, n_lr_max, log=True)
    batch_size = trial.suggest_int("batch_size", batch_min, batch_max, log=True)
    p_drop     = trial.suggest_float("p_drop", 0., 0.5)   # standard wide dropout range
    use_bn     = trial.suggest_categorical("use_batch_norm", [True, False])

    emb_dim  = trial.suggest_int("emb_dim", n_emb_min, n_emb_max, log=True)

   
    mlp = nn.Sequential(
        nn.Linear(n_obs, 512), nn.LeakyReLU(),
        nn.Linear(512, emb_dim),
    )


    neural_posterior = posterior_nn(nf_model,
            embedding_net=mlp,
            hidden_features=n_hidden,
            num_transforms=n_transf,
            num_blocks=n_blocks,
            dropout_probability=p_drop,
            use_batch_norm=use_bn,
            )

    anpe = GroupedNPE(prior=prior,
            density_estimator=neural_posterior,
            device=device)

    anpe.append_simulations(y_train.to(device), x_train.to(device))

    p_theta_x_est = anpe.train(
            validation_fraction=val_fraction,
            training_batch_size=batch_size,
            learning_rate=lr,
            stop_after_epochs=30,
            max_num_epochs=300,   # sbi default is unbounded (2^31-1) — cap so a slow-lr
                                  # draw can't wander for 1000+ epochs without improving
            show_train_summary=True)

    qphi  = anpe.build_posterior(p_theta_x_est)
    fqphi = os.path.join(study_dir, '%s.%i.pt' % (study_name, trial.number))
    torch.save(qphi, fqphi)

    return anpe._summary['best_validation_loss'][0]


sampler = optuna.samplers.TPESampler(n_startup_trials=n_startup_trials, multivariate=True)
study   = optuna.create_study(study_name=study_name, sampler=sampler, storage=storage,
                              directions=["minimize"], load_if_exists=True)

study.optimize(Objective, n_trials=n_trials, n_jobs=n_jobs)
print("  Number of finished trials: %i" % len(study.trials))
