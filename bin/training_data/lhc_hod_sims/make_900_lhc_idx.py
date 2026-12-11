'''
make_900_lhc_idx.py: the LHC indices of 95p_lhc_idx.npy that are not in 100_LHC_idx.txt
(the cosmologies of the rockstar+HOD evaluation set), written to 900_LHC_idx.txt,
one per line, sorted.

    python make_900_lhc_idx.py
'''
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

pool = np.load(HERE / '95p_lhc_idx.npy')
used = np.loadtxt(HERE / '100_LHC_idx.txt', dtype=int)
assert np.isin(used, pool).all(), '100_LHC_idx.txt has indices that are not in 95p_lhc_idx.npy'

rest = np.setdiff1d(pool, used)   # sorted, unique
np.savetxt(HERE / '900_LHC_idx.txt', rest, fmt='%i')
print('%i of %i LHC indices written to 900_LHC_idx.txt' % (len(rest), len(pool)))
