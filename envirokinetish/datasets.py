"""Loaders for the real and simulated datasets used in the study."""
from __future__ import annotations

import os

import numpy as np


def read_tracer(path):
    """EPA Time_Conversion format: line 2 = injection Unix time; then rows
    'unix_time  value  flag' where '*' marks fluorometer download times."""
    with open(path, "rb") as fh:
        L = fh.read().decode("latin1").splitlines()
    tinj = int(L[1].split()[0])
    rows = []
    for line in L[3:]:
        s = line.split()
        if len(s) >= 2:
            rows.append((int(s[0]), float(s[1]), "*" in line))
    a = np.array(rows, dtype=float)
    return tinj, a[:, 0], a[:, 1], a[:, 2].astype(bool)


def load_epa_btc(folder):
    tinj, ut, c, flag = read_tracer(os.path.join(folder, "DATA.DAT"))
    t = (ut - tinj) / 86400.0
    keep = ~flag
    tb_inj, utb, cb, fb = read_tracer(os.path.join(folder, "Back.dat"))
    return {"t_days": t[keep], "c": c[keep], "n_flagged": int(flag.sum()),
            "background": cb[~fb], "t_background_days": (utb[~fb] - tb_inj) / 86400.0}


def load_darus(root, isotherm, split):
    p = os.path.join(root, isotherm, f"{isotherm}_{split}")
    return {k: np.load(os.path.join(p, f"{k}.npy")) for k in ("sample_c", "sample_ct", "t_series", "x_series")}
