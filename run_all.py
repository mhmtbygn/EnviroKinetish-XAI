"""Single entry point.

    python run_all.py --mode quick      # unit-level checks + reduced experiments (~5 min)
    python run_all.py --mode full       # full reproduction of all reported numbers

Paths: --epa  folder holding DATA.DAT and Back.dat (EPA Tracer_Conversion.zip)
       --darus folder holding linear/, freundlich/, langmuir/ extracted from DaRUS-3249
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "experiments")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "tables"))
    ap.add_argument("--epa", default=os.path.join(HERE, "data", "epa_tracer"))
    ap.add_argument("--darus", default=os.path.join(HERE, "data", "darus"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    full = a.mode == "full"
    CACHE = os.path.join(os.path.dirname(os.path.abspath(a.out)), "cache" if full else "cache_quick")
    import exp_a_motifs, exp_bd_paradox, exp_c_verify, exp_e_identifiability, exp_ghi_connectome, exp_j_scalability, exp_ml
    print("A: motif dictionary"); exp_a_motifs.run(a.out)
    print("C: exact verification"); exp_c_verify.run(a.out, n_graphs=2000 if full else 100)
    print("B/D: random graphs and paradoxes"); exp_bd_paradox.run(a.out, n_graphs=10000 if full else 300)
    print("E: identifiability"); exp_e_identifiability.run(a.out)
    print("G-I: connectome, fuzzy, EIX, optimisation"); exp_ghi_connectome.run(a.out)
    print("J: scalability"); exp_j_scalability.run(a.out, sizes=(5, 10, 15, 20, 30, 40, 60) if full else (5, 10, 15), reps=3 if full else 1)
    print("ML"); X, Y, B, C = exp_ml.make_dataset(1500 if full else 150, 21, a.out); exp_ml.evaluate(X, Y, B, C, a.out)
    if os.path.exists(os.path.join(a.epa, "DATA.DAT")):
        import pickle
        import exp_f_tracer
        print("F1: EPA tracer")
        df, dboot, fits, bands, xai, noise, (t, c) = exp_f_tracer.run(a.epa, a.out, fast=not full)
        bx, bands_x = exp_f_tracer.bootstrap_extra(a.epa, a.out, ["ADE (inverse Gaussian)", "Fractional chain (Caputo)"], B=60 if full else 5)
        keep = {k: bands[k] for k in ("Sequential trap (graph M29)", "MRMT 2-rate (graph)") if k in bands}
        keep.update(bands_x)
        os.makedirs(CACHE, exist_ok=True)
        pickle.dump({"t": t, "c": c, "pred": {f"{k[0]}|{k[1]}": fits[k]["predict"](t) for k in fits}, "bands": keep},
                    open(os.path.join(HERE, "results", "cache", "tracer_fits.pkl"), "wb"))
    else:
        print("F1 skipped: EPA data not found (see data/README_data.md)")
    if os.path.isdir(os.path.join(a.darus, "linear")):
        import pickle
        import exp_f_darus
        print("F2: DaRUS")
        dfd, store = exp_f_darus.run(a.darus, a.out, fast=not full)
        os.makedirs(CACHE, exist_ok=True)
        pickle.dump(store, open(os.path.join(HERE, "results", "cache", "darus_store.pkl"), "wb"))
    else:
        print("F2 skipped: DaRUS data not found (see data/README_data.md)")
    print("done; figures: python make_figures.py")


if __name__ == "__main__":
    main()
