"""Regenerate every v1.1 result table (experiments K-S) into results/tables_v11.
Approximate single-core times: K 1 min, L 3 min, M 12 min, N 4 min, O 15 s,
P 55 min (INCA/CWINCA inside cross-validation), Q 1 s, R 2 s, S 5 s (needs GNU Octave)."""
import json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "experiments")]
OUT = os.path.join(HERE, "results", "tables_v11"); os.makedirs(OUT, exist_ok=True)
import pandas as pd
import exp_k_rpkd as K, exp_l_km119 as L, exp_m_nonlinear as M, exp_n_fuzzy as N, exp_o_large as O
import exp_p_ml as PM, exp_q_tracer_pi as Q, exp_r_sve as R, exp_s_crosscheck as S

K.k1_random(500).to_csv(f"{OUT}/exp_k1_rpkd_exact_random.csv", index=False)
d, info, _ = K.k2_connectome(); d.to_csv(f"{OUT}/exp_k2_rpkd_connectome.csv", index=False)
K.k3_distill().to_csv(f"{OUT}/exp_k3_rpkdL_large.csv", index=False)
a, b = L.l1_random(2000); a.to_csv(f"{OUT}/exp_l1_km119_random.csv", index=False); b.to_csv(f"{OUT}/exp_l1_class_shares.csv", index=False)
m, i, ch, cov = L.l2_connectome(); m.to_csv(f"{OUT}/exp_l2_km119_connectome.csv", index=False); i.to_csv(f"{OUT}/exp_l2_intervention_motif_changes.csv", index=False)
open(f"{OUT}/exp_l2_adaptive_dictionary.txt", "w").write(f"size {len(ch)} coverage {cov:.4f}\n" + "\n".join(ch))
M.m1_adjoint(50).to_csv(f"{OUT}/exp_m1_adjoint.csv", index=False)
M.m2_kamke(300).to_csv(f"{OUT}/exp_m2_kamke.csv", index=False)
M.m3_load_reversal(400).to_csv(f"{OUT}/exp_m3_load_reversal.csv", index=False)
pd.concat([M.m4_interaction(400), M.m4_interaction(400, seed=5, linear=True)]).to_csv(f"{OUT}/exp_m4_interaction.csv", index=False)
json.dump(M.m5_example(), open(f"{OUT}/exp_m5_sorption_example.json", "w"), indent=1)
# M4b targeted search: see experiments/exp_m4b_targeted.py
a, b = N.run(); a.to_csv(f"{OUT}/exp_n_fuzzy_comparison.csv", index=False); b.to_csv(f"{OUT}/exp_n_fuzzy_edges_wide_umf0.csv", index=False)
O.run().to_csv(f"{OUT}/exp_o_large_graphs.csv", index=False)
DA = PM.make("A", 1500, 101)
EXT = {"B1 size shift": PM.make("B1", 400, 202), "B2 watershed topology": PM.make("B2", 400, 303), "B3 rate shift": PM.make("B3", 400, 404)}
PM.evaluate(DA, EXT).to_csv(f"{OUT}/exp_p_ml_external.csv", index=False)
Q.run(f"{HERE}/results/cache/tracer_fits.pkl", f"{HERE}/results/tables/exp_f_tracer_models.csv", f"{HERE}/results/tables/exp_f_tracer_data_summary.csv", OUT)
a, b = R.run(); a.to_csv(f"{OUT}/exp_r_sve_table_transcribed.csv", index=False); b.to_csv(f"{OUT}/exp_r_sve_tests.csv", index=False)
S.run(os.path.join(HERE, "matlab"), 50)[0].to_csv(f"{OUT}/exp_s_octave_crosscheck.csv", index=False)

# final-revision analyses
import pickle
import numpy as np
import exp_t_eix_ablation as T
from envirokinetish import rpkd
K.k4_dynamic(300).to_csv(f"{OUT}/exp_k4_rpkdM_random.csv", index=False)
k4c, traj = K.k4_connectome(); k4c.to_csv(f"{OUT}/exp_k4_rpkdM_connectome.csv", index=False)
pickle.dump(traj, open(os.path.join(HERE, "results", "cache", "k4_connectome_traj.pkl"), "wb"))
rows = []
for kind in ("watershed", "geometric"):
    for n in (1000, 2000, 5000, 10000):
        Mx, m0, W, keep = K._setup(kind, n, 5); Mx.factor(); J = W.T @ Mx.z(m0)
        for L in (30, 300, 3000):
            o = rpkd.rpkd_L_certificate_tight(Mx.A, m0, W, keep, L); o2 = rpkd.rpkd_L_certificate(Mx.A, m0, W, keep, L)
            rows.append(dict(kind=kind, n=Mx.n, L=L, terms=o["terms"], low_total=o["J_low"][0] / J[0], low_receptor=o["J_low"][1] / J[1],
                             hi_tight_total=o["J_hi"][0] / J[0], hi_tight_receptor=o["J_hi"][1] / J[1],
                             hi_matvec_total=o2["J_hi"][0] / J[0], hi_matvec_receptor=o2["J_hi"][1] / J[1]))
pd.DataFrame(rows).to_csv(f"{OUT}/exp_k3b_rpkdL_tight.csv", index=False)
T.t1_eix_answers().to_csv(f"{OUT}/exp_t1_eix_answers.csv", index=False)
json.dump(T.t2_physical_consistency(), open(f"{OUT}/exp_t2_physical_consistency.json", "w"))
json.dump(T.t3_adaptive_stability(), open(f"{OUT}/exp_t3_adaptive_stability.json", "w"))
json.dump(T.t3b_random_halves(), open(f"{OUT}/exp_t3b_random_halves.json", "w"))
T.t4_certificate_ablation().to_csv(f"{OUT}/exp_t4_certificate_ablation.csv", index=False)
Q.temporal(f"{HERE}/results/cache/tracer_fits.pkl", f"{HERE}/results/tables/exp_f_tracer_models.csv", f"{HERE}/results/tables/exp_f_tracer_data_summary.csv", OUT)
import exp_m4b_targeted as M4B
df, npairs = M4B.run(); df.to_csv(f"{OUT}/exp_m4b_targeted_interaction_search.csv", index=False)
open(f"{OUT}/exp_m4b_summary.txt", "w").write(f"models 250 pairs {npairs} paradoxes {len(df)}\n")
