"""Single entry point for EnviroKinetish-XAI.

    python run.py --tests          # unit tests only (seconds)
    python run.py --quick          # tests + reduced experiments into results/tables_quick (minutes)
    python run.py --full           # every experiment, table and figure (about 2 h on one core)
    python run.py --figures        # redraw all figures from the stored tables
    python run.py --audit          # Experiment U: disjoint temporal calibration audit
    python run.py --rules          # Experiment V: exact rule, first-order rule and tolerance analysis

Results go to results/tables (experiments A-J), results/tables_v11 (K-T) and
results/figures_final (Figures 1-10 and S1-S10 as PNG 600 dpi, SVG and PDF)."""
import argparse, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))


def sh(*cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], cwd=HERE, check=True)


def figures():
    sh("make_figure1.py")
    sh("-c", "import make_figures as F; F.main()")
    sh("-c", "import make_figures_v11 as F, matplotlib.pyplot as plt\n"
             "[plt.close(f()) for f in (F.fig14_km119, F.fig15_nonlinear, F.fig16_robust_scale, F.fig17_real, F.fig13_rpkd, F.fig_rpkd_final, F.fig_nonlinear_robust_final)]")
    sh("-c", "import sys; sys.path.insert(0, 'manuscript_build'); import figs; figs.SRC='results/figures'; figs.DST='results/figures_final'; figs.run()")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--audit", action="store_true", help="reproduce disjoint temporal audit"); g.add_argument("--tests", action="store_true"); g.add_argument("--quick", action="store_true"); g.add_argument("--full", action="store_true"); g.add_argument("--figures", action="store_true"); g.add_argument("--rules", action="store_true")
    a = ap.parse_args()
    sh("-m", "pytest", "-q", "tests")
    if a.audit:
        sh("-m", "experiments.exp_u_temporal_audit")
    elif a.quick:
        # reduced experiments go to a separate folder so that the reported (full) tables are never overwritten
        sh("run_all.py", "--mode", "quick", "--out", os.path.join(HERE, "results", "tables_quick"))
    elif a.full:
        sh("run_all.py", "--mode", "full"); sh("run_v11.py"); figures()
    elif a.figures:
        figures()
    elif a.rules:
        sh(os.path.join("experiments", "exp_v_rules.py"))
