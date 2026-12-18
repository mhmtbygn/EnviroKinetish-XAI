"""Environmental Intervention Explanation (EIX).

Every statement produced here is computed from the kinetic operator: exact
finite effects, exact complete per-change attribution (R' - R = R (A'-A) R'),
motif-resolved change of risk (difference of exact motif decompositions),
robust classes and paradox flags.

Version 1.1 fixes found in an internal code audit (see CHANGELOG.md):
  * a weakening larger than the rate is rejected instead of being clipped silently
    (clipping broke attribution completeness);
  * repeated changes to the same transfer are merged before attribution
    (previously the attribution dictionary overwrote one of them);
  * an intervention that destroys stability (closed trap) raises an explicit error;
  * removal changes are players in the exact Shapley baseline;
  * negative initial masses or risk weights are rejected;
  * relative changes are not printed when the baseline risk is zero;
  * the purification flag uses an absolute tolerance relative to total persistence;
  * an optional peak (P4) check and an option to skip motif decompositions.
"""
from __future__ import annotations

import itertools
from collections import OrderedDict
from math import factorial

import numpy as np

from .decomposition import motif_decomposition
from .kinetics import exact_attribution, is_stable, resolvent, simulate, state_matrix
from .motifs import MOTIFS

__all__ = ["explain", "shapley_exact", "render", "answers", "normalize_changes", "apply_changes", "explain_complete"]

_TOL = 1e-12


def normalize_changes(K, changes, removal=None):
    """Merge repeated changes to the same transfer / removal and validate feasibility."""
    ed = OrderedDict()
    for i, j, de in changes:
        i, j = int(i), int(j)
        if i == j:
            raise ValueError("self-transfer changes are not allowed")
        ed[(i, j)] = ed.get((i, j), 0.0) + float(de)
    for (i, j), de in ed.items():
        if K[i, j] + de < -_TOL * max(1.0, K[i, j]):
            raise ValueError(f"change of transfer {i}->{j} by {de:g} exceeds its rate {K[i, j]:g}")
    rm = OrderedDict()
    for i, dd in (removal or []):
        rm[int(i)] = rm.get(int(i), 0.0) + float(dd)
    return [(i, j, de) for (i, j), de in ed.items()], [(i, dd) for i, dd in rm.items()]


def apply_changes(K, d, changes, removal=None):
    changes, removal = normalize_changes(K, changes, removal)
    K2 = K.astype(float).copy(); d2 = d.astype(float).copy()
    for i, j, de in changes:
        K2[i, j] = max(K2[i, j] + de, 0.0)   # only round-off below zero can remain here
    for i, dd in removal:
        d2[i] = d2[i] + dd
        if d2[i] < -_TOL:
            raise ValueError(f"removal of compartment {i} would become negative")
        d2[i] = max(d2[i], 0.0)
    return K2, d2, changes, removal


def explain(K, d, m0, W, changes, removal=None, names=None, metric_names=None, motifs=True, t_peak=None):
    K = np.asarray(K, float); d = np.asarray(d, float); m0 = np.asarray(m0, float)
    n = K.shape[0]
    if np.any(m0 < 0):
        raise ValueError("initial masses must be nonnegative")
    W = np.asarray(W, float); W = W[:, None] if W.ndim == 1 else W
    if np.any(W < 0):
        raise ValueError("risk weights must be nonnegative")
    names = list(names) if names is not None else [f"C{i}" for i in range(n)]
    metric_names = list(metric_names) if metric_names is not None else [f"risk{l}" for l in range(W.shape[1])]
    if len(metric_names) != W.shape[1] or len(names) != n:
        raise ValueError("names / metric_names do not match the dimensions")
    A = state_matrix(K, d)
    if not is_stable(A):
        raise ValueError("baseline operator is not Hurwitz")
    K2, d2, changes, removal = apply_changes(K, d, changes, removal)
    Ap = state_matrix(K2, d2)
    if not is_stable(Ap):
        raise ValueError("the intervention destroys stability (a closed trap is formed); finite risks are undefined")
    R, Rp = resolvent(A), resolvent(Ap)
    z, zp = R @ m0, Rp @ m0
    P = R.T @ W; Pp = Rp.T @ W
    report = {"metrics": []}
    for l in range(W.shape[1]):
        w = W[:, l]
        J, Jp = float(w @ z), float(w @ zp)
        att = exact_attribution(A, Ap, m0, w, changes, removal, scheme="symmetric")
        entry = {"name": metric_names[l], "J": J, "Jp": Jp, "dJ": Jp - J, "attribution": att,
                 "completeness_error": abs(sum(att.values()) - (Jp - J))}
        if motifs:
            # KinetiMotif-119 classes (labelled with their KinetiMotif-32 alias where one exists),
            # walks that stay at the source ("monad") and HyperMotif chains for long walks
            from .hypermotif import decompose_km119, hypermotif, km119_index
            alias = {v["id"]: (f"{v['id']}/{v['alias']}" if v["alias"] else v["id"]) for v in km119_index().values()}
            dec0 = decompose_km119(A, m0, w); dec1 = decompose_km119(Ap, m0, w)
            h0 = hypermotif(A, m0, w, dec0)["signatures"]; h1 = hypermotif(Ap, m0, w, dec1)["signatures"]
            keys = set(dec0["classes"]) | set(dec1["classes"])
            dmot = {alias[k]: dec1["classes"].get(k, 0) - dec0["classes"].get(k, 0) for k in keys}
            dmot["monad"] = dec1["monad"] - dec0["monad"]
            for k in set(h0) | set(h1):
                dmot[k] = h1.get(k, 0) - h0.get(k, 0)
            entry["motif_change"] = dmot
            entry["motif_completeness_error"] = abs(sum(dmot.values()) - (Jp - J))
        report["metrics"].append(entry)
    # fate: where the mass finally leaves the system (sum of d_i z_i = total initial mass)
    fate0 = d * z; fate1 = d2 * zp
    report["fate"] = {"before": fate0, "after": fate1, "mass_balance_error": float(abs(fate1.sum() - m0.sum()) / max(m0.sum(), 1e-300))}
    # responsible media: change of each compartment's contribution to every metric
    report["contrib_change"] = (W * (zp - z)[:, None])
    T, Tp = float(z.sum()), float(zp.sum())
    tol = 1e-9 * max(T, 1e-300)
    comp_up = [i for i in range(n) if zp[i] > z[i] + max(1e-9 * z[i], tol)]
    report.update({"dT": Tp - T, "z": z, "zp": zp, "P": P, "Pp": Pp, "compartments_up": comp_up,
                   "names": names, "changes": changes, "removal": removal})
    dJs = np.array([m["dJ"] for m in report["metrics"]])
    Js = np.array([abs(m["J"]) for m in report["metrics"]])
    report["paradox"] = {
        "P1_purification": bool(Tp < T - tol and comp_up),
        "P3_risk_migration": bool(np.any(dJs < -1e-9 * Js) and np.any(dJs > 1e-9 * Js)),
    }
    signs = np.sign(np.where(np.abs(dJs) <= 1e-9 * np.maximum(Js, 1e-300), 0.0, dJs))
    report["verdict"] = ("safe" if np.all(signs <= 0) and np.any(signs < 0) else
                         "harmful" if np.all(signs >= 0) and np.any(signs > 0) else
                         "paradoxical" if (np.any(signs < 0) and np.any(signs > 0)) else "no effect")
    if t_peak is not None:
        M0 = simulate(A, m0, t_peak); M1 = simulate(Ap, m0, t_peak)
        up = [i for i in range(n) if M1[:, i].max() > M0[:, i].max() * (1 + 1e-6) + 1e-15]
        report["peak_up"] = up
        report["paradox"]["P4_peak_persistence"] = bool(Tp < T - tol and up)
    return report


def answers(rep, top=3):
    """The seven EIX questions, answered from computed quantities only."""
    nm = rep["names"]; out = {}
    out["how much"] = {m["name"]: (m["dJ"], m["dJ"] / m["J"] if m["J"] else np.nan) for m in rep["metrics"]}
    out["why"] = {m["name"]: sorted(m["attribution"].items(), key=lambda kv: -abs(kv[1]))[:top] for m in rep["metrics"]}
    cc = rep["contrib_change"]
    out["which media"] = {m["name"]: [(nm[i], float(cc[i, l])) for i in np.argsort(-np.abs(cc[:, l]))[:top] if cc[i, l] != 0]
                          for l, m in enumerate(rep["metrics"])}
    out["which motifs"] = {m["name"]: sorted(m.get("motif_change", {}).items(), key=lambda kv: -abs(kv[1]))[:top] for m in rep["metrics"]}
    f0, f1 = rep["fate"]["before"], rep["fate"]["after"]
    tot = max(f0.sum(), 1e-300)
    sinks = [(nm[i], float((f1[i] - f0[i]) / tot)) for i in np.argsort(-np.abs(f1 - f0))[:top] if abs(f1[i] - f0[i]) > 1e-12 * tot]
    out["removed or moved"] = {"sink_share_change": sinks, "compartments_with_higher_burden": [nm[i] for i in rep["compartments_up"]]}
    out["verdict"] = rep["verdict"]
    out["verifiable"] = {"attribution completeness (max rel.)": max(m["completeness_error"] / max(abs(m["J"]), 1e-300) for m in rep["metrics"]),
                         "motif completeness (max rel.)": max(m.get("motif_completeness_error", 0.0) / max(abs(m["J"]), 1e-300) for m in rep["metrics"]),
                         "mass balance of fate": rep["fate"]["mass_balance_error"]}
    return out


def render(rep, top=2):
    """Symbolic explanation templates filled with computed quantities."""
    nm = rep["names"]
    lines = []
    for l, m in enumerate(rep["metrics"]):
        direction = "reduces" if m["dJ"] < 0 else "increases" if m["dJ"] > 0 else "does not change"
        rel = f" ({100 * m['dJ'] / m['J']:+.1f}%)" if abs(m["J"]) > 0 else ""
        lines.append(f"The intervention {direction} {m['name']} by {abs(m['dJ']):.3g}{rel}.")
        att = sorted(m["attribution"].items(), key=lambda kv: -abs(kv[1]))[:top]
        for key, val in att:
            if key[0] == "d":
                i = key[1]
                dd = dict(rep["removal"])[i]
                action = "Increased" if dd > 0 else "Decreased"
                lines.append(f"  {action} removal in {nm[i]} contributes {val:+.3g} "
                             f"(baseline potential of {nm[i]}: P = {rep['P'][i, l]:.3g}).")
            else:
                i, j = key
                Pj, Pi = rep["P"][j, l], rep["P"][i, l]
                lines.append(f"  Transfer {nm[i]} -> {nm[j]} ({'strengthened' if next(de for a,b,de in rep['changes'] if (a,b)==(i,j))>0 else 'weakened'}) contributes {val:+.3g}: baseline destination has "
                             f"{'higher' if Pj > Pi else 'lower' if Pj < Pi else 'equal'} {m['name'].lower()} potential (P = {Pj:.3g} vs {Pi:.3g}).")
        for k, v in sorted(m.get("motif_change", {}).items(), key=lambda kv: -abs(kv[1]))[:top]:
            if abs(v) < 1e-12 * max(abs(m["J"]), 1e-300):
                continue
            if k.startswith("H["):
                lines.append(f"  Long pathways crossing the component chain {k} change by {v:+.3g}.")
            elif k == "monad":
                lines.append(f"  Walks that never leave their source change by {v:+.3g}.")
            else:
                lines.append(f"  Pathway class {k} changes by {v:+.3g}.")
    if rep["paradox"]["P1_purification"]:
        up = ", ".join(nm[i] for i in rep["compartments_up"])
        lines.append(f"Purification paradox: total persistence falls by {abs(rep['dT']):.3g} "
                     f"while the cumulative burden rises in {up}.")
    if rep["paradox"]["P3_risk_migration"]:
        lines.append("Risk migration: at least one risk metric falls while another rises.")
    if rep["paradox"].get("P4_peak_persistence"):
        lines.append("Peak-persistence paradox: total persistence falls while a compartment peak rises in "
                     + ", ".join(nm[i] for i in rep["peak_up"]) + ".")
    return "\n".join(lines)


def shapley_exact(K, d, m0, w, changes, removal=None):
    """Exact Shapley values of Delta J over all individual changes (transfers first,
    then removals; 2^m resolvent evaluations)."""
    K = np.asarray(K, float); d = np.asarray(d, float)
    changes, removal = normalize_changes(K, changes, removal)
    players = [("k", c) for c in changes] + [("d", r) for r in (removal or [])]
    m = len(players)
    cache = {}

    def J_of(S):
        if S in cache:
            return cache[S]
        ch = [players[k][1] for k in S if players[k][0] == "k"]
        rm = [players[k][1] for k in S if players[k][0] == "d"]
        K2, d2, _, _ = apply_changes(K, d, ch, rm)
        A2 = state_matrix(K2, d2)
        if not is_stable(A2):
            raise ValueError("a coalition of changes destroys stability; Shapley values are undefined")
        v = float(np.asarray(w) @ resolvent(A2) @ np.asarray(m0, float))
        cache[S] = v
        return v

    phi = np.zeros(m)
    for k in range(m):
        others = [x for x in range(m) if x != k]
        for r in range(m):
            for S in itertools.combinations(others, r):
                wgt = factorial(r) * factorial(m - r - 1) / factorial(m)
                phi[k] += wgt * (J_of(tuple(sorted(S + (k,)))) - J_of(tuple(sorted(S))))
    return phi, len(cache)


def explain_complete(K, d, m0, W, changes, removal=None, *, keep=None, rate_box=None,
                     motifs=True, motif_eps=0.05, **kwargs):
    """One-call EIX with optional exact static distillation and rate-box checks.

    Robust finite single-edge signs use the potential separation certificate;
    strict risk effects require source reachability. Joint transfer changes are
    not certified by independent edge signs here. All rate boxes are checked
    at their minimum graph (path to removal); failure is reported as unresolved.
    """
    from .hypermotif import adaptive_dictionary
    from .rpkd import schur_distill
    from .fuzzy import sign_certify
    K,d,m0,W = map(lambda x: np.asarray(x,float), (K,d,m0,W))
    W = W[:,None] if W.ndim==1 else W
    rep=explain(K,d,m0,W,changes,removal,motifs=motifs,**kwargs)
    ch,rm=rep['changes'],rep['removal']
    if motifs:
        vals=[m['motif_change'] for m in rep['metrics']]
        keys,cover=adaptive_dictionary(vals,eps=motif_eps)
        per_metric=[sum(abs(v.get(k,0)) for k in keys)/sum(map(abs,v.values())) if sum(map(abs,v.values())) else 1. for v in vals]
        rep['adaptive']={'classes':keys,'mean_coverage':float(np.mean(per_metric)),'per_metric_coverage':per_metric,'target':1-motif_eps}
    if keep is not None:
        K2,d2,_,_=apply_changes(K,d,ch,rm)
        S=sorted(set(keep)|{i for i,j,_ in ch}|{j for i,j,_ in ch}|{i for i,_ in rm})
        if not S: raise ValueError('keep must contain at least one compartment')
        a,b=[schur_distill(state_matrix(k,x),m0,W,S) for k,x in [(K,d),(K2,d2)]]
        def risk_red(r): return r['W_red'].T @ np.linalg.solve(-r['A_red'],r['m_red'])+r['J0']
        delta=risk_red(b)-risk_red(a); full=np.array([m['dJ'] for m in rep['metrics']])
        rep['distillation']={'retained':S,'delta':delta,'max_abs_error':float(np.max(abs(delta-full))),'compression':len(d)/len(S)}
    if rate_box is not None:
        kl,kh,dl,dh=map(lambda x:np.asarray(x,float),rate_box)
        if (kl.shape!=K.shape or kh.shape!=K.shape or dl.shape!=d.shape or dh.shape!=d.shape or
            np.any(kl<0) or np.any(dl<0) or np.any(kl>K) or np.any(K>kh) or np.any(dl>d) or np.any(d>dh)):
            raise ValueError('rate box must be nonnegative and enclose the nominal model')
        robust={'class':'uncertain','reason':'joint or unsupported intervention'}
        try:
            kl2,dl2,_,_=apply_changes(kl,dl,ch,rm)
            if not is_stable(state_matrix(kl,dl)) or not is_stable(state_matrix(kl2,dl2)):
                robust['reason']='stability not guaranteed at minimum graph'
            elif not ch and rm and all(dd>=0 for _,dd in rm):
                robust={'class':'guaranteed non-increasing','reason':'pure removal comparison'}
            elif len(ch)==1 and not rm:
                i,j,dd=ch[0]
                signs,_,_=sign_certify(kl,kh,dl,dh,W,[(i,j)])
                s=signs[(i,j)]
                if dd<0: s=[{'safe':'harmful','harmful':'safe'}.get(x,x) for x in s]
                if dd==0: s=['no effect']*len(s)
                # Non-strict classification avoids assuming an occupied source.
                cls='guaranteed non-increasing' if all(x=='safe' for x in s) else 'guaranteed non-decreasing' if all(x=='harmful' for x in s) else 'uncertain'
                robust={'class':cls,'potential_signs':s,'reason':'single-edge potential certificate; strict effect requires source occupancy'}
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            robust['reason']=str(exc)
        rep['robust']=robust
    return rep
