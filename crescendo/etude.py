"""Étude des comportements du Crescendo : chaque constat est comparé à ce que donnerait le hasard."""
from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from math import comb
from typing import Dict, List

import numpy as np

from . import config as CF
from . import criteres as K
from .moteur import Historique, grilles_hasard, rendement_theorique


def frequences(h: Historique, t: int = None) -> List[dict]:
    t = len(h) if t is None else t
    c = Counter(int(n) for n in h.nums[:t].ravel())
    att = t * 10 / 25
    last = {}
    for i in range(t):
        for n in h.nums[i]:
            last[int(n)] = i
    return [{"Numéro": n, "Sorties": c[n], "Attendu (hasard)": round(att, 1), "Écart": round(c[n] - att, 1),
             "Part des tirages": f"{c[n] / t:.0%}" if t else "–",
             "Retard (tirages)": t - 1 - last[n] if n in last else None} for n in range(1, 26)]


def khi2_frequences(h: Historique, sims: int = 400, graine: int = 3) -> Dict[str, float]:
    t = len(h)
    att = t * 10 / 25
    c = np.bincount(h.nums.ravel(), minlength=26)[1:]
    k = float(((c - att) ** 2 / att).sum())
    rng = np.random.default_rng(graine)
    plus = 0
    for _ in range(sims):
        s = np.bincount(grilles_hasard(t, rng).ravel(), minlength=26)[1:]
        plus += ((s - att) ** 2 / att).sum() >= k
    return {"khi2": k, "p": plus / sims}


def communs_precedent(h: Historique) -> List[dict]:
    t = len(h)
    ov = Counter(int(bin(int(h.masques[i]) & int(h.masques[i - 1])).count("1")) for i in range(1, t))
    return [{"Numéros repris du tirage précédent": k, "Tirages": ov.get(k, 0),
             "Hasard": round((t - 1) * CF.proba_bons(k), 1)} for k in range(0, 9)]


def comparer_mesures(h: Historique, n_hasard: int = 100_000, graine: int = 5) -> Dict[str, List[dict]]:
    """Répartition de chaque mesure de forme : vrais tirages contre grilles au hasard."""
    F = K.formes(h.nums)
    R = K.formes(grilles_hasard(n_hasard, np.random.default_rng(graine)))
    t = len(h)
    out = {}
    for m in K.MESURES:
        if m.cle not in F or m.cle == "somme":
            continue
        a, b = Counter(F[m.cle].tolist()), Counter(R[m.cle].tolist())
        out[m.libelle] = [{"Valeur": int(v), "Vrais tirages": a.get(v, 0), "Hasard": round(b.get(v, 0) / n_hasard * t, 1)}
                          for v in sorted(set(a) | set(b))]
    s, sr = F["somme"], R["somme"]
    tr = [(55, 99), (100, 109), (110, 119), (120, 129), (130, 139), (140, 149), (150, 159), (160, 205)]
    out["Somme des 10 numéros"] = [{"Valeur": f"{a} à {b}", "Vrais tirages": int(((s >= a) & (s <= b)).sum()),
                                    "Hasard": round(((sr >= a) & (sr <= b)).mean() * t, 1)} for a, b in tr]
    return out


def motifs_vs_hasard(h: Historique, vr: K.ValeursReelles, n_hasard: int = 60_000, graine: int = 9) -> List[dict]:
    R = K.formes(grilles_hasard(n_hasard, np.random.default_rng(graine)))
    R["max"] = np.zeros(n_hasard)
    t = len(h)
    lignes = []
    for mo in K.MOTIFS:
        if mo.cle in ("rep9", "rep8"):
            continue
        idx = vr.motifs_idx[mo.cle]
        ec = K.ecarts_motif(vr, mo.cle)
        p = float(np.mean(mo.test(R)))
        lignes.append({"Motif": mo.libelle, "Vrais tirages": len(idx), "Hasard": round(p * t, 1),
                       "Écart moyen (tirages)": round(float(np.mean(ec)), 1) if ec else None,
                       "Écart attendu": round(1 / p, 1) if p else None,
                       "Plus court": min(ec) if ec else None, "Plus long": max(ec) if ec else None,
                       "Dernier il y a": K.attente_motif(vr, mo.cle)})
    return lignes


def reprises(h: Historique, vr: K.ValeursReelles) -> List[dict]:
    """Tirages qui reprennent 9, 8, 7 numéros d'un tirage passé (meilleur score avec un tirage d'avant)."""
    mx = np.array(vr.valeurs["max"], dtype=float)
    lignes = []
    for k in (9, 8, 7):
        idx = [vr.debut + i for i, v in enumerate(mx) if v >= k]
        ec = [b - a for a, b in zip(idx, idx[1:])]
        lignes.append({"Numéros repris d'un tirage passé": f"{k} ou plus", "Tirages": len(idx),
                       "Écart moyen (tirages)": round(float(np.mean(ec)), 1) if ec else None,
                       "Plus court": min(ec) if ec else None, "Plus long": max(ec) if ec else None,
                       "Dernier il y a": (len(h) - idx[-1]) if idx else None})
    return lignes


def par_heure(h: Historique) -> List[dict]:
    lignes = []
    for hh in CF.HEURES:
        idx = [i for i in range(len(h)) if int(h.heures[i]) == hh]
        if not idx:
            continue
        ev = [rendement_theorique(h, i) for i in idx]
        lignes.append({"Heure": f"{hh}h", "Tirages": len(idx), "Jackpots gagnés": int(sum(h.jackpot_gagne(i) for i in idx)),
                       "Rendement moyen pour 1 €": round(float(np.mean(ev)), 2),
                       "Plus bas": round(float(np.min(ev)), 2), "Plus haut": round(float(np.max(ev)), 2)})
    return lignes


def dix_neuf_heures(h: Historique) -> List[dict]:
    """Tirage de 19h selon le montant du jackpot à 19h (connu dès le résultat de 18h)."""
    par = defaultdict(list)
    for i in range(len(h)):
        if int(h.heures[i]) == 19 and h.rapports_connus(i):
            par[int(h.jackpot[i])].append((rendement_theorique(h, i), h.jackpot_gagne(i)))
    return [{"Jackpot à 19h": CF.euros(k, 0), "Samedis": len(v), "Jackpot gagné à 19h": sum(w for _, w in v),
             "Rendement moyen pour 1 €": round(float(np.mean([e for e, _ in v])), 2)} for k, v in sorted(par.items())]


def lettres(h: Historique) -> List[dict]:
    c = Counter(h.lettres)
    t = len(h)
    return [{"Lettre": l, "Sorties": c.get(l, 0), "Attendu (hasard)": round(t / 6, 1)} for l in CF.LETTRES]


def jackpots(h: Historique) -> List[dict]:
    return [{"Tirage": h.libelle(i), "Grilles gagnantes": int(h.gagnants[i, 0]),
             "Jackpot": CF.euros(float(h.jackpot[i]), 0),
             "Par grille": CF.euros(float(h.rapports[i, 0]), 0)} for i in range(len(h) - 1, -1, -1)
            if h.jackpot_gagne(i)]


def proches(h: Historique, mini: int = 9) -> List[dict]:
    out = []
    for i in range(len(h)):
        for j in range(i + 1, len(h)):
            k = bin(int(h.masques[i]) & int(h.masques[j])).count("1")
            if k >= mini:
                com = sorted(set(h.nums[i].tolist()) & set(h.nums[j].tolist()))
                out.append({"Premier tirage": h.libelle(i), "Second tirage": h.libelle(j), "Communs": k,
                            "Écart (tirages)": j - i, "Numéros communs": " ".join(map(str, com))})
    return out
