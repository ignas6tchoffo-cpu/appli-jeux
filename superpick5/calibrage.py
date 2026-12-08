"""Rapports estimés du Super Pick5 : relation (log-linéaire) entre la popularité de l'arrivée selon la cote (q,
Plackett-Luce) et le vrai rapport pour une mise de base de 2 €, apprise sur les Super Pick5 déjà courus.
Super Désordre : rapport du Désordre × le rapport médian Super Désordre / Désordre observé.
Peu de courses pour l'instant (une par jour depuis le 05/11/2026) : c'est un ORDRE DE GRANDEUR."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from quinte.audacieuse import proba_ensembles

MIN_COURSES = 15


def lignes_calibrage(t: pd.DataFrame, rap: Dict[int, List[dict]], canal: str = "pdv", jeu: str = "sp5",
                     pari: str = "SUPER_PICK5") -> pd.DataFrame:
    from .methodes import id_local
    out = []
    d = t[(t["jeu"] == jeu) & t["cote"].notna()]
    for cid, g in d.groupby("course_id"):
        lr = [x for x in rap.get(id_local(int(cid)), []) if x["type_pari"] == pari and x["canal"] == canal]
        if not lr:
            continue
        g = g.reset_index(drop=True)
        arr = g[g["place"].between(1, 5)].sort_values("place")
        if len(arr) != 5:
            continue
        idx = np.array([list(arr.index)])
        q = g["p_marche"].to_numpy(float)
        val = lambda mot: max([x["dividende_base"] or 0 for x in lr if _rang(x["libelle"]) == mot], default=0)
        out.append({"course_id": int(cid), "date": g["date_course"].iloc[0], "q_desordre": float(proba_ensembles(q, idx)[0]),
                    "q_ordre": float(proba_ensembles(q, idx, ordre=True)[0]), "desordre": val("désordre"),
                    "super": val("super désordre"), "ordre": val("ordre")})
    return pd.DataFrame(out)


def _rang(lib: str) -> str:
    low = str(lib).lower()
    if "np" in low.split()[-1:] or " np" in low:
        return "np"
    if "super d" in low:
        return "super désordre"
    if "désordre" in low or "desordre" in low:
        return "désordre"
    if "ordre" in low:
        return "ordre"
    return ""


def calibrer(lignes: pd.DataFrame) -> dict:
    out = {"n": int(len(lignes))}
    for quoi, qcol in (("desordre", "q_desordre"), ("ordre", "q_ordre")):
        d = lignes[(lignes.get(quoi, 0) > 0) & (lignes.get(qcol, 0) > 0)] if len(lignes) else lignes
        if len(d) < MIN_COURSES:
            continue
        b, a = np.polyfit(np.log(d[qcol].to_numpy()), np.log(d[quoi].to_numpy()), 1)
        out[quoi] = (float(a), float(b))
    if len(lignes):
        d = lignes[(lignes["desordre"] > 0) & (lignes["super"] > 0)]
        if len(d) >= MIN_COURSES:
            out["ratio_super"] = float(np.median(d["super"] / d["desordre"]))
    return out


def estime(q: float, coefs) -> Optional[float]:
    if not coefs or not q or q <= 0:
        return None
    a, b = coefs
    return float(np.exp(a + b * np.log(q)))
