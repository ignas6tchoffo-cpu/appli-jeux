"""Option « + 1 ou 2 délaissés » de la méthode actuelle (Quinté+).

Un délaissé = un cheval à partir du 9e rang de cote (cote vue ~15 min avant, ou cote du moment dans le générateur).
Parmi eux, on prend ceux que notre modèle juge les plus capables d'être dans les 5 (p_top5), et on les met à la place
des DERNIERS chevaux du ticket de la méthode actuelle. Étude : essais_pmu/delaisses/ (réglage 2016-2023, test
2024-2026) : un délaissé choisi ainsi arrive dans les 5 environ 3 fois sur 10, contre 1 fois sur 5 au hasard.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from . import audacieuse as AU

RANG_MIN = 9
CHOIX = [0, 1, 2]


def nom(k: int) -> str:
    return AU.NOM_ACTUELLE if not k else f"Actuelle + {k} délaissé" + ("s" if k > 1 else "")


NOMS = [nom(1), nom(2)]


def est_delaisse(methode: Optional[str]) -> bool:
    return bool(methode) and str(methode) in NOMS


def rangs_cote(g: pd.DataFrame) -> pd.Series:
    """Rang de cote (1 = favori) ; les chevaux sans cote passent derrière."""
    c = pd.to_numeric(g["cote"], errors="coerce").fillna(9999.0)
    o = pd.DataFrame({"c": c.to_numpy(), "n": g["num"].astype(int).to_numpy()}).sort_values(["c", "n"])
    r = pd.Series(np.arange(1, len(o) + 1), index=o.index)
    return pd.Series(r.sort_index().to_numpy(), index=g.index)


def delaisses(g: pd.DataFrame) -> List[int]:
    """Les délaissés (rang de cote ≥ 9), du plus prometteur au moins prometteur selon notre modèle (p_top5, sinon
    p_gagne, sinon la cote)."""
    if g is None or not len(g):
        return []
    g = g.assign(_rang=rangs_cote(g))
    d = g[g["_rang"] >= RANG_MIN]
    col = "p_top5" if "p_top5" in d and d["p_top5"].notna().any() else ("p_gagne" if "p_gagne" in d else None)
    if col is None:
        return [int(x) for x in d.sort_values("_rang")["num"]]
    return [int(x) for x in d.assign(_v=-d[col].fillna(0)).sort_values(["_v", "_rang"])["num"]]


def ajouter(cl: List[int], dels: List[int], n: int, k: int) -> List[int]:
    """Les n chevaux du ticket : les n-k premiers de la méthode, puis les k délaissés choisis (pas déjà pris)."""
    cl = [int(x) for x in cl]
    if not k:
        return cl[:n]
    garde = cl[:n - k]
    ajout = [x for x in dels if x not in garde][:k]
    reste = [x for x in cl if x not in garde and x not in ajout]
    return (garde + ajout + reste)[:n]


def classement(cl: List[int], dels: List[int], k: int, n: int = 6) -> List[int]:
    """Classement complet : le ticket de n chevaux (avec ses délaissés à la fin), puis les autres chevaux."""
    t = ajouter(cl, dels, n, k)
    return t + [int(x) for x in cl if int(x) not in t]
