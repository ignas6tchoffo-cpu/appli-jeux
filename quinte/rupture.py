"""« Méthode rupture » : une troisième méthode Quinté+, pensée pour un petit budget (combiné 6 en Flexi 25 % = 3 €,
parfois combiné 7 en Flexi 25 % = 10,50 €, ou un unitaire à 2 €). Les deux autres méthodes ne sont pas modifiées.

Idée : ne PAS partir des pronostics ni du classement de la foule. L'étude de 2014-2026 (essais_pmu/rupture et
rupture2) montre que le public du Quinté+ surjoue les favoris ET les combinaisons « folles » (3-4 gros outsiders),
et délaisse les chevaux « du milieu » (rangs de cote 4 à 8). La méthode prend donc, par rang de cote (cote vue
~15 min avant le départ) :
- 1 favori (le n°1 de la cote : il est dans les 5 deux fois sur trois) ;
- le « milieu » : les rangs 4, 5, 6 et 7 ;
- un plus long : le rang 9 ;
- pour un combiné 7, on ajoute le rang 8.
Jamais les rangs 2 et 3 ensemble avec le favori (c'est ce que tout le monde joue), jamais 3-4 gros outsiders.

Choix fait sur 2014-2021 parmi 16 variantes (avec ou sans signaux « négligés » comme le déferré des 4), validé sur
2022-2023 (la version simple par rang a battu la version à signaux), puis testé UNE fois sur 2024-2026.
L'ordre écrit va du mieux coté au moins bien coté : c'est le seul ordre qui a tenu sur toutes les périodes
(le « meilleur ordre » de 2014-2023 s'est effondré en 2024-2026).
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .audacieuse import NOM_RUPTURE, proba_ensembles, rapport_estime
from .config import Regles, charger_regles

NOM = NOM_RUPTURE
ORDRE_DEFAUT = [1, 4, 5, 6, 7, 9, 8, 10, 11, 2, 3]
GALOP = ("PLAT", "HAIE", "STEEPLECHASE", "CROSS")
# tickets conseillés : (clé, libellé, formule, nb de chevaux, Flexi %)
TICKETS = [("c6", "Combiné 6 en Flexi 25 %", "combine", 6, 25),
           ("c7", "Combiné 7 en Flexi 25 %", "combine", 7, 25),
           ("unitaire", "Unitaire", "unitaire", 5, 100)]


def reglages(R: Optional[Regles] = None) -> dict:
    R = R or charger_regles()
    ordre = R.valeur("rupture", "ordre_rangs", defaut=ORDRE_DEFAUT) or ORDRE_DEFAUT
    return {"ordre": [int(x) for x in ordre], "jours": str(R.valeur("rupture", "jours", defaut="ouvertes")),
            "lam": float(R.valeur("rupture", "lambda_chances", defaut=0.85)),
            "simple_rang": int(R.valeur("rupture", "simple_rang", defaut=4))}


def course_ouverte(cote_favori, discipline, categorie) -> bool:
    """Course « ouverte » (connu avant le départ) : favori à plus de 5 contre 1, ou handicap au galop.
    Sur 2014-2026, ces courses finissent 1,5 à 2 fois plus souvent avec au plus 1 des 5 favoris à l'arrivée."""
    try:
        fav = float(cote_favori)
    except (TypeError, ValueError):
        fav = 0.0
    if fav != fav:                       # NaN
        fav = 0.0
    return bool(fav > 5 or (str(discipline) in GALOP and "HANDICAP" in str(categorie or "")))


def _cotes(g: pd.DataFrame) -> pd.Series:
    """Cote utilisée pour les rangs : « cote » (déjà la cote vue avant le départ dans le rétro-test), sinon la cote
    en direct, sinon la cote de référence."""
    for col in ("cote", "cote_direct", "cote_reference"):
        if col in g and pd.to_numeric(g[col], errors="coerce").gt(0).any():
            return pd.to_numeric(g[col], errors="coerce").where(lambda s: s > 0)
    return pd.Series(np.nan, index=g.index)


def rangs(g: pd.DataFrame) -> Dict[int, int]:
    """{numéro: rang de cote} (1 = favori). Les chevaux sans cote sont mis à la fin, par numéro."""
    g = g.assign(_c=_cotes(g).fillna(1e9), _n=g["num"].astype(int)).sort_values(["_c", "_n"], kind="stable")
    return {int(n): i + 1 for i, n in enumerate(g["_n"])}


def classement(g: pd.DataFrame, R: Optional[Regles] = None) -> List[int]:
    """Tous les chevaux dans l'ordre de la méthode : favori, rangs 4-7, rang 9, rang 8, puis les autres."""
    ordre = reglages(R)["ordre"]
    rg = rangs(g)
    par_rang = {r: n for n, r in rg.items()}
    out = [par_rang[r] for r in ordre if r in par_rang]
    return out + [par_rang[r] for r in sorted(par_rang) if par_rang[r] not in out]


def simple(g: pd.DataFrame, R: Optional[Regles] = None) -> Optional[int]:
    """Simple gagnant de la méthode : le cheval du rang 4 (premier du « milieu »)."""
    r = reglages(R)["simple_rang"]
    for n, x in rangs(g).items():
        if x == r:
            return n
    return None


def ouverte(g: pd.DataFrame) -> bool:
    cat = next((g[c].iloc[0] for c in ("categorie_course", "categorie") if c in g and len(g)), "")
    disc = g["discipline"].iloc[0] if "discipline" in g and len(g) else ""
    return course_ouverte(_cotes(g).min(), disc, cat)


def _poids(g: pd.DataFrame, lam: float = 1.0) -> Dict[int, float]:
    c = _cotes(g)
    c = c.fillna(c.max() * 2 if c.notna().any() else 100.0)
    p = 1.0 / c
    p = p / p.sum()
    return dict(zip(g["num"].astype(int), (p ** lam).to_numpy(float)))


def chances(g: pd.DataFrame, nums: List[int], k: int = 5, lam: float = 0.85) -> dict:
    """Chances (estimées avec la cote, aplatie par lam) que le désordre / l'ordre tombe dans ce ticket, et popularité
    (selon la cote, sans aplatir) de chaque combinaison de 5 du ticket."""
    w = _poids(g, lam)
    q = _poids(g, 1.0)
    num = list(w)
    pos = {n: i for i, n in enumerate(num)}
    W = np.array([w[n] for n in num])
    Q = np.array([q[n] for n in num])
    nums = [n for n in nums if n in pos]
    if len(nums) < k:
        return {}
    ens = np.array([[pos[n] for n in c] for c in combinations(nums, k)])
    p = proba_ensembles(W, ens)
    qq = proba_ensembles(Q, ens)
    out = {"p_desordre": float(p.sum()), "q": qq, "p": p}
    if len(nums) == k:
        out["p_ordre"] = float(proba_ensembles(W, ens, ordre=True)[0])
        out["q_ordre"] = float(proba_ensembles(Q, ens, ordre=True)[0])
    return out


def proposition(g: pd.DataFrame, R: Optional[Regles] = None, calib: Optional[dict] = None) -> dict:
    """Ce que le générateur affiche pour la méthode rupture : tickets, chances « 1 sur… », prix, gains estimés."""
    R = R or charger_regles()
    cfg = reglages(R)
    g = g.reset_index(drop=True)
    cl = classement(g, R)
    rg = rangs(g)
    mise = R.mise_base("QUINTE_PLUS", "pdv")
    out = {"classement": cl, "ouverte": ouverte(g), "rangs": rg, "simple": simple(g, R), "tickets": {}}
    for cle, lib, formule, n, fl in TICKETS:
        nums = cl[:n]
        if len(nums) < n:
            continue
        ch = chances(g, nums, 5, cfg["lam"])
        if not ch:
            continue
        nb = 1 if formule == "unitaire" else len(ch["p"])
        x = {"libelle": lib, "formule": formule, "nums": nums, "flexi": fl, "prix": nb * mise * fl / 100,
             "nb_combinaisons": nb, "p_desordre": ch["p_desordre"], "p_ordre": ch.get("p_ordre")}
        if calib and calib.get("desordre"):
            # gain si le désordre tombe : moyenne des rapports estimés des combinaisons, pondérée par leurs chances
            r = np.array([rapport_estime(float(v), calib["desordre"]) or 0.0 for v in ch["q"]])
            x["gain_desordre"] = float((r * ch["p"]).sum() / max(ch["p"].sum(), 1e-300)) * mise * fl / 100
            if formule == "unitaire" and calib.get("ordre") and ch.get("q_ordre"):
                ro = rapport_estime(ch["q_ordre"], calib["ordre"])
                x["gain_ordre"] = ro * mise * fl / 100 if ro else None
        out["tickets"][cle] = x
    return out


def un_sur(p: Optional[float]) -> str:
    if not p or p <= 0:
        return "?"
    return f"{max(1, round(1 / p)):,}".replace(",", " ")
