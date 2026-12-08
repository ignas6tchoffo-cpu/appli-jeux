"""« Méthode audacieuse » : une deuxième méthode Quinté+, à côté de la méthode actuelle (qui n'est pas modifiée).

Idée (logique du pari mutuel) : à chances égales d'être juste, une combinaison que PEU de joueurs ont jouée paie
beaucoup plus. On compare donc, pour chaque combinaison possible de 5 chevaux :
- ses chances selon NOTRE modèle (probabilité « réelle » estimée : forme, driver, entraîneur, ferrure... + cote) ;
- sa popularité, estimée avec les cotes (probabilité « du public », modèle de Harville / Plackett-Luce).
On choisit la combinaison qui maximise   log(chances selon nous) − α × log(chances selon le public)
parmi les combinaisons formées avec les N chevaux les mieux classés par notre modèle, avec au moins un cheval
« solide » (un des 2 premiers de notre modèle).
- α = 0 : on joue le plus probable (≈ la méthode actuelle) ;
- α = 1 : on joue la meilleure espérance de gain « théorique » (souvent irréaliste) ;
- entre les deux : des combinaisons encore crédibles mais délaissées par le public, donc qui paient plus.

Les réglages (α, N, nombre de solides) ont été choisis UNIQUEMENT sur 2016-2023, puis figés (config/quinte.yaml,
rubrique « audacieuse »). Le rétro-test se fait sur 2024 → aujourd'hui, jamais vu.
"""
from __future__ import annotations

from itertools import combinations, permutations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import Regles, charger_regles

NOM = "Méthode audacieuse"
NOM_ACTUELLE = "Méthode actuelle"
NOM_RUPTURE = "Méthode rupture"          # troisième méthode (quinte/rupture.py)
METHODES = [NOM_ACTUELLE, NOM, NOM_RUPTURE]

_PERMS: Dict[int, np.ndarray] = {}
_COMBIS: Dict[Tuple[int, int], np.ndarray] = {}


def reglages(R: Optional[Regles] = None) -> dict:
    R = R or charger_regles()
    return {"alpha": float(R.valeur("audacieuse", "alpha", defaut=0.5)),
            "pool": int(R.valeur("audacieuse", "chevaux_candidats", defaut=10)),
            "solides": int(R.valeur("audacieuse", "solides_parmi", defaut=2)),
            "simple_cote_min": float(R.valeur("audacieuse", "simple_cote_min", defaut=6)),
            "simple_cote_max": float(R.valeur("audacieuse", "simple_cote_max", defaut=30))}


def _perms(k: int) -> np.ndarray:
    if k not in _PERMS:
        _PERMS[k] = np.array(list(permutations(range(k))), dtype=int)
    return _PERMS[k]


def _combis(n: int, k: int) -> np.ndarray:
    if (n, k) not in _COMBIS:
        _COMBIS[(n, k)] = np.array(list(combinations(range(n), k)), dtype=int)
    return _COMBIS[(n, k)]


def proba_ensembles(w: np.ndarray, ens: np.ndarray, ordre: bool = False) -> np.ndarray:
    """Plackett-Luce : probabilité que les k premiers soient exactement chaque ensemble (en désordre), ou dans
    l'ordre donné si ordre=True. w : poids des chevaux (somme quelconque), ens : (n_ens, k) indices."""
    w = np.asarray(w, float)
    W = w.sum()
    if ordre:
        seq = w[ens][:, None, :]
    else:
        seq = w[ens][:, _perms(ens.shape[1])]                 # (n_ens, k!, k)
    cum = np.cumsum(seq, axis=-1) - seq                       # poids déjà « sortis » avant chaque place
    p = np.prod(seq / np.maximum(W - cum, 1e-300), axis=-1)
    return p[:, 0] if ordre else p.sum(axis=1)


def choisir(p: np.ndarray, q: np.ndarray, k: int = 5, alpha: float = 0.5, pool: int = 10,
            solides: int = 2) -> Tuple[List[int], dict]:
    """Indices (dans p) des k chevaux choisis, dans l'ordre de notre modèle, et quelques chiffres.
    p : chances de gagner selon notre modèle, q : selon la cote (public)."""
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    n = len(p)
    if n < k:
        return [], {}
    rang = np.argsort(-p, kind="stable")
    cand = rang[:min(pool, n)]
    ens = cand[_combis(len(cand), k)]
    if solides > 0:
        top = set(rang[:solides].tolist())
        ok = np.array([bool(top & set(e.tolist())) for e in ens])
        ens = ens[ok]
    pp = proba_ensembles(p, ens)
    pq = proba_ensembles(q, ens)
    score = np.log(np.maximum(pp, 1e-300)) - alpha * np.log(np.maximum(pq, 1e-300))
    i = int(np.argmax(score))
    choix = sorted(ens[i].tolist(), key=lambda j: -p[j])
    plus_probable = int(np.argmax(pp))
    return choix, {"p_desordre": float(pp[i]), "q_desordre": float(pq[i]),
                   "p_ordre": float(proba_ensembles(p, np.array([choix]), ordre=True)[0]),
                   "q_ordre": float(proba_ensembles(q, np.array([choix]), ordre=True)[0]),
                   "p_desordre_max": float(pp[plus_probable]), "q_desordre_max": float(pq[plus_probable])}


def ticket_course(g: pd.DataFrame, R: Optional[Regles] = None, k: int = 5) -> Tuple[List[int], dict]:
    """g : partants d'UNE course avec p_gagne (notre modèle) et p_marche (cote). Numéros choisis + chiffres."""
    cfg = reglages(R)
    g = g.reset_index(drop=True)
    q = g["p_marche"].fillna(g["p_marche"].min() if g["p_marche"].notna().any() else 1.0 / len(g)).to_numpy(float)
    idx, info = choisir(g["p_gagne"].to_numpy(float), q, k, cfg["alpha"], cfg["pool"], cfg["solides"])
    return [int(g.loc[i, "num"]) for i in idx], info


def classement(g: pd.DataFrame, R: Optional[Regles] = None) -> List[int]:
    """Ordre des chevaux pour le générateur : les 5 de la méthode audacieuse, puis les autres « sous-joués »
    (chances selon nous / chances selon la cote), pour compléter un combiné ou un champ réduit."""
    cinq, _ = ticket_course(g, R, 5)
    reste = g[~g["num"].isin(cinq)].assign(r=lambda x: x["p_gagne"] / x["p_marche"].clip(lower=1e-6) *
                                           np.sqrt(x["p_gagne"]))
    return cinq + [int(n) for n in reste.sort_values("r", ascending=False)["num"]]


def simple_sous_joue(g: pd.DataFrame, R: Optional[Regles] = None) -> Optional[int]:
    """Le cheval le plus « sous-joué » (chances selon nous / selon la cote) avec une cote entre les bornes."""
    cfg = reglages(R)
    c = g[(g["cote"] >= cfg["simple_cote_min"]) & (g["cote"] <= cfg["simple_cote_max"])]
    if not len(c):
        return None
    r = c["p_gagne"] / c["p_marche"].clip(lower=1e-6)
    if r.max() <= 1:
        return None
    return int(c.loc[r.idxmax(), "num"])


def calibrer_rapports(lignes: pd.DataFrame) -> dict:
    """Relation entre la popularité estimée (q) et le vrai rapport pour 1 € (log-linéaire), pour afficher un
    « rapport estimé ». lignes : colonnes q_desordre, rapport_desordre, q_ordre, rapport_ordre."""
    out = {}
    for quoi in ("desordre", "ordre"):
        d = lignes[(lignes[f"rapport_{quoi}"] > 0) & (lignes[f"q_{quoi}"] > 0)]
        if len(d) < 30:
            continue
        x, y = np.log(d[f"q_{quoi}"].to_numpy()), np.log(d[f"rapport_{quoi}"].to_numpy())
        b, a = np.polyfit(x, y, 1)
        out[quoi] = (float(a), float(b))
    return out


def rapport_estime(q: float, coefs: Optional[Tuple[float, float]]) -> Optional[float]:
    if not coefs or q <= 0:
        return None
    a, b = coefs
    return float(np.exp(a + b * np.log(q)))


def calibrage(f: pd.DataFrame, rap: Dict[int, List[dict]], debut: str, fin: str) -> dict:
    """Sur les courses de debut à fin : popularité (selon la cote) de l'arrivée réelle et vrais rapports pour 1 €
    (point de vente, Ordre sans tirelire et Désordre). Sert à afficher un « rapport estimé » pour un ticket."""
    d = f[(f["date_course"] >= debut) & (f["date_course"] <= fin) & f["cote"].notna() & f["place"].notna()]
    lignes = []
    for cid, g in d.groupby("course_id"):
        lr = [x for x in rap.get(int(cid), []) if x["type_pari"] == "QUINTE_PLUS" and x["canal"] == "pdv"]
        if not lr:
            continue
        g = g.reset_index(drop=True)
        arr = g[g["place"].between(1, 5)].sort_values("place")
        if len(arr) != 5:
            continue
        idx = np.array([list(arr.index)])
        q = g["p_marche"].to_numpy(float)
        rd = max([x["dividende_1e"] or 0 for x in lr if str(x["libelle"]).replace("Quinté+ ", "") == "Désordre"],
                 default=0)
        ro = max([x["dividende_1e"] or 0 for x in lr if str(x["libelle"]).replace("Quinté+ ", "") == "Ordre"],
                 default=0)
        lignes.append({"q_desordre": float(proba_ensembles(q, idx)[0]),
                       "q_ordre": float(proba_ensembles(q, idx, ordre=True)[0]),
                       "rapport_desordre": rd, "rapport_ordre": ro})
    return calibrer_rapports(pd.DataFrame(lignes)) if lignes else {}


def proposition(g: pd.DataFrame, R: Optional[Regles] = None, calib: Optional[dict] = None) -> dict:
    """Tout ce que le générateur affiche pour la méthode audacieuse, sur la course g (partants avec p_gagne)."""
    R = R or charger_regles()
    g = g.reset_index(drop=True)
    cinq, info = ticket_course(g, R, 5)
    quatre, _ = ticket_course(g, R, 4)
    mise = R.mise_base("QUINTE_PLUS", "pdv")
    out = {"cinq": cinq, "quatre": quatre, "simple": simple_sous_joue(g, R), "info": info,
           "classement": classement(g, R)}
    if calib:
        rd = rapport_estime(info.get("q_desordre", 0), calib.get("desordre"))
        ro = rapport_estime(info.get("q_ordre", 0), calib.get("ordre"))
        out["gain_desordre"] = rd * mise if rd else None
        out["gain_ordre"] = ro * mise if ro else None
    return out
