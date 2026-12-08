"""Statistiques du Loto : fréquences et retards, formes de tirage, paires et triplets, préréglages, repères.

Tout est recalculé depuis l'historique : aucune valeur n'est écrite en dur. Ces chiffres décrivent le passé
et ne permettent pas de prédire un tirage.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import ReglesLoto
from .moteur import HistoriqueLoto, TRIPLETS_IDX, PAIRES_IDX, calculer_reperes, grilles_hasard, nom_element

BAS_MAX = 24          # numéros bas : 1 à 24, hauts : 25 à 49


def structures(g: np.ndarray) -> Dict[str, np.ndarray]:
    """Forme de chaque grille de 5 numéros (n, 5)."""
    g = np.sort(np.asarray(g, dtype=np.int64).reshape(-1, 5), axis=1)
    diz = g // 10                                      # 0 : 1-9, 1 : 10-19, ..., 4 : 40-49
    comptes_diz = np.stack([(diz == d).sum(1) for d in range(5)], axis=1)
    unites = g % 10
    comptes_u = np.stack([(unites == u).sum(1) for u in range(10)], axis=1)
    return {"pairs": (g % 2 == 0).sum(1), "bas": (g <= BAS_MAX).sum(1), "somme": g.sum(1),
            "consecutifs": (np.diff(g, axis=1) == 1).sum(1), "max_dizaine": comptes_diz.max(1),
            "dizaines": (comptes_diz > 0).sum(1), "dates": (g <= 31).sum(1), "max_unite": comptes_u.max(1),
            "ecart": g[:, 4] - g[:, 0]}


NOMS_STRUCTURES = {"pairs": "Numéros pairs", "bas": f"Numéros bas (1 à {BAS_MAX})", "somme": "Somme des 5 numéros",
                   "consecutifs": "Paires de numéros qui se suivent", "max_dizaine": "Maximum dans une même dizaine",
                   "dizaines": "Dizaines couvertes", "dates": "Numéros de 1 à 31", "max_unite":
                   "Maximum avec le même dernier chiffre", "ecart": "Écart plus petit / plus grand"}


def periode(h: HistoriqueLoto, debut: Optional[date] = None, fin: Optional[date] = None,
            normaux: bool = True) -> List[int]:
    return [i for i, d in enumerate(h.dates) if (debut is None or d >= debut) and (fin is None or d <= fin)
            and (not normaux or h.types[i] == "normal")]


def frequences(h: HistoriqueLoto, regles: ReglesLoto, idx: Optional[List[int]] = None) -> Tuple[List[dict], List[dict]]:
    """(numéros, Chances) : sorties, part, tirages depuis la dernière sortie, date de la dernière sortie."""
    idx = list(range(len(h))) if idx is None else idx
    n = len(idx)
    nums, chs = [], []
    sel = h.nums[idx] if n else np.zeros((0, 5), dtype=int)
    selc = h.chances[idx] if n else np.zeros(0, dtype=int)
    for x in range(1, regles.numeros_total + 1):
        pos = np.nonzero((sel == x).any(1))[0]
        nums.append({"numero": x, "sorties": int(len(pos)), "part": len(pos) / n if n else 0.0,
                     "attendu": n * regles.numeros_tires / regles.numeros_total,
                     "retard": int(n - 1 - pos[-1]) if len(pos) else n,
                     "derniere": h.dates[idx[pos[-1]]] if len(pos) else None})
    for c in range(1, regles.chance_total + 1):
        pos = np.nonzero(selc == c)[0]
        chs.append({"chance": c, "sorties": int(len(pos)), "part": len(pos) / n if n else 0.0,
                    "attendu": n / regles.chance_total, "retard": int(n - 1 - pos[-1]) if len(pos) else n,
                    "derniere": h.dates[idx[pos[-1]]] if len(pos) else None})
    return nums, chs


def frequences_second(h: HistoriqueLoto, regles: ReglesLoto, idx: Optional[List[int]] = None) -> List[dict]:
    """Mêmes statistiques sur les 5 numéros du 2nd tirage (séparées du tirage principal)."""
    idx = [i for i in (range(len(h)) if idx is None else idx) if h.second[i].any()]
    n = len(idx)
    sel = h.second[idx] if n else np.zeros((0, 5), dtype=int)
    out = []
    for x in range(1, regles.numeros_total + 1):
        pos = np.nonzero((sel == x).any(1))[0]
        out.append({"numero": x, "sorties": int(len(pos)), "part": len(pos) / n if n else 0.0,
                    "attendu": n * 5 / regles.numeros_total, "retard": int(n - 1 - pos[-1]) if len(pos) else n,
                    "derniere": h.dates[idx[pos[-1]]] if len(pos) else None})
    return out


def comparaison_formes(tirages: np.ndarray, hasard: np.ndarray, cle: str, classes: Optional[list] = None) -> List[dict]:
    """Répartition observée d'une forme sur les tirages, comparée à des grilles au hasard."""
    s, t = structures(tirages)[cle], structures(hasard)[cle]
    if classes is None:
        vals = sorted(set(np.unique(s).tolist()) | set(np.unique(t).tolist()))
        return [{"valeur": str(v), "tirages": int((s == v).sum()), "part_tirages": float((s == v).mean()) if len(s) else 0.0,
                 "part_hasard": float((t == v).mean()) if len(t) else 0.0} for v in vals]
    out = []
    for a, b in classes:
        ms, mt = (s >= a) & (s <= b), (t >= a) & (t <= b)
        out.append({"valeur": f"{a} à {b}", "tirages": int(ms.sum()), "part_tirages": float(ms.mean()) if len(s) else 0.0,
                    "part_hasard": float(mt.mean()) if len(t) else 0.0})
    return out


CLASSES_SOMME = [(15, 79), (80, 99), (100, 109), (110, 119), (120, 129), (130, 139), (140, 149), (150, 169),
                 (170, 235)]


def top_combinaisons(h: HistoriqueLoto, taille: int = 3, nombre: int = 30, idx: Optional[List[int]] = None) -> List[dict]:
    """Paires (taille 2) ou triplets (taille 3) d'éléments (numéros et Chance) les plus souvent sortis ensemble."""
    idx = list(range(len(h))) if idx is None else idx
    pos = TRIPLETS_IDX if taille == 3 else PAIRES_IDX
    comptes: Dict[tuple, List[int]] = {}
    for i in idx:
        e = h.elements[i]
        for p in pos:
            comptes.setdefault(tuple(int(e[j]) for j in p), []).append(i)
    tri = sorted(comptes.items(), key=lambda kv: (-len(kv[1]), -kv[1][-1]))[:nombre]
    return [{"elements": " · ".join(nom_element(x) for x in k), "fois": len(v),
             "dates": ", ".join(f"{h.dates[i]:%d/%m/%Y}" for i in v[-6:][::-1]) + (" ..." if len(v) > 6 else "")}
            for k, v in tri]


def chercher_combinaison(h: HistoriqueLoto, elements: List[int]) -> List[date]:
    """Dates des tirages contenant tous ces éléments (numéros 1-49, Chance codée 49 + c)."""
    if not elements or not len(h):
        return []
    m = h.onehot[:, elements].all(1)
    return [h.dates[i] for i in np.nonzero(m)[0][::-1]]


# --- préréglages ------------------------------------------------------------------------------

def prereglages(h: HistoriqueLoto) -> Dict[str, dict]:
    """Ma méthode / Souple / Moyen / Strict. Les valeurs de forme viennent de la distribution réelle des tirages
    du format actuel (jamais codées en dur). Chaque préréglage contient des intervalles (min, max)."""
    idx = h.normaux()
    s = structures(h.nums[idx]) if idx else structures(np.array([[1, 2, 3, 4, 5]]))
    q = lambda cle, a, b: (int(np.percentile(s[cle], a)), int(np.percentile(s[cle], b)))
    som_large, som_moy = q("somme", 10, 90), q("somme", 20, 80)
    cons = int(np.percentile(s["consecutifs"], 90))
    dates = int(np.percentile(s["dates"], 90))
    diz = int(np.percentile(s["max_dizaine"], 90))
    pairs = q("pairs", 10, 90)
    base = {"methode": True, "trois_bande": None, "trois_anciennete": None}
    souple = dict(base, somme=som_large)
    moyen = dict(souple, somme=som_moy, consecutifs=(None, cons), dates=(None, dates))
    strict = dict(moyen, max_dizaine=(None, diz), pairs=pairs)
    return {
        "Ma méthode": {"criteres": dict(base), "aide": "Règles de la méthode (section 4) : rejet à 6 et 5 éléments, "
                                                         "règles des fenêtres A, B, C à 4 éléments. Aucun filtre de forme."},
        "Souple": {"criteres": souple, "aide": f"Ma méthode + somme des 5 numéros entre {som_large[0]} et {som_large[1]} "
                                               "(10 % à 90 % des sommes observées)."},
        "Moyen": {"criteres": moyen, "aide": f"Somme entre {som_moy[0]} et {som_moy[1]} (20 % à 80 %), au plus {cons} "
                                             f"paire(s) de numéros qui se suivent, au plus {dates} numéros de 1 à 31."},
        "Strict": {"criteres": strict, "aide": f"Moyen + au plus {diz} numéros dans une même dizaine, entre {pairs[0]} "
                                               f"et {pairs[1]} numéros pairs."},
    }


# --- repères des 3 éléments (enregistrés dans la base) ------------------------------------------

def lire_reperes(cnx: sqlite3.Connection) -> Optional[dict]:
    r = cnx.execute("SELECT calcule_le, contenu FROM loto_reperes WHERE cle = 'reperes'").fetchone()
    if not r:
        return None
    d = json.loads(r["contenu"])
    d["calcule_le"] = r["calcule_le"]
    return d


def recalculer_reperes(cnx: sqlite3.Connection, h: HistoriqueLoto, regles: ReglesLoto,
                       T: Optional[date] = None, n: Optional[int] = None) -> dict:
    d = calculer_reperes(h, regles, T, n)
    quand = datetime.now().strftime("%Y-%m-%d %H:%M")
    cnx.execute("INSERT OR REPLACE INTO loto_reperes (cle, calcule_le, contenu) VALUES ('reperes', ?, ?)",
                (quand, json.dumps(d)))
    cnx.commit()
    d["calcule_le"] = quand
    return d


def reperes(cnx: sqlite3.Connection, h: HistoriqueLoto, regles: ReglesLoto) -> dict:
    """Repères enregistrés ; recalculés s'il n'y en a pas encore ou si l'historique a avancé."""
    d = lire_reperes(cnx)
    if d is None or d.get("nb_tirages", 0) < len(h):
        d = recalculer_reperes(cnx, h, regles)
    return d
