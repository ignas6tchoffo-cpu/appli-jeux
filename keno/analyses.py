"""Historique, recherche, statistiques et combinaisons répétées (sections 4.1, 4.7, 4.8)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date
from itertools import combinations

import numpy as np

from .moteur import Historique, masque, numeros_de, popcount

TOUS = range(1, 57)


# --- 4.1 recherche -------------------------------------------------------------

def rechercher(hist: Historique, debut: date | None = None, fin: date | None = None,
               numeros=(), multiplicateurs=(), au_moins: int | None = None) -> list[int]:
    """Indices des tirages correspondant aux critères.

    numeros : numéros recherchés ; par défaut ils doivent tous être sortis ensemble dans le tirage.
    au_moins : sinon, nombre minimum de ces numéros présents dans le tirage.
    multiplicateurs : liste des multiplicateurs acceptés (vide = tous).
    """
    m = masque(numeros) if numeros else 0
    besoin = len(set(numeros)) if au_moins is None else au_moins
    resultat = []
    for i, d in enumerate(hist.dates):
        if debut and d < debut or fin and d > fin:
            continue
        if m and bin(int(hist.masques[i]) & m).count("1") < besoin:
            continue
        if multiplicateurs and int(hist.multiplicateurs[i]) not in multiplicateurs:
            continue
        resultat.append(i)
    return resultat


# --- 4.7 statistiques -----------------------------------------------------------

def matrice_presence(hist: Historique) -> np.ndarray:
    """Tableau booléen (tirages × 57) : True si le numéro n est sorti (colonne 0 inutilisée)."""
    bits = np.arange(57, dtype=np.uint64)
    return ((hist.masques.reshape(-1, 1) >> bits) & np.uint64(1)).astype(bool)


def frequences(hist: Historique) -> dict[int, int]:
    p = matrice_presence(hist)
    return {n: int(p[:, n].sum()) for n in TOUS}


def ecarts(hist: Historique) -> dict[int, int | None]:
    """Nombre de tirages depuis la dernière sortie de chaque numéro (0 = sorti au dernier tirage)."""
    p = matrice_presence(hist)
    resultat = {}
    for n in TOUS:
        sorties = np.flatnonzero(p[:, n])
        resultat[n] = int(len(hist) - 1 - sorties[-1]) if len(sorties) else None
    return resultat


def paires_frequentes(hist: Historique, nombre: int = 20) -> list[tuple[int, int, int]]:
    """Paires de numéros sorties le plus souvent ensemble : (a, b, nombre de tirages)."""
    p = matrice_presence(hist).astype(np.int32)
    co = p.T @ p
    paires = [(a, b, int(co[a, b])) for a in TOUS for b in range(a + 1, 57)]
    paires.sort(key=lambda x: (-x[2], x[0], x[1]))
    return paires[:nombre]


def distribution_multiplicateurs(hist: Historique) -> dict[int, int]:
    return dict(sorted(Counter(int(x) for x in hist.multiplicateurs).items()))


# --- structure d'un tirage ou d'une grille (section 4.4) -------------------------

def structure(numeros) -> dict:
    nums = sorted(int(n) for n in numeros)
    return {
        "pairs": sum(1 for n in nums if n % 2 == 0),
        "impairs": sum(1 for n in nums if n % 2),
        "bas": sum(1 for n in nums if n <= 28),      # 1 à 28
        "hauts": sum(1 for n in nums if n >= 29),    # 29 à 56
        "dizaines": len({n // 10 for n in nums}),    # 1-9, 10-19, ..., 50-56
        "consecutifs": sum(1 for a, b in zip(nums, nums[1:]) if b == a + 1),
        "somme": sum(nums),
    }


def structures(hist: Historique) -> list[dict]:
    return [dict(structure(hist.numeros(i)), date=hist.dates[i]) for i in range(len(hist))]


# --- 4.8 combinaisons répétées ---------------------------------------------------

@dataclass
class CombinaisonRepetee:
    numeros: list[int]
    dates: list[date]


def combinaisons_repetees(hist: Historique, taille: int = 10) -> list[CombinaisonRepetee]:
    """Combinaisons de `taille` numéros sorties dans au moins deux tirages différents."""
    m = hist.masques
    candidates: set[int] = set()
    for i in range(len(m)):
        communs = m[i] & m[i + 1:]
        tailles = popcount(communs)
        for c in communs[tailles >= taille]:
            for combi in combinations(numeros_de(int(c)), taille):
                candidates.add(masque(combi))
    resultat = []
    for c in candidates:
        cu = np.uint64(c)
        idx = np.flatnonzero((m & cu) == cu)
        resultat.append(CombinaisonRepetee(numeros_de(c), [hist.dates[i] for i in idx]))
    resultat.sort(key=lambda r: (-len(r.dates), r.dates[-1], r.numeros), reverse=False)
    return resultat
