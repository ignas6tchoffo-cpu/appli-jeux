"""Recherche de tirages, statistiques, structure, popularité et quasi-répétitions (EuroMillions)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from math import comb
from typing import Dict, List, Optional, Tuple

import numpy as np

from .moteur import HistoriqueEM, TablesRarete, codes_communs, elements_depuis_codes

DIZAINES = [(1, 9), (10, 19), (20, 29), (30, 39), (40, 50)]


# --- recherche ---------------------------------------------------------------------------

def rechercher(h: HistoriqueEM, debut: Optional[date] = None, fin: Optional[date] = None, numeros=(),
               etoiles=(), au_moins: Optional[int] = None, jours=(), toutes_etoiles: bool = True) -> List[int]:
    """Indices des tirages (du plus ancien au plus récent) qui correspondent aux critères.
    numeros : tous doivent être sortis ensemble (ou au moins `au_moins` d'entre eux).
    etoiles : toutes (paire d'étoiles) ou au moins une si toutes_etoiles est faux. jours : 1 = mardi, 4 = vendredi."""
    nums = sorted({int(n) for n in numeros})
    ets = sorted({int(e) for e in etoiles})
    o = np.zeros(51, dtype=np.int16)
    o[nums] = 1
    oe = np.zeros(13, dtype=np.int16)
    oe[ets] = 1
    presents = h.onehot @ o if len(h) else np.zeros(0)
    presents_e = h.onehot_e @ oe if len(h) else np.zeros(0)
    seuil = len(nums) if au_moins is None else au_moins
    seuil_e = len(ets) if toutes_etoiles else 1
    js = set(jours)
    idx = []
    for i, d in enumerate(h.dates):
        if debut and d < debut or fin and d > fin:
            continue
        if js and d.weekday() not in js:
            continue
        if nums and presents[i] < seuil:
            continue
        if ets and presents_e[i] < seuil_e:
            continue
        idx.append(i)
    return idx


# --- statistiques ------------------------------------------------------------------------

def frequences(h: HistoriqueEM, total: int = 50) -> Dict[int, int]:
    s = h.onehot.sum(axis=0) if len(h) else np.zeros(51, dtype=int)
    return {n: int(s[n]) for n in range(1, total + 1)}


def frequences_etoiles(h: HistoriqueEM, total: int = 12) -> Dict[int, dict]:
    """Sorties de chaque étoile, rapportées au nombre de tirages où elle existait (les étoiles 10, 11 et 12
    sont récentes). attendu = nombre de sorties attendu au hasard sur ces tirages."""
    out = {}
    for e in range(1, total + 1):
        existe = h.nb_et >= e
        n = int(existe.sum())
        sorties = int(h.onehot_e[:, e].sum()) if len(h) else 0
        attendu = float((2.0 / h.nb_et[existe]).sum()) if n else 0.0
        out[e] = {"sorties": sorties, "tirages": n, "part": sorties / n if n else 0.0, "attendu": attendu}
    return out


def ecarts(h: HistoriqueEM, total: int = 50) -> Dict[int, Optional[int]]:
    """Nombre de tirages depuis la dernière sortie de chaque numéro (0 = sorti au dernier tirage)."""
    out: Dict[int, Optional[int]] = {}
    n = len(h)
    for k in range(1, total + 1):
        sorties = np.nonzero(h.onehot[:, k])[0] if n else []
        out[k] = int(n - 1 - sorties[-1]) if len(sorties) else None
    return out


def ecarts_etoiles(h: HistoriqueEM, total: int = 12) -> Dict[int, Optional[int]]:
    out: Dict[int, Optional[int]] = {}
    n = len(h)
    for e in range(1, total + 1):
        s = np.nonzero(h.onehot_e[:, e])[0] if n else []
        out[e] = int(n - 1 - s[-1]) if len(s) else None
    return out


def paires_frequentes(h: HistoriqueEM, nombre: int = 20) -> List[Tuple[int, int, int]]:
    t = TablesRarete.depuis(h)
    lst = [(a, b, int(t.paires[a, b])) for a, b in combinations(range(1, 51), 2)]
    return sorted(lst, key=lambda x: (-x[2], x[0], x[1]))[:nombre]


def paires_etoiles(h: HistoriqueEM, total: int = 12) -> List[Tuple[int, int, int]]:
    t = TablesRarete.depuis(h)
    lst = [(a, b, int(t.paires_e[a, b])) for a, b in combinations(range(1, total + 1), 2)]
    return sorted(lst, key=lambda x: (-x[2], x[0], x[1]))


def triplets_frequents(h: HistoriqueEM, nombre: int = 20) -> List[Tuple[int, int, int, int]]:
    t = TablesRarete.depuis(h).triplets
    idx = np.argwhere(t > 0)
    lst = [(int(a), int(b), int(c), int(t[a, b, c])) for a, b, c in idx]
    return sorted(lst, key=lambda x: (-x[3], x[0], x[1], x[2]))[:nombre]


def paires_jamais_sorties(h: HistoriqueEM) -> List[Tuple[int, int]]:
    t = TablesRarete.depuis(h)
    return [(a, b) for a, b in combinations(range(1, 51), 2) if t.paires[a, b] == 0]


def triplets_compte(h: HistoriqueEM) -> Dict[str, int]:
    t = TablesRarete.depuis(h).triplets
    total = comb(50, 3)
    sortis = int((t > 0).sum())
    return {"total": total, "sortis": sortis, "jamais": total - sortis}


def triplets_jamais_sortis(h: HistoriqueEM, contenant=(), nombre: int = 50) -> List[Tuple[int, int, int]]:
    t = TablesRarete.depuis(h).triplets
    c = {int(x) for x in contenant}
    out = []
    for tri in combinations(range(1, 51), 3):
        if t[tri] == 0 and c <= set(tri):
            out.append(tri)
            if len(out) >= nombre:
                break
    return out


# --- structure d'une grille ---------------------------------------------------------------------

def dizaine(n: int) -> int:
    return min(int(n) // 10, 4)


def structure(numeros) -> Dict[str, int]:
    n = sorted(int(x) for x in numeros)
    return {
        "pairs": sum(1 for x in n if x % 2 == 0),
        "bas": sum(1 for x in n if x <= 25),
        "dizaines": len({dizaine(x) for x in n}),
        "consecutifs": sum(1 for a, b in zip(n, n[1:]) if b == a + 1),
        "somme": sum(n),
        "max_dizaine": max(Counter(dizaine(x) for x in n).values()),
        "max_unite": max(Counter(x % 10 for x in n).values()),
        "ecart": n[-1] - n[0],
    }


def structures(grilles: np.ndarray) -> Dict[str, np.ndarray]:
    """Version rapide pour des milliers de grilles (M × 5)."""
    g = np.sort(np.asarray(grilles, dtype=np.int64).reshape(-1, 5), axis=1)
    diz = np.minimum(g // 10, 4)
    nb_diz = np.zeros(len(g), dtype=np.int64)
    max_diz = np.zeros(len(g), dtype=np.int64)
    for d in range(5):
        c = (diz == d).sum(axis=1)
        nb_diz += c > 0
        max_diz = np.maximum(max_diz, c)
    max_u = np.zeros(len(g), dtype=np.int64)
    for u in range(10):
        max_u = np.maximum(max_u, (g % 10 == u).sum(axis=1))
    return {
        "pairs": (g % 2 == 0).sum(axis=1),
        "bas": (g <= 25).sum(axis=1),
        "dizaines": nb_diz,
        "consecutifs": (np.diff(g, axis=1) == 1).sum(axis=1),
        "somme": g.sum(axis=1),
        "max_dizaine": max_diz,
        "max_unite": max_u,
        "ecart": g[:, -1] - g[:, 0],
    }


def structure_etoiles(etoiles) -> Dict[str, int]:
    e = sorted(int(x) for x in etoiles)
    return {"paires_pairs": sum(1 for x in e if x % 2 == 0), "basses": sum(1 for x in e if x <= 6),
            "somme": sum(e), "consecutives": int(e[1] - e[0] == 1)}


def structures_etoiles(etoiles: np.ndarray) -> Dict[str, np.ndarray]:
    e = np.sort(np.asarray(etoiles, dtype=np.int64).reshape(-1, 2), axis=1)
    return {"paires_pairs": (e % 2 == 0).sum(axis=1), "basses": (e <= 6).sum(axis=1), "somme": e.sum(axis=1),
            "consecutives": (e[:, 1] - e[:, 0] == 1).astype(np.int64)}


# --- popularité estimée ---------------------------------------------------------------------------

CLASSES_POPULARITE = [(0, 20, "faible"), (20, 45, "moyenne"), (45, 101, "forte")]


def popularite(grilles: np.ndarray, dernier_tirage=None, etoiles: Optional[np.ndarray] = None) -> np.ndarray:
    """Indice estimé de 0 à 100 : plus il est haut, plus la combinaison ressemble à ce que
    beaucoup de joueurs cochent (dates de naissance, suites, motifs réguliers, petites étoiles).
    C'est une estimation : la FDJ ne publie pas les combinaisons jouées."""
    g = np.sort(np.asarray(grilles, dtype=np.int64).reshape(-1, 5), axis=1)
    score = np.zeros(len(g), dtype=np.int64)
    jours = (g <= 31).sum(axis=1)
    score += np.select([jours == 5, jours == 4], [35, 15], 0)
    score += np.where((g <= 12).sum(axis=1) >= 3, 10, 0)
    d = np.diff(g, axis=1)
    suite = np.ones(len(g), dtype=np.int64)
    cours = np.ones(len(g), dtype=np.int64)
    for j in range(4):
        cours = np.where(d[:, j] == 1, cours + 1, 1)
        suite = np.maximum(suite, cours)
    score += np.select([suite >= 5, suite == 4, suite == 3], [40, 30, 15], 0)
    score += np.where((d == 1).sum(axis=1) >= 2, 5, 0)
    reg = np.zeros(len(g), dtype=np.int64)
    meme = np.ones(len(g), dtype=np.int64)
    for j in range(1, 4):
        meme = np.where(d[:, j] == d[:, j - 1], meme + 1, 1)
        reg = np.maximum(reg, meme)
    score += np.where(reg + 1 >= 4, 20, 0)
    unites = np.zeros(len(g), dtype=np.int64)
    for u in range(10):
        unites = np.maximum(unites, (g % 10 == u).sum(axis=1))
    score += np.where(unites >= 3, 12, 0)
    score += np.where((g % 5 == 0).sum(axis=1) >= 3, 10, 0)
    diz = np.minimum(g // 10, 4)
    nb_diz = sum((diz == k).any(axis=1).astype(np.int64) for k in range(5))
    score += np.where(nb_diz <= 2, 10, 0)
    if dernier_tirage is not None:
        o = np.zeros(51, dtype=np.int64)
        o[list(dernier_tirage)] = 1
        score += np.where(o[g].sum(axis=1) >= 3, 15, 0)
    if etoiles is not None:
        score += popularite_etoiles(etoiles) // 5
    return np.minimum(score, 100)


def popularite_etoiles(etoiles: np.ndarray) -> np.ndarray:
    """Indice de 0 à 100 pour la paire d'étoiles : les petites étoiles (dates, chiffres porte-bonheur),
    le 7 et les paires qui se suivent sont plus jouées ; 10, 11 et 12 le sont moins (ajoutées plus tard)."""
    e = np.sort(np.asarray(etoiles, dtype=np.int64).reshape(-1, 2), axis=1)
    score = np.zeros(len(e), dtype=np.int64)
    score += np.where((e <= 7).all(axis=1), 30, 0)
    score += np.where((e == 7).any(axis=1), 20, 0)
    score += np.where(e[:, 1] - e[:, 0] == 1, 15, 0)
    score += np.where((e >= 10).all(axis=1), -20, 0)
    score += np.where((e <= 3).all(axis=1), 20, 0)
    return np.clip(score + 20, 0, 100)


def classe_popularite(score: int) -> str:
    for a, b, nom in CLASSES_POPULARITE:
        if a <= score < b:
            return nom
    return "forte"


def raisons_popularite(numeros, etoiles=None) -> List[str]:
    n = sorted(int(x) for x in numeros)
    r = []
    jours = sum(1 for x in n if x <= 31)
    if jours >= 4:
        r.append(f"{jours} numéros entre 1 et 31 (dates de naissance)")
    s = structure(n)
    if s["consecutifs"] >= 2:
        r.append(f"{s['consecutifs']} paires de numéros qui se suivent")
    d = [b - a for a, b in zip(n, n[1:])]
    if any(d[i] == d[i + 1] == d[i + 2] for i in range(len(d) - 2)):
        r.append("au moins 4 numéros régulièrement espacés")
    if s["max_unite"] >= 3:
        r.append("3 numéros ou plus avec le même chiffre des unités")
    if sum(1 for x in n if x % 5 == 0) >= 3:
        r.append("3 multiples de 5 ou plus")
    if s["dizaines"] <= 2:
        r.append("tous les numéros dans une ou deux dizaines")
    if etoiles is not None:
        e = sorted(int(x) for x in etoiles)
        if all(x <= 7 for x in e):
            r.append("deux petites étoiles (1 à 7), très jouées")
        if 7 in e:
            r.append("l'étoile 7, chiffre porte-bonheur très joué")
        if e[1] - e[0] == 1:
            r.append("deux étoiles qui se suivent")
    return r


def suite_reguliere(numeros, longueur: int = 4) -> bool:
    """Vrai si la grille contient une suite régulière de `longueur` numéros (5-10-15-20 ou 7-8-9-10)."""
    n = sorted(int(x) for x in numeros)
    for combo in combinations(n, longueur):
        d = {b - a for a, b in zip(combo, combo[1:])}
        if len(d) == 1:
            return True
    return False


# --- quasi-répétitions ---------------------------------------------------------------------

@dataclass
class QuasiRepetition:
    date_1: date
    date_2: date
    elements: int
    communs: List[int]
    etoiles_communes: List[int]

    @property
    def ecart_jours(self) -> int:
        return (self.date_2 - self.date_1).days


def quasi_repetitions(h: HistoriqueEM, minimum: int = 5) -> List[QuasiRepetition]:
    """Couples de tirages qui partagent au moins `minimum` éléments (numéros + étoiles)."""
    if len(h) < 2:
        return []
    c = elements_depuis_codes(codes_communs(h, h.nums, h.etoiles))
    out = []
    for i, j in zip(*np.nonzero(np.triu(c >= minimum, k=1))):
        i, j = int(i), int(j)
        out.append(QuasiRepetition(h.dates[i], h.dates[j], int(c[i, j]),
                                   sorted(set(h.numeros(i)) & set(h.numeros(j))),
                                   sorted(set(h.etoiles_de(i)) & set(h.etoiles_de(j)))))
    return sorted(out, key=lambda q: (-q.elements, -q.date_2.toordinal()))


def grilles_identiques(h: HistoriqueEM) -> List[Tuple[List[int], List[int], List[date]]]:
    vus: Dict[tuple, List[date]] = {}
    for i, d in enumerate(h.dates):
        vus.setdefault((tuple(h.numeros(i)), tuple(h.etoiles_de(i))), []).append(d)
    return [(list(k[0]), list(k[1]), v) for k, v in vus.items() if len(v) >= 2]


# --- plus petite étoile du tirage précédent (demande du 01/12/2026) ---------------------------------

@dataclass
class PetiteEtoile:
    date_tirage: date
    petite_precedente: int
    grande_precedente: int
    revient_petite: bool
    revient_grande: bool
    proba: float                 # probabilité au hasard qu'une étoile donnée revienne (2 / étoiles en jeu)


def petite_etoile(h: HistoriqueEM) -> List[PetiteEtoile]:
    """Pour chaque tirage (sauf le premier) : la plus petite étoile du tirage précédent est-elle ressortie ?"""
    out = []
    for i in range(1, len(h)):
        p, g = int(h.etoiles[i - 1].min()), int(h.etoiles[i - 1].max())
        e = set(h.etoiles_de(i))
        out.append(PetiteEtoile(h.dates[i], p, g, p in e, g in e, 2.0 / int(h.nb_et[i])))
    return out
