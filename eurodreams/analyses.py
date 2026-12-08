"""Recherche de tirages, statistiques, structure, popularité et quasi-répétitions (sections 6.1, 6.7, 6.8, 6.10)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date
from itertools import combinations

import numpy as np

from .moteur import HistoriqueED, TablesRarete, elements_communs


# --- recherche (6.1) -------------------------------------------------------------------

def rechercher(h: HistoriqueED, debut: date | None = None, fin: date | None = None, numeros=(),
               dreams=(), au_moins: int | None = None) -> list[int]:
    """Indices des tirages (du plus ancien au plus récent) qui correspondent aux critères.
    numeros : tous doivent être sortis ensemble (ou au moins `au_moins` d'entre eux)."""
    nums = sorted({int(n) for n in numeros})
    drs = {int(d) for d in dreams}
    o = np.zeros(41, dtype=np.int16)
    o[nums] = 1
    presents = h.onehot @ o if len(h) else np.zeros(0)
    seuil = len(nums) if au_moins is None else au_moins
    idx = []
    for i, d in enumerate(h.dates):
        if debut and d < debut or fin and d > fin:
            continue
        if nums and presents[i] < seuil:
            continue
        if drs and int(h.dreams[i]) not in drs:
            continue
        idx.append(i)
    return idx


# --- statistiques (6.7) ----------------------------------------------------------------

def frequences(h: HistoriqueED, total: int = 40) -> dict[int, int]:
    s = h.onehot.sum(axis=0) if len(h) else np.zeros(41, dtype=int)
    return {n: int(s[n]) for n in range(1, total + 1)}


def frequences_dream(h: HistoriqueED, total: int = 5) -> dict[int, int]:
    c = Counter(int(d) for d in h.dreams)
    return {d: c.get(d, 0) for d in range(1, total + 1)}


def ecarts(h: HistoriqueED, total: int = 40) -> dict[int, int | None]:
    """Nombre de tirages depuis la dernière sortie de chaque numéro (0 = sorti au dernier tirage)."""
    out: dict[int, int | None] = {}
    n = len(h)
    for k in range(1, total + 1):
        sorties = np.nonzero(h.onehot[:, k])[0] if n else []
        out[k] = int(n - 1 - sorties[-1]) if len(sorties) else None
    return out


def ecarts_dream(h: HistoriqueED, total: int = 5) -> dict[int, int | None]:
    out: dict[int, int | None] = {}
    for d in range(1, total + 1):
        s = np.nonzero(h.dreams == d)[0]
        out[d] = int(len(h) - 1 - s[-1]) if len(s) else None
    return out


def paires_frequentes(h: HistoriqueED, nombre: int = 20) -> list[tuple[int, int, int]]:
    t = TablesRarete.depuis(h)
    lst = [(a, b, int(t.paires[a, b])) for a, b in combinations(range(1, 41), 2)]
    return sorted(lst, key=lambda x: (-x[2], x[0], x[1]))[:nombre]


def triplets_frequents(h: HistoriqueED, nombre: int = 20) -> list[tuple[int, int, int, int]]:
    t = TablesRarete.depuis(h).triplets
    idx = np.argwhere(t > 0)
    lst = [(int(a), int(b), int(c), int(t[a, b, c])) for a, b, c in idx]
    return sorted(lst, key=lambda x: (-x[3], x[0], x[1], x[2]))[:nombre]


def paires_jamais_sorties(h: HistoriqueED) -> list[tuple[int, int]]:
    t = TablesRarete.depuis(h)
    return [(a, b) for a, b in combinations(range(1, 41), 2) if t.paires[a, b] == 0]


def triplets_compte(h: HistoriqueED) -> dict[str, int]:
    t = TablesRarete.depuis(h).triplets
    sortis = int((t > 0).sum())
    return {"total": 9880, "sortis": sortis, "jamais": 9880 - sortis}


def triplets_jamais_sortis(h: HistoriqueED, contenant=(), nombre: int = 50) -> list[tuple[int, int, int]]:
    t = TablesRarete.depuis(h).triplets
    c = {int(x) for x in contenant}
    out = []
    for tri in combinations(range(1, 41), 3):
        if t[tri] == 0 and c <= set(tri):
            out.append(tri)
            if len(out) >= nombre:
                break
    return out


# --- structure d'une grille (6.4 et 6.5) ---------------------------------------------------

def structure(numeros) -> dict[str, int]:
    n = sorted(int(x) for x in numeros)
    return {
        "pairs": sum(1 for x in n if x % 2 == 0),
        "bas": sum(1 for x in n if x <= 20),
        "dizaines": len({min(x // 10, 3) for x in n}),
        "consecutifs": sum(1 for a, b in zip(n, n[1:]) if b == a + 1),
        "somme": sum(n),
    }


def structures(grilles: np.ndarray) -> dict[str, np.ndarray]:
    """Version rapide pour des milliers de grilles triées (M × 6)."""
    g = np.sort(np.asarray(grilles, dtype=np.int64).reshape(-1, 6), axis=1)
    diz = np.minimum(g // 10, 3)
    nb_diz = np.zeros(len(g), dtype=np.int64)
    for d in range(4):
        nb_diz += (diz == d).any(axis=1)
    return {
        "pairs": (g % 2 == 0).sum(axis=1),
        "bas": (g <= 20).sum(axis=1),
        "dizaines": nb_diz,
        "consecutifs": (np.diff(g, axis=1) == 1).sum(axis=1),
        "somme": g.sum(axis=1),
    }


# --- popularité estimée (6.10) ----------------------------------------------------------------

CLASSES_POPULARITE = [(0, 20, "faible"), (20, 45, "moyenne"), (45, 101, "forte")]


def popularite(grilles: np.ndarray, dernier_tirage=None) -> np.ndarray:
    """Indice estimé de 0 à 100 : plus il est haut, plus la combinaison ressemble à ce que
    beaucoup de joueurs cochent (dates de naissance, suites, motifs réguliers).
    C'est une estimation : la FDJ ne publie pas les combinaisons jouées."""
    g = np.sort(np.asarray(grilles, dtype=np.int64).reshape(-1, 6), axis=1)
    score = np.zeros(len(g), dtype=np.int64)
    # dates de naissance : jours 1 à 31, mois 1 à 12
    jours = (g <= 31).sum(axis=1)
    score += np.select([jours == 6, jours == 5, jours == 4], [35, 20, 8], 0)
    score += np.where((g <= 12).sum(axis=1) >= 4, 10, 0)
    # suites de numéros qui se suivent
    d = np.diff(g, axis=1)
    suite = np.ones(len(g), dtype=np.int64)
    cours = np.ones(len(g), dtype=np.int64)
    for j in range(5):
        cours = np.where(d[:, j] == 1, cours + 1, 1)
        suite = np.maximum(suite, cours)
    score += np.select([suite >= 5, suite == 4, suite == 3], [35, 25, 15], 0)
    score += np.where((d == 1).sum(axis=1) >= 2, 5, 0)
    # motifs réguliers : écart constant sur 4 numéros ou plus, même chiffre des unités, multiples de 5
    reg = np.zeros(len(g), dtype=np.int64)
    meme = np.ones(len(g), dtype=np.int64)
    for j in range(1, 5):
        meme = np.where(d[:, j] == d[:, j - 1], meme + 1, 1)
        reg = np.maximum(reg, meme)
    score += np.where(reg + 1 >= 4, 20, 0)
    unites = np.zeros(len(g), dtype=np.int64)
    for u in range(10):
        unites = np.maximum(unites, (g % 10 == u).sum(axis=1))
    score += np.where(unites >= 4, 15, 0)
    score += np.where((g % 5 == 0).sum(axis=1) >= 4, 10, 0)
    # tout dans une ou deux dizaines
    diz = np.minimum(g // 10, 3)
    nb_diz = sum((diz == k).any(axis=1).astype(np.int64) for k in range(4))
    score += np.where(nb_diz <= 2, 10, 0)
    # combinaison proche du dernier tirage (beaucoup la rejouent)
    if dernier_tirage is not None:
        o = np.zeros(41, dtype=np.int64)
        o[list(dernier_tirage)] = 1
        score += np.where(o[g].sum(axis=1) >= 4, 15, 0)
    return np.minimum(score, 100)


def classe_popularite(score: int) -> str:
    for a, b, nom in CLASSES_POPULARITE:
        if a <= score < b:
            return nom
    return "forte"


def raisons_popularite(numeros) -> list[str]:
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
    if max(Counter(x % 10 for x in n).values()) >= 4:
        r.append("4 numéros ou plus avec le même chiffre des unités")
    if s["dizaines"] <= 2:
        r.append("tous les numéros dans une ou deux dizaines")
    return r


# --- quasi-répétitions (6.8) ---------------------------------------------------------------------

@dataclass
class QuasiRepetition:
    date_1: date
    date_2: date
    elements: int
    communs: list[int]
    dream_identique: bool

    @property
    def ecart_jours(self) -> int:
        return (self.date_2 - self.date_1).days


def quasi_repetitions(h: HistoriqueED, minimum: int = 5) -> list[QuasiRepetition]:
    """Couples de tirages qui partagent au moins `minimum` éléments (numéros + N°Dream)."""
    if len(h) < 2:
        return []
    c = elements_communs(h, h.nums, h.dreams)
    out = []
    for i, j in zip(*np.nonzero(np.triu(c >= minimum, k=1))):
        i, j = int(i), int(j)
        out.append(QuasiRepetition(h.dates[i], h.dates[j], int(c[i, j]),
                                   sorted(set(h.numeros(i)) & set(h.numeros(j))),
                                   int(h.dreams[i]) == int(h.dreams[j])))
    return sorted(out, key=lambda q: (-q.elements, -q.date_2.toordinal()))


def grilles_identiques(h: HistoriqueED) -> list[tuple[list[int], int, list[date]]]:
    vus: dict[tuple, list[date]] = {}
    for i, d in enumerate(h.dates):
        vus.setdefault((tuple(h.numeros(i)), int(h.dreams[i])), []).append(d)
    return [(list(k[0]), k[1], v) for k, v in vus.items() if len(v) >= 2]
