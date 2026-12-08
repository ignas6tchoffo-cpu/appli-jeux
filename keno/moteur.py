"""Moteur de calcul : compte très vite les bons numéros d'une ou de milliers de grilles
contre tous les tirages.

Chaque tirage et chaque grille est un « masque » de 64 bits (bit n = numéro n).
Le nombre de bons numéros est le nombre de bits communs (popcount de A & B).
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations

import numpy as np

from .config import Regles

_TABLE8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
TABLE16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


def popcount(a: np.ndarray) -> np.ndarray:
    """Nombre de bits à 1 de chaque entier (tableau numpy uint64)."""
    a = np.ascontiguousarray(a, dtype=np.uint64)
    if hasattr(np, "bitwise_count"):  # numpy 2.0 et plus
        return np.bitwise_count(a).astype(np.uint8)
    return _TABLE8[a.view(np.uint8)].reshape(a.shape + (8,)).sum(-1, dtype=np.uint8)


def masque(numeros) -> int:
    m = 0
    for n in numeros:
        m |= 1 << int(n)
    return m


def numeros_de(m: int) -> list[int]:
    return [n for n in range(1, 64) if int(m) >> n & 1]


@dataclass
class Historique:
    """Tous les tirages, du plus ancien au plus récent."""
    dates: list[date]
    masques: np.ndarray        # uint64, un par tirage
    multiplicateurs: np.ndarray  # int, un par tirage

    def __len__(self) -> int:
        return len(self.dates)

    def numeros(self, i: int) -> list[int]:
        return numeros_de(self.masques[i])

    def indice(self, jour: date) -> int:
        """Position du tirage de ce jour (ValueError s'il n'existe pas)."""
        return self.dates.index(jour)

    def avant(self, jour: date) -> int:
        """Nombre de tirages strictement antérieurs à ce jour."""
        return sum(1 for d in self.dates if d < jour)

    def tranche(self, debut: int = 0, fin: int | None = None) -> "Historique":
        return Historique(self.dates[debut:fin], self.masques[debut:fin], self.multiplicateurs[debut:fin])


def charger_historique(cnx: sqlite3.Connection) -> Historique:
    lignes = cnx.execute("SELECT date_tirage, masque, multiplicateur FROM tirages ORDER BY date_tirage").fetchall()
    return Historique([date.fromisoformat(r[0]) for r in lignes],
                      np.array([r[1] for r in lignes], dtype=np.uint64),
                      np.array([r[2] for r in lignes], dtype=np.int64))


def bons_numeros(grilles: np.ndarray, tirages: np.ndarray) -> np.ndarray:
    """Matrice (nb grilles × nb tirages) du nombre de bons numéros."""
    g = np.asarray(grilles, dtype=np.uint64).reshape(-1, 1)
    t = np.asarray(tirages, dtype=np.uint64).reshape(1, -1)
    return popcount(g & t)


def comptes_par_bons(matrice: np.ndarray, maxi: int = 10) -> np.ndarray:
    """Pour chaque grille, combien de tirages à 0, 1, ..., maxi bons numéros (matrice G × maxi+1)."""
    g = matrice.shape[0]
    if matrice.size == 0:
        return np.zeros((g, maxi + 1), dtype=np.int64)
    lignes = np.repeat(np.arange(g), matrice.shape[1])
    return np.bincount(lignes * (maxi + 1) + matrice.ravel().astype(np.int64),
                       minlength=g * (maxi + 1)).reshape(g, maxi + 1)


def vecteur_gains(regles: Regles, coches: int) -> np.ndarray:
    """Gain pour 1 € selon le nombre de bons numéros (indice 0 à coches)."""
    table = regles.table_gains(coches)
    return np.array([table.get(k, 0.0) for k in range(coches + 1)], dtype=float)


def gains(regles: Regles, coches: int, bons: np.ndarray, mults: np.ndarray | None, mise: float = 1.0) -> np.ndarray:
    """Gains (même forme que `bons`). mults = multiplicateurs des tirages, ou None sans l'option."""
    base = vecteur_gains(regles, coches)[bons] * mise
    if mults is None:
        return base
    facteur = np.broadcast_to(mults, base.shape).astype(float)
    if not regles.multiplicateur_sur_gain_zero:
        facteur = np.where(bons == 0, 1.0, facteur)
    return base * facteur


# --- analyse d'une grille (section 4.2 du cahier des charges) ----------------

@dataclass
class LigneTirage:
    date_tirage: date
    trouves: list[int]
    multiplicateur: int
    gain_sans: float
    gain_avec: float


@dataclass
class AnalyseGrille:
    numeros: list[int]
    mise: float
    nb_tirages: int
    par_bons: dict[int, list[LigneTirage]] = field(default_factory=dict)

    def nombre(self, k: int) -> int:
        return len(self.par_bons.get(k, []))

    def total_sans(self, k: int | None = None) -> float:
        ks = [k] if k is not None else list(self.par_bons)
        return sum(l.gain_sans for kk in ks for l in self.par_bons.get(kk, []))

    def total_avec(self, k: int | None = None) -> float:
        ks = [k] if k is not None else list(self.par_bons)
        return sum(l.gain_avec for kk in ks for l in self.par_bons.get(kk, []))

    @property
    def max_bons(self) -> int:
        presents = [k for k, l in self.par_bons.items() if l]
        return max(presents) if presents else 0

    @property
    def investi_sans(self) -> float:
        return self.nb_tirages * self.mise

    @property
    def investi_avec(self) -> float:
        return self.nb_tirages * self.mise * 2

    @property
    def solde_sans(self) -> float:
        return self.total_sans() - self.investi_sans

    @property
    def solde_avec(self) -> float:
        return self.total_avec() - self.investi_avec


def analyser_grille(hist: Historique, numeros, regles: Regles, mise: float = 1.0) -> AnalyseGrille:
    """Teste une grille contre tous les tirages de `hist`."""
    nums = sorted(int(n) for n in numeros)
    coches = len(nums)
    m = masque(nums)
    bons = bons_numeros(np.array([m], dtype=np.uint64), hist.masques)[0] if len(hist) else np.zeros(0, np.uint8)
    g_sans = gains(regles, coches, bons, None, mise)
    g_avec = gains(regles, coches, bons, hist.multiplicateurs, mise)
    resultat = AnalyseGrille(nums, mise, len(hist), {k: [] for k in range(coches, -1, -1)})
    for i in range(len(hist)):
        k = int(bons[i])
        trouves = numeros_de(int(hist.masques[i]) & m)
        resultat.par_bons[k].append(LigneTirage(hist.dates[i], trouves, int(hist.multiplicateurs[i]),
                                                float(g_sans[i]), float(g_avec[i])))
    return resultat


def combinaisons_masques(numeros, taille: int = 10) -> np.ndarray:
    """Masques de toutes les combinaisons de `taille` numéros parmi `numeros`."""
    return np.array([masque(c) for c in combinations(sorted(numeros), taille)], dtype=np.uint64)
