"""Moteur de calcul du Crescendo : historique en mémoire (numpy), bons numéros, rangs et gains réels.

Chaque grille ou tirage est un « masque » de 25 bits (bit n-1 = numéro n) : les bons numéros d'une grille sur un
tirage = nombre de bits communs. Avec 3 268 760 grilles possibles, on peut toutes les parcourir (compteur exact).
"""
from __future__ import annotations

import itertools
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from keno.config import RACINE

from . import config as CF
from .db import liste

POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


def popcount(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.uint32)
    return POP16[a & 0xFFFF] + POP16[a >> 16]


def masque(numeros: Sequence[int]) -> int:
    return int(sum(1 << (int(n) - 1) for n in numeros))


def masques(nums: np.ndarray) -> np.ndarray:
    """nums : tableau n x 10 de numéros (1 à 25) -> masques uint32."""
    nums = np.asarray(nums, dtype=np.int64)
    return np.bitwise_or.reduce(np.left_shift(np.int64(1), nums - 1), axis=1).astype(np.uint32)


@dataclass
class Historique:
    ids: np.ndarray
    dates: List[date]
    heures: np.ndarray
    nums: np.ndarray           # N x 10, triés
    masques: np.ndarray        # N uint32
    lettres: List[str]
    gagnants: np.ndarray       # N x 10
    rapports: np.ndarray       # N x 10
    jackpot: np.ndarray = field(default=None)   # montant du jackpot de chaque tirage (reconstitué)

    def __len__(self) -> int:
        return len(self.ids)

    def moment(self, i: int) -> datetime:
        d = self.dates[i]
        return datetime(d.year, d.month, d.day, int(self.heures[i]))

    def libelle(self, i: int) -> str:
        return f"{self.dates[i]:%d/%m/%Y} {int(self.heures[i])}h"

    def indice_avant(self, jour: date, heure: int) -> int:
        """Nombre de tirages strictement avant (jour, heure) : c'est la base d'analyse d'un tirage visé."""
        cible = (jour, int(heure))
        n = 0
        for d, h in zip(self.dates, self.heures):
            if (d, int(h)) < cible:
                n += 1
        return n

    def indice(self, jour: date, heure: int) -> Optional[int]:
        for i, (d, h) in enumerate(zip(self.dates, self.heures)):
            if d == jour and int(h) == int(heure):
                return i
        return None

    def jackpot_gagne(self, i: int) -> bool:
        return bool(self.gagnants[i, 0] > 0)

    def rapports_connus(self, i: int) -> bool:
        return bool(self.rapports[i, 1] > 0)


def _jackpots(dates: List[date], heures: np.ndarray, gagnants: np.ndarray) -> np.ndarray:
    out = np.zeros(len(dates), dtype=np.int64)
    jour, j = None, CF.JACKPOT_DEPART
    for i, (d, h) in enumerate(zip(dates, heures)):
        if d != jour:
            jour, j = d, CF.JACKPOT_DEPART
        out[i] = j
        j = CF.JACKPOT_DEPART if gagnants[i, 0] > 0 else min(j + CF.JACKPOT_PAS, CF.JACKPOT_MAX)
    return out


def charger_historique(cnx: sqlite3.Connection) -> Historique:
    rows = cnx.execute("SELECT * FROM cr_tirages ORDER BY date_tirage, heure").fetchall()
    n = len(rows)
    nums = np.array([liste(r["numeros"]) for r in rows], dtype=np.int64).reshape(n, 10) if n else np.zeros((0, 10), np.int64)
    dates = [date.fromisoformat(r["date_tirage"]) for r in rows]
    heures = np.array([int(r["heure"]) for r in rows], dtype=np.int64)
    gag = np.array([[int(r[f"g{k}"] or 0) for k in range(1, 11)] for r in rows], dtype=np.int64).reshape(n, 10)
    rap = np.array([[float(r[f"r{k}"] or 0) for k in range(1, 11)] for r in rows], dtype=float).reshape(n, 10)
    return Historique(ids=np.array([int(r["id_fdj"]) for r in rows], dtype=np.int64), dates=dates, heures=heures,
                      nums=nums, masques=masques(nums) if n else np.zeros(0, np.uint32),
                      lettres=[r["lettre"] for r in rows], gagnants=gag, rapports=rap,
                      jackpot=_jackpots(dates, heures, gag))


def historique_depuis_liste(tirages: List[Tuple[date, int, List[int], str]]) -> Historique:
    """Petit historique construit à la main (tests)."""
    tirages = sorted(tirages, key=lambda t: (t[0], t[1]))
    n = len(tirages)
    nums = np.array([sorted(t[2]) for t in tirages], dtype=np.int64).reshape(n, 10)
    dates = [t[0] for t in tirages]
    heures = np.array([t[1] for t in tirages], dtype=np.int64)
    gag = np.zeros((n, 10), dtype=np.int64)
    rap = np.zeros((n, 10), dtype=float)
    return Historique(np.arange(1, n + 1), dates, heures, nums, masques(nums), [t[3] for t in tirages], gag, rap,
                      _jackpots(dates, heures, gag))


# --- gains --------------------------------------------------------------------------------------------------

def table_gains(h: Historique, i: int) -> np.ndarray:
    """Tableau 11 x 2 : gain (€) pour k bons numéros (0 à 10), sans / avec la bonne lettre, au tirage i.
    Montants réellement versés (fichier FDJ) ; lots fixes si les rapports manquent (saisie manuelle).
    10 bons : la part du jackpot versée ce jour-là, ou tout le jackpot s'il n'avait pas été gagné."""
    t = np.zeros((11, 2))
    reel = h.rapports_connus(i)
    for k in range(11):
        for l in (0, 1):
            r = CF.rang(k, bool(l))
            if r is None:
                continue
            if r == 1:
                g1 = int(h.gagnants[i, 0])
                t[k, l] = h.rapports[i, 0] if g1 > 0 and h.rapports[i, 0] > 0 else float(h.jackpot[i])
            else:
                t[k, l] = h.rapports[i, r - 1] if reel else CF.RANGS[r][2]
    return t


def gain(h: Historique, i: int, bons: int, lettre: Optional[str] = None) -> float:
    """Gain au tirage i. lettre=None : lettre inconnue -> moyenne (1 chance sur 6 d'avoir la bonne)."""
    t = table_gains(h, i)
    if lettre is None:
        return float(t[bons, 1] / 6 + t[bons, 0] * 5 / 6)
    return float(t[bons, 1 if lettre == h.lettres[i] else 0])


def gains_moyens(h: Historique) -> np.ndarray:
    """N x 11 : gain moyen (lettre au hasard) pour 0 à 10 bons, à chaque tirage."""
    out = np.zeros((len(h), 11))
    for i in range(len(h)):
        t = table_gains(h, i)
        out[i] = t[:, 1] / 6 + t[:, 0] * 5 / 6
    return out


def rendement_theorique(h: Historique, i: int) -> float:
    """Ce que rend en moyenne 1 € joué au tirage i (probabilités exactes x montants versés ce jour-là)."""
    t = table_gains(h, i)
    tot = 0.0
    for k in range(11):
        p = CF.proba_bons(k)
        tot += p * (t[k, 1] / 6 + t[k, 0] * 5 / 6) if k < 10 else (
            p * (t[10, 0] if h.jackpot_gagne(i) else 0.0))
    return tot


# --- grilles ------------------------------------------------------------------------------------------------

def grilles_hasard(n: int, rng: np.random.Generator) -> np.ndarray:
    """n grilles de 10 numéros tirées au hasard (triées) : tableau n x 10."""
    a = np.argsort(rng.random((n, CF.NB_NUMEROS)), axis=1)[:, :CF.TAILLE] + 1
    return np.sort(a, axis=1)


FICHIER_COMBIS = RACINE / "donnees" / "crescendo_combinaisons.npy"


@lru_cache(maxsize=1)
def toutes_les_grilles() -> np.ndarray:
    """Les 3 268 760 grilles possibles (n x 10, uint8), mises en cache sur le disque."""
    try:
        a = np.load(FICHIER_COMBIS)
        if a.shape == (CF.NB_COMBINAISONS, 10):
            return a
    except Exception:
        pass
    a = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(1, 26), 10)), dtype=np.uint8,
                    count=CF.NB_COMBINAISONS * 10).reshape(-1, 10)
    try:
        FICHIER_COMBIS.parent.mkdir(parents=True, exist_ok=True)
        np.save(FICHIER_COMBIS, a)
    except Exception:
        pass
    return a


@dataclass
class ResultatTirage:
    indice: int
    bons: int
    trouves: List[int]
    lettre_ok: Optional[bool]
    rang: Optional[int]
    gain: float


def resultat(h: Historique, i: int, numeros: Sequence[int], lettre: Optional[str] = None) -> ResultatTirage:
    tr = sorted(set(int(n) for n in numeros) & set(int(x) for x in h.nums[i]))
    k = len(tr)
    lo = None if lettre is None else (lettre == h.lettres[i])
    r = CF.rang(k, bool(lo)) if lo is not None else CF.rang(k, False)
    return ResultatTirage(i, k, tr, lo, r, gain(h, i, k, lettre))


def bons_sur_historique(h: Historique, numeros: Sequence[int], t: Optional[int] = None) -> np.ndarray:
    t = len(h) if t is None else t
    return popcount(np.uint32(masque(numeros)) & h.masques[:t]).astype(np.int64)


def attendus(nb_tirages: int) -> Dict[int, float]:
    """Nombre moyen de tirages à k bons pour une grille au hasard."""
    return {k: nb_tirages * CF.proba_bons(k) for k in range(11)}
