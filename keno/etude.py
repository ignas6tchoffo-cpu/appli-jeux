"""Analyse d'un tirage passé et étude des comportements (sections 4.3 et 4.4).

Toutes les comparaisons « avec le hasard » utilisent des combinaisons tirées au hasard
et évaluées sur exactement les mêmes tirages, pour voir si un écart est réel ou s'il
s'explique par la chance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np

from .config import RACINE, Regles
from .moteur import (TABLE16, Historique, bons_numeros, comptes_par_bons, gains, vecteur_gains)

TAILLE = 10
FICHIER_CACHE = RACINE / "donnees" / "cache_etude.npz"


def combinaisons_aleatoires(rng: np.random.Generator, nombre: int, taille: int = TAILLE) -> np.ndarray:
    """Masques de `nombre` combinaisons de `taille` numéros tirées au hasard parmi 1 à 56."""
    cles = rng.random((nombre, 56))
    choix = np.argsort(cles, axis=1)[:, :taille] + 1
    return (np.uint64(1) << choix.astype(np.uint64)).sum(axis=1, dtype=np.uint64)


def _projeter16(masques: np.ndarray, numeros_tirage: list[int]) -> np.ndarray:
    """Réécrit des masques 56 bits sur les 16 numéros d'un tirage (bit p = p-ième numéro du tirage)."""
    resultat = np.zeros(len(masques), dtype=np.uint32)
    for pos, n in enumerate(numeros_tirage):
        resultat |= (((masques >> np.uint64(n)) & np.uint64(1)).astype(np.uint32) << np.uint32(pos))
    return resultat


def _combinaisons16(taille: int = TAILLE, nb: int = 16) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    positions = list(combinations(range(nb), taille))
    return np.array([sum(1 << p for p in c) for c in positions], dtype=np.uint32), positions


# --- 4.3 analyse d'un tirage passé ----------------------------------------------

@dataclass
class ResultatTirage:
    date_tirage: date
    numeros: list[int]               # les 16 numéros du tirage
    combinaisons: list[tuple[int, ...]]  # les 8 008 grilles de 10 numéros gagnantes ce jour-là
    nb_tirages_avant: int
    comptes: np.ndarray              # (8008 × 11) : tirages à 0..10 bons numéros avant ce jour
    maxi: np.ndarray                 # meilleur nombre de bons numéros atteint avant
    gain_sans: np.ndarray            # gains cumulés avant ce jour, mise 1 €
    gain_avec: np.ndarray
    hasard_comptes: np.ndarray       # mêmes calculs pour des grilles tirées au hasard
    hasard_maxi: np.ndarray

    def resume(self) -> dict:
        """Ce que les combinaisons gagnantes avaient en commun, comparé au hasard."""
        def repartition(maxi):
            return {m: float(np.mean(maxi == m)) for m in range(TAILLE + 1)}
        n = self.nb_tirages_avant
        return {
            "nb_combinaisons": len(self.combinaisons),
            "nb_tirages_avant": n,
            "max_gagnantes": repartition(self.maxi),
            "max_hasard": repartition(self.hasard_maxi),
            "moyenne_gagnantes": self.comptes.mean(axis=0) if n else np.zeros(TAILLE + 1),
            "moyenne_hasard": self.hasard_comptes.mean(axis=0) if n else np.zeros(TAILLE + 1),
            "part_jamais_plus_de_7": float(np.mean(self.maxi <= 7)),
            "part_jamais_plus_de_7_hasard": float(np.mean(self.hasard_maxi <= 7)),
            "deja_sorties_avant": int(np.sum(self.maxi == TAILLE)),
            "gain_moyen_sans": float(self.gain_sans.mean()) if n else 0.0,
            "gain_moyen_avec": float(self.gain_avec.mean()) if n else 0.0,
        }


def analyser_tirage_passe(hist: Historique, jour: date, regles: Regles,
                          aleatoires: int = 8008, graine: int = 0) -> ResultatTirage:
    j = hist.indice(jour)
    numeros = hist.numeros(j)
    avant = hist.masques[:j]
    mults = hist.multiplicateurs[:j]
    c16, positions = _combinaisons16()
    combis = [tuple(numeros[p] for p in pos) for pos in positions]
    i16 = _projeter16(avant, numeros)
    bons = TABLE16[c16.reshape(-1, 1) & i16.reshape(1, -1)]
    rng = np.random.default_rng(graine)
    hasard = bons_numeros(combinaisons_aleatoires(rng, aleatoires), avant)
    maxi = bons.max(axis=1) if j else np.zeros(len(c16), dtype=np.uint8)
    hmax = hasard.max(axis=1) if j else np.zeros(aleatoires, dtype=np.uint8)
    return ResultatTirage(
        jour, numeros, combis, j, comptes_par_bons(bons), maxi,
        gains(regles, TAILLE, bons, None).sum(axis=1),
        gains(regles, TAILLE, bons, mults).sum(axis=1),
        comptes_par_bons(hasard), hmax)


# --- 4.4 étude des comportements -------------------------------------------------

@dataclass
class Etude:
    """Pour chaque tirage, l'historique des 8 008 grilles gagnantes avant leur jackpot,
    et celui de grilles tirées au hasard sur la même période."""
    dates: list[date]            # tirages étudiés (à partir du 2e)
    nb_gagnantes: int
    nb_hasard: int
    g_max: np.ndarray            # (tirages × 11) nombre de grilles gagnantes par meilleur score atteint avant
    h_max: np.ndarray
    g_somme: np.ndarray          # (tirages × 11) somme des comptes à k bons numéros
    h_somme: np.ndarray
    g_hist: np.ndarray           # (tirages × 11 × plafond+1) répartition du nombre de tirages à k bons numéros
    h_hist: np.ndarray

    # -- règles de comportement testables --
    def part(self, critere: str, k: int, n: int, hasard: bool = False) -> np.ndarray:
        """Part des grilles respectant le critère, tirage par tirage.

        critere : "max_au_plus" (meilleur score avant <= n ; k ignoré),
                  "exactement", "au_moins", "au_plus" (nombre de tirages à k bons numéros comparé à n).
        """
        tot = self.nb_hasard if hasard else self.nb_gagnantes
        if critere == "max_au_plus":
            m = self.h_max if hasard else self.g_max
            return m[:, : n + 1].sum(axis=1) / tot
        h = (self.h_hist if hasard else self.g_hist)[:, k, :]
        n = min(n, h.shape[1] - 1)
        if critere == "exactement":
            return h[:, n] / tot
        if critere == "au_moins":
            return h[:, n:].sum(axis=1) / tot
        if critere == "au_plus":
            return h[:, : n + 1].sum(axis=1) / tot
        raise ValueError(f"Critère inconnu : {critere}")

    def comparer(self, critere: str, k: int = 0, n: int = 7) -> dict:
        """Compare la règle sur les grilles gagnantes et sur des grilles au hasard (test apparié par tirage)."""
        p = self.part(critere, k, n)
        q = self.part(critere, k, n, hasard=True)
        d = p - q
        ecart_type = float(d.std(ddof=1)) if len(d) > 1 else 0.0
        if ecart_type == 0:
            z, pval = 0.0, 1.0
        else:
            z = float(d.mean() / (ecart_type / math.sqrt(len(d))))
            pval = math.erfc(abs(z) / math.sqrt(2))
        return {
            "nb_tirages": len(d),
            "nombre_gagnantes": int(round(float((p * self.nb_gagnantes).sum()))),
            "total_gagnantes": len(d) * self.nb_gagnantes,
            "part_gagnantes": float(p.mean()),
            "part_hasard": float(q.mean()),
            "ecart": float(d.mean()),
            "p_valeur": pval,
            "conclusion": ("écart compatible avec le hasard" if pval >= 0.05
                           else "écart significatif : à confirmer sur d'autres tirages"),
        }

    def moyennes(self) -> tuple[np.ndarray, np.ndarray]:
        """Nombre moyen de tirages à 0..10 bons numéros avant le jackpot (gagnantes, hasard)."""
        return (self.g_somme.sum(axis=0) / (len(self.dates) * self.nb_gagnantes),
                self.h_somme.sum(axis=0) / (len(self.dates) * self.nb_hasard))


def calculer_etude(hist: Historique, aleatoires: int = 1000, graine: int = 0) -> Etude:
    c16, _ = _combinaisons16()
    rng = np.random.default_rng(graine)
    n = len(hist)
    plafond = max(n, 1)
    lignes = n - 1
    shape11 = (lignes, TAILLE + 1)
    g_max, h_max = np.zeros(shape11, np.int64), np.zeros(shape11, np.int64)
    g_som, h_som = np.zeros(shape11, np.int64), np.zeros(shape11, np.int64)
    g_hist = np.zeros((lignes, TAILLE + 1, plafond + 1), np.int32)
    h_hist = np.zeros((lignes, TAILLE + 1, plafond + 1), np.int32)
    for j in range(1, n):
        r = j - 1
        avant = hist.masques[:j]
        bons = TABLE16[c16.reshape(-1, 1) & _projeter16(avant, hist.numeros(j)).reshape(1, -1)]
        hbons = bons_numeros(combinaisons_aleatoires(rng, aleatoires), avant)
        for b, mx, som, hi in ((bons, g_max, g_som, g_hist), (hbons, h_max, h_som, h_hist)):
            comptes = comptes_par_bons(b)
            mx[r] = np.bincount(b.max(axis=1), minlength=TAILLE + 1)[: TAILLE + 1]
            som[r] = comptes.sum(axis=0)
            for k in range(TAILLE + 1):
                hi[r, k] = np.bincount(comptes[:, k], minlength=plafond + 1)[: plafond + 1]
    return Etude(hist.dates[1:], len(c16), aleatoires, g_max, h_max, g_som, h_som, g_hist, h_hist)


def etude_en_cache(hist: Historique, chemin: Path = FICHIER_CACHE, aleatoires: int = 1000) -> Etude:
    """Le calcul complet prend quelques secondes : on le garde tant qu'aucun tirage n'est ajouté."""
    cle = f"{len(hist)}-{hist.dates[-1].isoformat() if len(hist) else ''}-{aleatoires}"
    if chemin.exists():
        try:
            z = np.load(chemin, allow_pickle=False)
            if str(z["cle"]) == cle:
                return Etude([date.fromisoformat(d) for d in z["dates"]], int(z["nb_g"]), int(z["nb_h"]),
                             z["g_max"], z["h_max"], z["g_somme"], z["h_somme"], z["g_hist"], z["h_hist"])
        except Exception:
            pass
    e = calculer_etude(hist, aleatoires)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(chemin, cle=cle, dates=np.array([d.isoformat() for d in e.dates]),
                        nb_g=e.nb_gagnantes, nb_h=e.nb_hasard, g_max=e.g_max, h_max=e.h_max,
                        g_somme=e.g_somme, h_somme=e.h_somme, g_hist=e.g_hist, h_hist=e.h_hist)
    return e


# --- structure des tirages comparée au hasard ------------------------------------

STATS_STRUCTURE = ["pairs", "bas", "dizaines", "consecutifs", "somme"]


def _structures_tableau(tirages: np.ndarray) -> dict[str, np.ndarray]:
    """tirages : tableau (nb × 16) de numéros triés."""
    return {
        "pairs": (tirages % 2 == 0).sum(axis=1),
        "bas": (tirages <= 28).sum(axis=1),
        "dizaines": np.stack([((tirages // 10) == d).any(axis=1) for d in range(6)], axis=1).sum(axis=1),
        "consecutifs": (np.diff(tirages, axis=1) == 1).sum(axis=1),
        "somme": tirages.sum(axis=1),
    }


def comparer_structure(hist: Historique, simulations: int = 400, graine: int = 0) -> list[dict]:
    """Compare la moyenne observée de chaque caractéristique des tirages avec des séries
    de tirages simulés au hasard de même longueur."""
    obs = np.array([hist.numeros(i) for i in range(len(hist))])
    observe = _structures_tableau(obs)
    rng = np.random.default_rng(graine)
    n = len(hist)
    sims = np.sort(np.argsort(rng.random((simulations * n, 56)), axis=1)[:, :16] + 1, axis=1)
    simule = _structures_tableau(sims)
    lignes = []
    for cle in STATS_STRUCTURE:
        moyennes = simule[cle].reshape(simulations, n).mean(axis=1)
        attendu = float(moyennes.mean())
        o = float(observe[cle].mean())
        pval = float(np.mean(np.abs(moyennes - attendu) >= abs(o - attendu)))
        lignes.append({
            "caracteristique": cle, "moyenne_observee": o, "moyenne_hasard": attendu,
            "plage_hasard_95": (float(np.percentile(moyennes, 2.5)), float(np.percentile(moyennes, 97.5))),
            "p_valeur": pval,
            "conclusion": "compatible avec le hasard" if pval >= 0.05 else "écart inhabituel (à surveiller)",
            "repartition_observee": {int(v): int(c) for v, c in zip(*np.unique(observe[cle], return_counts=True))},
        })
    return lignes
