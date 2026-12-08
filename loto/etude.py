"""Études du Loto : rétro-test de la méthode comparé à des grilles au hasard, taux d'acceptation, attendus.

Ces études décrivent le filtre ; elles ne mesurent pas un pouvoir prédictif et on ne doit pas s'attendre à un
écart durable entre les vrais tirages et le hasard.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import comb
from typing import Dict, List, Optional

import numpy as np

from .config import COMBOS, ReglesLoto
from .moteur import HistoriqueLoto, LigneRetro, ReglesMethode, evaluer, grilles_hasard, retro_test


@dataclass
class EtudeRetro:
    lignes: List[LigneRetro]
    taux_reels: float
    taux_hasard: float
    nb_hasard: int
    hasard_par_date: Dict[date, float]
    tronquees: int

    @property
    def nb(self) -> int:
        return len(self.lignes)

    @property
    def acceptes(self) -> int:
        return sum(1 for l in self.lignes if l.valide)


def etude_retro(h: HistoriqueLoto, regles: ReglesLoto, debut: date, fin: date,
                methode: Optional[ReglesMethode] = None, par_date: int = 200, graine: int = 12345) -> EtudeRetro:
    """Rétro-test des vrais tirages de la période et, à chaque date, `par_date` grilles au hasard jugées avec le
    même historique antérieur : les deux taux sont affichés côte à côte."""
    rm = methode or ReglesMethode.depuis(regles)
    lignes = retro_test(h, regles, debut, fin, rm)
    rng_graine = int(graine)
    par = {}
    total_ok = total = 0
    for n, l in enumerate(lignes):
        g = grilles_hasard(par_date, rng_graine + n, regles)
        ok = evaluer(h, g, l.date_tirage, rm)
        par[l.date_tirage] = float(ok.mean())
        total_ok += int(ok.sum())
        total += len(ok)
    taux_r = sum(1 for l in lignes if l.valide) / len(lignes) if lignes else 0.0
    return EtudeRetro(lignes, taux_r, total_ok / total if total else 0.0, total, par,
                      sum(1 for l in lignes if l.tronquee))


def taux_acceptation(h: HistoriqueLoto, regles: ReglesLoto, T: date, methode: Optional[ReglesMethode] = None,
                     n: Optional[int] = None, graine: Optional[int] = None) -> float:
    """Part des grilles au hasard acceptées par la méthode pour le tirage visé T."""
    rm = methode or ReglesMethode.depuis(regles)
    n = int(n or regles.brut["etude"]["grilles_hasard"])
    g = grilles_hasard(n, int(graine if graine is not None else regles.brut["etude"]["graine"]), regles)
    return float(evaluer(h, g, T, rm).mean())


def attendus_par_combo(nb_tirages: int, regles: ReglesLoto) -> Dict[tuple, float]:
    """Nombre moyen de tirages, pour une grille au hasard, dans chaque combinaison (bons numéros, Chance)."""
    return {(k, c): nb_tirages * regles.probabilite(k, c) for k, c in COMBOS}


def attendus_par_niveau(nb_tirages: int, regles: ReglesLoto) -> Dict[int, float]:
    out = {k: 0.0 for k in range(7)}
    for (k, c), v in attendus_par_combo(nb_tirages, regles).items():
        out[k + c] += v
    return out


def proba_second(k: int, regles: ReglesLoto) -> float:
    n, t = regles.numeros_total, regles.numeros_tires
    return comb(t, k) * comb(n - t, t - k) / comb(n, t)


def jeu_rares(h, regles):
    """Le Loto vu par le rétro-test « grilles rares contre hasard » (keno/rares.py) : tirages normaux seulement."""
    from keno.rares import Jeu
    from .moteur import montant
    normal = np.array([t == "normal" for t in h.types], dtype=bool)

    def table(i: int) -> np.ndarray:
        t = np.zeros((6, 2))
        for k in range(6):
            for c in range(2):
                t[k, c] = montant(h, i, k, c, regles)[0]
        return t
    return Jeu("Loto", h.nums, h.chances.reshape(-1, 1), regles.numeros_total, regles.chance_total,
               regles.prix(5, 1), normal, np.nonzero(normal)[0], table, h.dates)
