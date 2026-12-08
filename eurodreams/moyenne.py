"""Préréglage « Moyenne des tirages » (EuroDreams) : la zone habituelle de chaque critère, mesurée sur les vrais
tirages.

Pour un tirage visé à la date T, on prend tous les tirages publiés AVANT T (depuis le 06/11/2023). Chaque critère
est mesuré sur chacun de ces vrais tirages, comme il l'est sur une grille jouée à la date T :
  - forme des 6 numéros : tous les tirages ;
  - éléments communs (0 à 7), triplets et paires : chaque vrai tirage est comparé à tous les AUTRES tirages
    d'avant T, comme une grille est comparée à tous les tirages d'avant T ;
  - corrélation : chaque vrai tirage est comparé aux tirages précédents (EuroDreams, EuroMillions, Loto) connus
    avant sa propre date, avec les règles par défaut (toutes les sources, ±1).
La zone habituelle va du 10e au 90e centile : 80 % des vrais tirages y sont. Aucune valeur n'est écrite en dur.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, Optional, Tuple

import numpy as np

from . import correlation as C
from .analyses import structures
from .moteur import PAIRES_IDX, TRIPLETS_IDX, HistoriqueED, TablesRarete, codes_communs, elements_depuis_codes

CENTILES = (10, 90)


def libelle_niveau(k: int) -> str:
    """Libellé de la ligne « Tirages passés à k bons éléments » dans « Tous les critères »."""
    return f"Tirages passés à {k} bon{'s' if k > 1 else ''} élément{'s' if k > 1 else ''}"


@dataclass(frozen=True)
class Critere:
    libelle: str             # ligne dans « Tous les critères »
    cle: str                 # widget (sans le préfixe ed_c_)
    sorte: str               # « plage » (curseur), « nombre » (Exactement / Entre...), « niveau »
    bornes: Tuple[int, int]
    mode: str = ""           # widget du choix Indifférent / Choisir (par défaut cle + "_m")
    choisir: str = "Choisir"


CRITERES: Dict[str, Critere] = {
    "dates": Critere("Numéros de 1 à 31 (les dates)", "dates", "plage", (0, 6)),
    "mult5": Critere("Multiples de 5", "mult5", "plage", (0, 6)),
    "pairs": Critere("Numéros pairs", "npairs", "nombre", (0, 6)),
    "consecutifs": Critere("Paires de numéros qui se suivent", "nconsec", "nombre", (0, 5)),
    "bas": Critere("Numéros bas (1 à 20)", "nbas", "nombre", (0, 6)),
    "dizaines": Critere("Dizaines couvertes", "diz", "plage", (1, 4), "dizm"),
    "somme": Critere("Somme des numéros", "somme", "plage", (21, 225), "somm", "Choisir une plage"),
    "max_dizaine": Critere("Maximum de numéros dans une même dizaine", "ndiz", "nombre", (0, 6)),
    "max_unite": Critere("Maximum de numéros avec le même dernier chiffre", "nfin", "nombre", (0, 6)),
    "ecart": Critere("Écart entre le plus petit et le plus grand numéro", "ampl", "plage", (5, 39)),
    "tri": Critere("Triplets déjà sortis ensemble", "ntri", "nombre", (0, 20)),
    "pai": Critere("Cumul des 15 paires (fois sorties ensemble)", "npai", "nombre", (0, 1000)),
    **{f"niv{k}": Critere(libelle_niveau(k), str(k), "niveau", (0, 1000)) for k in range(7, -1, -1)},
    "correl": Critere("Éléments corrélés aux tirages précédents (sur 7)", "cor_total", "nombre", (0, 7)),
}


@dataclass(frozen=True)
class Zone:
    moyenne: float
    bas: int
    haut: int
    nb: int

    @property
    def plage(self) -> Tuple[int, int]:
        return (self.bas, self.haut)

    def texte(self) -> str:
        moy = f"{self.moyenne:.1f}".replace(".", ",")
        return f"moyenne {moy} · 80 % entre {self.bas} et {self.haut}"

    def contient(self, v: float) -> bool:
        return self.bas <= v <= self.haut


@dataclass
class ZonesTirages:
    reference: date
    nb_tirages: int
    zones: Dict[str, Zone]

    def par_libelle(self) -> Dict[str, Zone]:
        return {CRITERES[k].libelle: z for k, z in self.zones.items() if k in CRITERES}


def _zone(v) -> Optional[Zone]:
    v = np.asarray(v, dtype=float)
    if not len(v):
        return None
    a, b = np.percentile(v, CENTILES)
    return Zone(float(v.mean()), int(np.floor(a)), int(np.ceil(b)), int(len(v)))


def calculer_zones(h: HistoriqueED, T: date, autres=None) -> ZonesTirages:
    fin = h.avant(T) if len(h) else 0
    zones: Dict[str, Optional[Zone]] = {}
    if fin < 2:
        return ZonesTirages(T, fin, {})
    nums, drs = h.nums[:fin], h.dreams[:fin]
    g = np.sort(nums.astype(np.int64), axis=1)
    s = structures(g)
    for k in ("pairs", "consecutifs", "bas", "dizaines", "somme"):
        zones[k] = _zone(s[k])
    diz = np.minimum(g // 10, 3)
    zones["max_dizaine"] = _zone(np.stack([(diz == d).sum(1) for d in range(4)], 1).max(1))
    zones["max_unite"] = _zone(np.stack([(g % 10 == u).sum(1) for u in range(10)], 1).max(1))
    zones["ecart"] = _zone(g[:, -1] - g[:, 0])
    zones["dates"] = _zone((g <= 31).sum(axis=1))
    zones["mult5"] = _zone((g % 5 == 0).sum(axis=1))
    # éléments communs : chaque vrai tirage contre tous les autres tirages d'avant T
    el = elements_depuis_codes(codes_communs(h.tranche(0, fin), nums, drs)).astype(np.int64)
    np.fill_diagonal(el, -1)
    for k in range(8):
        zones[f"niv{k}"] = _zone((el == k).sum(axis=1))
    # triplets et paires, sans compter le tirage lui-même
    t = TablesRarete.depuis(h.tranche(0, fin))
    tri = np.zeros(fin, dtype=np.int64)
    for a, b, c in TRIPLETS_IDX:
        tri += t.triplets[g[:, a], g[:, b], g[:, c]] > 1
    pai = np.zeros(fin, dtype=np.int64)
    for a, b in PAIRES_IDX:
        pai += t.paires[g[:, a], g[:, b]] - 1
    zones["tri"], zones["pai"] = _zone(tri), _zone(pai)
    # corrélation avec les tirages précédents (règles par défaut)
    if autres is not None:
        regles = C.ReglesCorrel()
        tot = []
        for i in range(1, fin):
            src = C.sources_pour(h, autres, h.dates[i])
            _, _, t7 = C.compter(h.nums[i:i + 1], h.dreams[i:i + 1], src, regles)
            tot.append(int(t7[0]))
        zones["correl"] = _zone(tot)
    return ZonesTirages(T, int(fin), {k: z for k, z in zones.items() if z is not None})
