"""Préréglage « Moyenne des tirages » (EuroMillions) : la zone habituelle de chaque critère, mesurée sur les vrais
tirages.

Pour un tirage visé à la date T, on prend tous les tirages publiés AVANT T (depuis le 13/02/2004). Chaque critère
est mesuré sur chacun de ces vrais tirages, comme il l'est sur une grille jouée à la date T :
  - forme des 5 numéros : tous les tirages ;
  - forme des 2 étoiles : seulement les tirages à 12 étoiles (depuis le 27/09/2016), comme une grille d'aujourd'hui ;
  - éléments communs (0 à 7), triplets, paires, paire d'étoiles : chaque vrai tirage est comparé à tous les AUTRES
    tirages d'avant T, comme une grille est comparée à tous les tirages d'avant T ;
  - corrélation : chaque vrai tirage est comparé aux tirages précédents (EuroMillions, EuroDreams, Loto) connus
    avant sa propre date, avec les règles par défaut (toutes les sources, ±1).
La zone habituelle va du 10e au 90e centile : 80 % des vrais tirages y sont. Aucune valeur n'est écrite en dur.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, Optional, Tuple

import numpy as np

from . import correlation as C
from .analyses import structures, structures_etoiles
from .moteur import (PAIRES_IDX, TRIPLETS_IDX, HistoriqueEM, TablesRarete, codes_communs, elements_depuis_codes)

CENTILES = (10, 90)


def libelle_niveau(k: int) -> str:
    """Libellé de la ligne « Tirages passés à k bons éléments » dans « Tous les critères »."""
    return f"Tirages passés à {k} bon{'s' if k > 1 else ''} élément{'s' if k > 1 else ''}"


# clé : (libellé de la ligne dans « Tous les critères », clé du widget, sorte de widget, bornes du widget)
# sorte : « plage » (curseur), « nombre » (Exactement / Entre...), « niveau » (tableau des éléments communs)
CRITERES: Dict[str, Tuple[str, str, str, Tuple[int, int]]] = {
    "dates": ("Numéros de 1 à 31 (les dates)", "dates", "plage", (0, 5)),
    "mult5": ("Multiples de 5", "mult5", "plage", (0, 5)),
    "pairs": ("Numéros pairs", "pairs", "nombre", (0, 5)),
    "consecutifs": ("Paires de numéros qui se suivent", "nbconsec", "nombre", (0, 4)),
    "bas": ("Numéros bas (1 à 25)", "bas", "nombre", (0, 5)),
    "dizaines": ("Dizaines couvertes", "diz", "plage", (1, 5)),
    "somme": ("Somme des 5 numéros", "somme", "plage", (15, 240)),
    "max_dizaine": ("Maximum de numéros dans une même dizaine", "maxdiz", "nombre", (0, 5)),
    "max_unite": ("Maximum de numéros avec le même dernier chiffre", "finale", "nombre", (0, 5)),
    "ecart": ("Écart entre le plus petit et le plus grand numéro", "ampl", "plage", (4, 49)),
    "et_paires": ("Étoiles paires", "etp", "nombre", (0, 2)),
    "et_basses": ("Étoiles basses (1 à 6)", "etb", "nombre", (0, 2)),
    "et_somme": ("Somme des 2 étoiles", "etsomme", "plage", (3, 23)),
    "tri": ("Triplets déjà sortis ensemble (sur 10)", "tri2", "nombre", (0, 100)),
    "pai": ("Cumul des 10 paires (fois sorties ensemble)", "pai2", "nombre", (0, 2000)),
    "pe": ("Paire d'étoiles déjà sortie (fois)", "pe2", "nombre", (0, 500)),
    **{f"niv{k}": (libelle_niveau(k), str(k), "niveau", (0, 5000)) for k in range(7, -1, -1)},
    "correl": ("Éléments corrélés aux tirages précédents (sur 7)", "cor_total", "nombre", (0, 7)),
}


@dataclass(frozen=True)
class Zone:
    moyenne: float
    bas: int
    haut: int
    nb: int                  # nombre de valeurs mesurées
    unite: str = ""

    @property
    def plage(self) -> Tuple[int, int]:
        return (self.bas, self.haut)

    def texte(self) -> str:
        u = f" {self.unite}" if self.unite else ""
        moy = f"{self.moyenne:.1f}".replace(".", ",")
        return f"moyenne {moy}{u} · 80 % entre {self.bas} et {self.haut}{u}"

    def contient(self, v: float) -> bool:
        return self.bas <= v <= self.haut


@dataclass
class ZonesTirages:
    reference: date
    nb_tirages: int          # tirages mesurés (numéros)
    nb_12_etoiles: int       # tirages à 12 étoiles (forme des étoiles)
    zones: Dict[str, Zone]

    def par_libelle(self) -> Dict[str, Zone]:
        return {CRITERES[k][0]: z for k, z in self.zones.items() if k in CRITERES}


def _zone(v, unite: str = "") -> Optional[Zone]:
    v = np.asarray(v, dtype=float)
    if not len(v):
        return None
    a, b = np.percentile(v, CENTILES)
    return Zone(float(v.mean()), int(np.floor(a)), int(np.ceil(b)), int(len(v)), unite)


def calculer_zones(h: HistoriqueEM, T: date, autres: Optional[C.AutresTirages] = None) -> ZonesTirages:
    fin = h.avant(T) if len(h) else 0
    zones: Dict[str, Zone] = {}
    if fin < 2:
        return ZonesTirages(T, fin, 0, zones)
    nums, ets = h.nums[:fin], h.etoiles[:fin]
    # forme des numéros
    s = structures(nums)
    noms = {"pairs": "pairs", "consecutifs": "consecutifs", "bas": "bas", "dizaines": "dizaines", "somme": "somme",
            "max_dizaine": "max_dizaine", "max_unite": "max_unite", "ecart": "ecart"}
    for k, cle in noms.items():
        zones[k] = _zone(s[cle])
    g = np.sort(nums, axis=1)
    zones["dates"] = _zone((g <= 31).sum(axis=1))
    zones["mult5"] = _zone((g % 5 == 0).sum(axis=1))
    # forme des étoiles : tirages à 12 étoiles seulement
    douze = h.nb_et[:fin] == 12
    if douze.any():
        se = structures_etoiles(ets[douze])
        zones["et_paires"], zones["et_basses"], zones["et_somme"] = (_zone(se["paires_pairs"]), _zone(se["basses"]),
                                                                      _zone(se["somme"]))
    # éléments communs : chaque vrai tirage contre tous les autres tirages d'avant T
    el = elements_depuis_codes(codes_communs(h.tranche(0, fin), nums, ets)).astype(np.int64)
    np.fill_diagonal(el, -1)
    for k in range(8):
        zones[f"niv{k}"] = _zone((el == k).sum(axis=1))
    # triplets, paires et paire d'étoiles, sans compter le tirage lui-même
    t = TablesRarete.depuis(h.tranche(0, fin))
    tri = np.zeros(fin, dtype=np.int64)
    for a, b, c in TRIPLETS_IDX:
        tri += t.triplets[g[:, a], g[:, b], g[:, c]] > 1
    pai = np.zeros(fin, dtype=np.int64)
    for a, b in PAIRES_IDX:
        pai += t.paires[g[:, a], g[:, b]] - 1
    e = np.sort(ets, axis=1)
    zones["tri"], zones["pai"], zones["pe"] = _zone(tri), _zone(pai), _zone(t.paires_e[e[:, 0], e[:, 1]] - 1)
    # corrélation avec les tirages précédents (règles par défaut)
    if autres is not None:
        regles = C.ReglesCorrel()
        tot = []
        for i in range(1, fin):
            src = C.sources_pour(h, autres, h.dates[i])
            _, _, t7 = C.compter(h.nums[i:i + 1], h.etoiles[i:i + 1], src, regles)
            tot.append(int(t7[0]))
        z = _zone(tot)
        if z:
            zones["correl"] = z
    return ZonesTirages(T, int(fin), int(douze.sum()), {k: z for k, z in zones.items() if z is not None})
