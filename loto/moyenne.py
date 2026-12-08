"""Préréglage « Moyenne des tirages » : la zone habituelle de chaque critère, mesurée sur les vrais tirages.

Pour un tirage visé à la date T, on prend tous les tirages normaux du format actuel (depuis le 06/10/2008)
publiés AVANT T. Chaque critère est mesuré sur chacun de ces vrais tirages, exactement comme il l'est sur une
grille jouée à la date T :
  - forme des 5 numéros : tirage principal et 2nd tirage (depuis le 04/11/2019) ;
  - éléments communs (4, 3, 2, 1), triplets et paires : chaque vrai tirage est comparé à tous les AUTRES
    tirages d'avant T, comme une grille est comparée à tous les tirages d'avant T ;
  - âge du plus récent tirage à 3 éléments communs : pour chaque vrai tirage, écart avec le plus récent tirage
    qui le précède et partage exactement 3 éléments avec lui ;
  - corrélation : chaque vrai tirage est comparé aux tirages précédents (Loto, EuroMillions, EuroDreams)
    connus avant sa propre date, avec les règles par défaut (toutes les sources, ±1).
La zone habituelle va du 10e au 90e centile : 80 % des vrais tirages y sont. Aucune valeur n'est écrite en dur.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, Optional, Tuple

import numpy as np

from . import correlation as C
from .analyses import NOMS_STRUCTURES, structures
from .moteur import PAIRES_IDX, TRIPLETS_IDX, HistoriqueLoto, TablesRarete, avec_seconds, elements_communs

CENTILES = (10, 90)
JOURS_PAR_MOIS = 30.44

# clé : (libellé de la ligne dans « Tous les critères », widget du formulaire)
CRITERES: Dict[str, Tuple[str, str]] = {
    "niv3": ("Tirages ayant exactement 3 éléments communs", "lo_c_trois_bande"),
    "age3": ("Âge du plus récent tirage à 3 éléments", "lo_c_trois_anc"),
    "niv4": ("Tirages à 4 éléments communs", "lo_c_niv4"),
    "niv2": ("Tirages à 2 éléments communs", "lo_c_niv2"),
    "niv1": ("Tirages à 1 élément communs", "lo_c_niv1"),
    "tri": ("Triplets d'éléments déjà sortis ensemble (sur 20)", "lo_c_tri"),
    "pai": ("Cumul des 15 paires d'éléments (fois sorties ensemble)", "lo_c_pai"),
    **{k: (v, f"lo_c_f_{k}") for k, v in NOMS_STRUCTURES.items()},
    "correl": ("Éléments corrélés (sur 6)", "lo_c_cor_tot"),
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
    nb_tirages: int          # tirages principaux mesurés
    nb_seconds: int          # 2nd tirages ajoutés pour la forme
    zones: Dict[str, Zone]

    def par_libelle(self) -> Dict[str, Zone]:
        return {CRITERES[k][0]: z for k, z in self.zones.items() if k in CRITERES}


def _zone(v, unite: str = "") -> Optional[Zone]:
    v = np.asarray(v, dtype=float)
    if not len(v):
        return None
    a, b = np.percentile(v, CENTILES)
    return Zone(float(v.mean()), int(np.floor(a)), int(np.ceil(b)), int(len(v)), unite)


def calculer_zones(h: HistoriqueLoto, T: date, autres: Optional[C.AutresTirages] = None,
                   seconds: bool = False) -> ZonesTirages:
    """seconds : les éléments communs (4, 3, 2, 1 et âge à 3 éléments) comptent aussi les 2nd tirages, comme la
    grille. Les tirages de référence restent les tirages principaux (5 numéros + Chance, comme une grille)."""
    zones_e = _zones_elements(avec_seconds(h) if seconds else h, T)
    fin = h.avant(T) if len(h) else 0
    idx = np.array([i for i in range(fin) if h.types[i] == "normal"], dtype=np.int64)
    zones: Dict[str, Zone] = {}
    if not len(idx):
        return ZonesTirages(T, 0, 0, zones)
    # forme : principal + 2nd tirage
    nums = h.nums[idx]
    sec = h.second[idx]
    sec = sec[sec.any(axis=1)]
    toutes = np.concatenate([nums, sec]) if len(sec) else nums
    for k, v in structures(toutes).items():
        z = _zone(v)
        if z:
            zones[k] = z
    zones.update(zones_e)
    e = h.elements[idx]
    # triplets et paires, sans compter le tirage lui-même
    t = TablesRarete.depuis(h, fin)
    es = np.sort(e, axis=1)
    tri = np.zeros(len(es), dtype=np.int32)
    for a, b, c in TRIPLETS_IDX:
        tri += t.triplets[es[:, a], es[:, b], es[:, c]] > 1
    pai = np.zeros(len(es), dtype=np.int64)
    for a, b in PAIRES_IDX:
        pai += t.paires[es[:, a], es[:, b]] - 1
    zones["tri"], zones["pai"] = _zone(tri), _zone(pai)
    # corrélation avec les tirages précédents (règles par défaut)
    if autres is not None:
        regles = C.ReglesCorrel()
        tot = []
        for i in idx:
            s = C.sources_pour(h, autres, h.dates[i])
            if s.loto is None:
                continue
            _, _, t6 = C.compter(h.nums[i:i + 1], h.chances[i:i + 1], s, regles)
            tot.append(int(t6[0]))
        z = _zone(tot)
        if z:
            zones["correl"] = z
    return ZonesTirages(T, int(len(idx)), int(len(sec)), zones)


def _zones_elements(h: HistoriqueLoto, T: date) -> Dict[str, Zone]:
    """Éléments communs de chaque tirage principal d'avant T avec tous les autres tirages d'avant T."""
    fin = h.avant(T) if len(h) else 0
    idx = np.array([i for i in range(fin) if h.types[i] == "normal"], dtype=np.int64)
    zones: Dict[str, Zone] = {}
    if not len(idx):
        return zones
    k = elements_communs(h, h.elements[idx], fin)         # (n, fin) ; la diagonale (le tirage lui-même) vaut 6
    for n in (4, 3, 2, 1):
        zones[f"niv{n}"] = _zone((k == n).sum(axis=1))
    ordi = np.array([d.toordinal() for d in h.dates[:fin]], dtype=np.int64)
    ages = []
    for r, i in enumerate(idx):
        j = np.nonzero(k[r, :i] == 3)[0]
        if len(j):
            ages.append((ordi[i] - ordi[j[-1]]) / JOURS_PAR_MOIS)
    z = _zone(ages, "mois")
    if z:
        zones["age3"] = z
    return zones
