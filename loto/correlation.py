"""Corrélation d'une grille Loto avec les tirages précédents (Loto, EuroMillions, EuroDreams).

Un élément de la grille est « corrélé » s'il est égal à une valeur d'une source, ou à cette valeur ± la tolérance
(0, 1 ou 2 ; par défaut 1 : égaux et ±1). Sources : le dernier tirage publié AVANT le jour du tirage visé.
Les numéros de la grille (1 à 49) se comparent aux numéros des sources ; le Numéro Chance (1 à 10) ne se compare
qu'à un champ de même nature :
  - Loto précédent : tirage principal (numéros) et Chance (comparé au Chance) ; le 2nd tirage n'est utilisé
    qu'en second (seulement si rien au principal, priorité par défaut), et jamais avec le Chance ;
  - EuroMillions précédent : 5 numéros (comparés aux numéros), 2 étoiles (comparées au Chance) ;
  - EuroDreams précédent : 6 numéros (comparés aux numéros), N°Dream (comparé au Chance).
"""
from __future__ import annotations

import sqlite3
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional, Tuple

import numpy as np

SOURCES = {
    "lp": "Loto précédent : tirage principal (numéros)",
    "ls": "Loto précédent : 2nd tirage (numéros, en second)",
    "ch": "Loto précédent : Numéro Chance (comparé au Chance)",
    "em": "EuroMillions précédent : 5 numéros",
    "et": "EuroMillions précédent : 2 étoiles (comparées au Chance)",
    "ed": "EuroDreams précédent : 6 numéros",
    "dr": "EuroDreams précédent : N°Dream (comparé au Chance)",
}
NOMS_COURTS = {"lp": "Loto principal", "ls": "Loto 2nd tirage", "ch": "Chance du Loto", "em": "EuroMillions",
               "et": "étoiles EuroMillions", "ed": "EuroDreams", "dr": "N°Dream"}


@dataclass(frozen=True)
class ReglesCorrel:
    sources: Tuple[str, ...] = tuple(SOURCES)
    tolerance: int = 1
    priorite_loto: bool = True

    def resume(self) -> str:
        if not self.sources:
            return "aucune source"
        return (", ".join(NOMS_COURTS[s] for s in SOURCES if s in self.sources) + f" ; tolérance ±{self.tolerance}"
                + ("" if self.priorite_loto or not {"lp", "ls"} <= set(self.sources) else " ; sans priorité du principal"))


@dataclass(frozen=True)
class Tirage:
    date_tirage: date
    numeros: Tuple[int, ...]
    complement: Tuple[int, ...] = ()       # Chance (Loto), étoiles (EuroMillions), N°Dream (EuroDreams)
    second: Tuple[int, ...] = ()


@dataclass
class AutresTirages:
    em: List[Tirage] = field(default_factory=list)
    ed: List[Tirage] = field(default_factory=list)

    def __post_init__(self):
        self.em.sort(key=lambda t: t.date_tirage)
        self.ed.sort(key=lambda t: t.date_tirage)
        self._dm = [t.date_tirage for t in self.em]
        self._de = [t.date_tirage for t in self.ed]

    def em_avant(self, jour: date) -> Optional[Tirage]:
        i = bisect_left(self._dm, jour)
        return self.em[i - 1] if i else None

    def ed_avant(self, jour: date) -> Optional[Tirage]:
        i = bisect_left(self._de, jour)
        return self.ed[i - 1] if i else None

    def info(self) -> str:
        def un(nom, lst):
            return f"{nom} : {len(lst)} tirages" + (
                f" (du {lst[0].date_tirage:%d/%m/%Y} au {lst[-1].date_tirage:%d/%m/%Y})" if lst else "")
        return un("EuroMillions", self.em) + " · " + un("EuroDreams", self.ed)


def _liste(txt) -> Tuple[int, ...]:
    return tuple(int(x) for x in str(txt or "").split(",") if x.strip())


def charger_autres(cnx: sqlite3.Connection) -> AutresTirages:
    """EuroMillions (historique complet em_tirages s'il est chargé, sinon ed_euromillions) et EuroDreams."""
    em, ed = [], []
    for table in ("em_tirages", "ed_euromillions"):
        try:
            em = [Tirage(date.fromisoformat(r["date_tirage"]), _liste(r["numeros"]), _liste(r["etoiles"]))
                  for r in cnx.execute(f"SELECT date_tirage, numeros, etoiles FROM {table}")]
        except sqlite3.Error:
            em = []
        if em:
            break
    try:
        ed = [Tirage(date.fromisoformat(r["date_tirage"]), _liste(r["numeros"]), (int(r["dream"]),))
              for r in cnx.execute("SELECT date_tirage, numeros, dream FROM ed_tirages")]
    except sqlite3.Error:
        pass
    return AutresTirages(em, ed)


@dataclass(frozen=True)
class SourcesTirage:
    """Tirages précédents connus avant le tirage Loto du jour `pour`."""
    pour: date
    loto: Optional[Tirage]
    em: Optional[Tirage]
    ed: Optional[Tirage]

    def lignes(self) -> List[str]:
        out = []
        if self.loto:
            out.append(f"Loto du {self.loto.date_tirage:%d/%m/%Y} : {' '.join(map(str, self.loto.numeros))} "
                       f"· Chance {self.loto.complement[0]}"
                       + (f" · 2nd tirage {' '.join(map(str, self.loto.second))}" if self.loto.second else ""))
        else:
            out.append("Loto : aucun tirage avant cette date")
        if self.em:
            out.append(f"EuroMillions du {self.em.date_tirage:%d/%m/%Y} : {' '.join(map(str, self.em.numeros))} "
                       f"· étoiles {' '.join(map(str, self.em.complement))}")
        else:
            out.append("EuroMillions : pas de tirage connu avant cette date dans la base")
        if self.ed:
            out.append(f"EuroDreams du {self.ed.date_tirage:%d/%m/%Y} : {' '.join(map(str, self.ed.numeros))} "
                       f"· N°Dream {self.ed.complement[0]}")
        else:
            out.append("EuroDreams : pas encore de tirage à cette date (premier tirage le 06/11/2023)")
        return out


def sources_pour(h, autres: AutresTirages, jour: date) -> SourcesTirage:
    """Derniers tirages des trois jeux strictement avant `jour`. `h` : historique Loto (tirages normaux)."""
    lo = None
    i = h.avant(jour) - 1 if len(h) else -1
    while i >= 0 and h.types[i] != "normal":
        i -= 1
    if i >= 0:
        lo = Tirage(h.dates[i], tuple(h.numeros(i)), (h.chance(i),), tuple(h.second_de(i)))
    return SourcesTirage(jour, lo, autres.em_avant(jour), autres.ed_avant(jour))


@dataclass
class LienElement:
    element: str
    liens: List[str] = field(default_factory=list)

    @property
    def correle(self) -> bool:
        return bool(self.liens)


@dataclass
class DetailCorrel:
    elements: List[LienElement]       # 5 numéros puis le Chance
    sources: SourcesTirage
    regles: ReglesCorrel

    @property
    def nb_numeros(self) -> int:
        return sum(1 for e in self.elements[:5] if e.correle)

    @property
    def chance_correle(self) -> int:
        return int(self.elements[5].correle) if len(self.elements) > 5 else 0

    @property
    def total(self) -> int:
        return self.nb_numeros + self.chance_correle

    def texte(self) -> str:
        return " · ".join(f"{e.element} ↔ {' et '.join(e.liens)}" if e.liens else f"{e.element} : aucune"
                          for e in self.elements) + f" — {self.total} élément(s) corrélé(s) sur 6"


def _proches(x: int, valeurs, tol: int) -> List[int]:
    return [v for v in valeurs if abs(int(v) - x) <= tol]


def detailler(numeros, chance, s: SourcesTirage, regles: ReglesCorrel = ReglesCorrel()) -> DetailCorrel:
    tol, src = regles.tolerance, set(regles.sources)
    elements = []
    for x in sorted(int(n) for n in numeros):
        liens = []
        if s.loto:
            lp = [f"{v} du Loto du {s.loto.date_tirage:%d/%m}" for v in _proches(x, s.loto.numeros, tol)] \
                if "lp" in src else []
            ls = [f"{v} du 2nd tirage du {s.loto.date_tirage:%d/%m}" for v in _proches(x, s.loto.second, tol)] \
                if "ls" in src else []
            liens += lp + ([] if (regles.priorite_loto and lp) else ls)
        if "em" in src and s.em:
            liens += [f"{v} de l'EuroMillions du {s.em.date_tirage:%d/%m}" for v in _proches(x, s.em.numeros, tol)]
        if "ed" in src and s.ed:
            liens += [f"{v} de l'EuroDreams du {s.ed.date_tirage:%d/%m}" for v in _proches(x, s.ed.numeros, tol)]
        elements.append(LienElement(str(x), liens))
    c = int(chance)
    liens = []
    if "ch" in src and s.loto:
        liens += [f"Chance {v} du Loto du {s.loto.date_tirage:%d/%m}" for v in _proches(c, s.loto.complement, tol)]
    if "et" in src and s.em:
        liens += [f"étoile {v} de l'EuroMillions du {s.em.date_tirage:%d/%m}" for v in _proches(c, s.em.complement, tol)]
    if "dr" in src and s.ed:
        liens += [f"N°Dream {v} de l'EuroDreams du {s.ed.date_tirage:%d/%m}" for v in _proches(c, s.ed.complement, tol)]
    elements.append(LienElement(f"Chance {c}", liens))
    return DetailCorrel(elements, s, regles)


def couverture(s: SourcesTirage, regles: ReglesCorrel = ReglesCorrel()) -> Tuple[np.ndarray, np.ndarray]:
    """Masques des numéros (0..49) et des Chances (0..10) qui seraient corrélés.
    Le 2nd tirage, avec la priorité, ne compte que pour les numéros que le principal ne couvre pas : la priorité
    s'applique valeur par valeur, comme dans `detailler`."""
    tol, src = regles.tolerance, set(regles.sources)
    cn = np.zeros(50 + 2 * tol + 60, dtype=bool)
    cc = np.zeros(11 + 2 * tol + 20, dtype=bool)

    def marque(arr, valeurs):
        for v in valeurs:
            arr[max(0, int(v) - tol):int(v) + tol + 1] = True

    if s.loto:
        if "lp" in src:
            marque(cn, s.loto.numeros)
        if "ls" in src:
            marque(cn, s.loto.second)          # même résultat qu'avec la priorité : un numéro est corrélé ou non
        if "ch" in src:
            marque(cc, s.loto.complement)
    if s.em:
        if "em" in src:
            marque(cn, s.em.numeros)
        if "et" in src:
            marque(cc, s.em.complement)
    if s.ed:
        if "ed" in src:
            marque(cn, s.ed.numeros)
        if "dr" in src:
            marque(cc, s.ed.complement)
    cn, cc = cn[:50].copy(), cc[:11].copy()
    cn[0] = cc[0] = False
    return cn, cc


def compter(g: np.ndarray, chances: np.ndarray, s: SourcesTirage, regles: ReglesCorrel = ReglesCorrel()):
    """Pour un lot de grilles : (numéros corrélés sur 5, Chance corrélé 0/1, total sur 6)."""
    cn, cc = couverture(s, regles)
    nb = cn[np.asarray(g, dtype=np.int64)].sum(axis=1)
    nc = cc[np.asarray(chances, dtype=np.int64).reshape(-1)].astype(int)
    return nb, nc, nb + nc
