"""Corrélation d'une grille EuroMillions avec les tirages précédents (EuroMillions, EuroDreams, Loto).

Un élément de la grille est « corrélé » s'il est égal à un numéro d'une source, ou à ce numéro ± la tolérance
(0, 1 ou 2 ; 0 = numéro identique seulement). Sources : le dernier tirage publié AVANT le jour du tirage visé
(jamais un tirage du même jour, qu'on ne peut pas connaître au moment de jouer) :
  - EuroMillions précédent : ses 5 numéros (comparés aux numéros) et ses 2 étoiles (comparées aux étoiles) ;
  - EuroDreams précédent : ses 6 numéros (1 à 40) comparés aux numéros, son N°Dream (1 à 5) aux étoiles ;
  - Loto précédent : tirage principal, puis second tirage seulement si rien au principal (priorité par défaut) ;
    ses numéros se comparent aux numéros, son numéro Chance (1 à 10) aux étoiles.
Chaque source n'existe qu'à partir de sa date (EuroDreams depuis le 06/11/2023) : l'application l'indique.
"""
from __future__ import annotations

import sqlite3
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import date
from math import erfc, sqrt
from typing import List, Optional, Tuple

import numpy as np

SOURCES = {
    "em": "EuroMillions précédent : 5 numéros",
    "et": "EuroMillions précédent : 2 étoiles",
    "ed": "EuroDreams précédent : 6 numéros",
    "dr": "EuroDreams précédent : N°Dream (comparé aux étoiles)",
    "lp": "Loto précédent : tirage principal",
    "ls": "Loto précédent : second tirage",
    "ch": "Loto précédent : numéro Chance (comparé aux étoiles)",
}
NOMS_COURTS = {"em": "EuroMillions", "et": "étoiles EuroMillions", "ed": "EuroDreams", "dr": "N°Dream",
               "lp": "Loto principal", "ls": "Loto second tirage", "ch": "numéro Chance"}


@dataclass(frozen=True)
class ReglesCorrel:
    sources: Tuple[str, ...] = tuple(SOURCES)
    tolerance: int = 1
    priorite_loto: bool = True

    def resume(self) -> str:
        if not self.sources:
            return "aucune source"
        return (", ".join(NOMS_COURTS[s] for s in SOURCES if s in self.sources) + f" ; tolérance ±{self.tolerance}"
                + ("" if self.priorite_loto or not {"lp", "ls"} <= set(self.sources) else " ; sans priorité du Loto"))


@dataclass(frozen=True)
class Tirage:
    date_tirage: date
    numeros: Tuple[int, ...]
    complement: Tuple[int, ...] = ()       # étoiles (EuroMillions), N°Dream (EuroDreams), Chance (Loto)
    second: Tuple[int, ...] = ()           # second tirage du Loto


@dataclass
class AutresTirages:
    """Tirages EuroDreams et Loto, triés par date."""
    ed: List[Tirage] = field(default_factory=list)
    loto: List[Tirage] = field(default_factory=list)

    def __post_init__(self):
        self.ed.sort(key=lambda t: t.date_tirage)
        self.loto.sort(key=lambda t: t.date_tirage)
        self._de = [t.date_tirage for t in self.ed]
        self._dl = [t.date_tirage for t in self.loto]

    def ed_avant(self, jour: date) -> Optional[Tirage]:
        i = bisect_left(self._de, jour)
        return self.ed[i - 1] if i else None

    def loto_avant(self, jour: date) -> Optional[Tirage]:
        i = bisect_left(self._dl, jour)
        return self.loto[i - 1] if i else None

    def info(self) -> str:
        def un(nom, lst):
            return f"{nom} : {len(lst)} tirages" + (
                f" (du {lst[0].date_tirage:%d/%m/%Y} au {lst[-1].date_tirage:%d/%m/%Y})" if lst else "")
        return un("EuroDreams", self.ed) + " · " + un("Loto", self.loto)


def _liste(txt) -> Tuple[int, ...]:
    return tuple(int(x) for x in str(txt or "").split(",") if x.strip())


def charger_autres(cnx: sqlite3.Connection) -> AutresTirages:
    """EuroDreams (table ed_tirages) et Loto (table loto_tirages de la rubrique Loto, sinon ed_loto)."""
    ed, loto = [], []
    try:
        ed = [Tirage(date.fromisoformat(r["date_tirage"]), _liste(r["numeros"]), (int(r["dream"]),))
              for r in cnx.execute("SELECT date_tirage, numeros, dream FROM ed_tirages")]
    except sqlite3.Error:
        pass
    try:        # historique complet de la rubrique Loto s'il est chargé, sinon celui d'EuroDreams (496 tirages)
        loto = [Tirage(date.fromisoformat(r["date_tirage"]), _liste(r["numeros"]), (int(r["chance"]),),
                       _liste(r["second"]))
                for r in cnx.execute("SELECT date_tirage, numeros, chance, second FROM loto_tirages "
                                     "WHERE type = 'normal' AND format = '5/49'")]
    except sqlite3.Error:
        loto = []
    if not loto:
        try:
            loto = [Tirage(date.fromisoformat(r["date_tirage"]), _liste(r["numeros"]), (int(r["chance"]),),
                           _liste(r["second"]))
                    for r in cnx.execute("SELECT date_tirage, numeros, chance, second FROM ed_loto")]
        except sqlite3.Error:
            pass
    return AutresTirages(ed, loto)


@dataclass(frozen=True)
class SourcesTirage:
    """Tirages précédents connus avant le tirage EuroMillions du jour `pour`."""
    pour: date
    em: Optional[Tirage]
    ed: Optional[Tirage]
    loto: Optional[Tirage]

    def lignes(self) -> List[str]:
        out = []
        if self.em:
            out.append(f"EuroMillions du {self.em.date_tirage:%d/%m/%Y} : {' '.join(map(str, self.em.numeros))} "
                       f"· étoiles {' '.join(map(str, self.em.complement))}")
        else:
            out.append("EuroMillions : aucun tirage avant cette date")
        if self.ed:
            out.append(f"EuroDreams du {self.ed.date_tirage:%d/%m/%Y} : {' '.join(map(str, self.ed.numeros))} "
                       f"· N°Dream {self.ed.complement[0]}")
        else:
            out.append("EuroDreams : pas encore de tirage à cette date (premier tirage le 06/11/2023)")
        if self.loto:
            out.append(f"Loto du {self.loto.date_tirage:%d/%m/%Y} : {' '.join(map(str, self.loto.numeros))} "
                       f"· Chance {self.loto.complement[0]}"
                       + (f" · second tirage {' '.join(map(str, self.loto.second))}" if self.loto.second else ""))
        else:
            out.append("Loto : pas de tirage connu avant cette date dans la base")
        return out


def sources_pour(h, autres: AutresTirages, jour: date) -> SourcesTirage:
    """Derniers tirages des trois jeux strictement avant `jour`. `h` : historique EuroMillions."""
    em = None
    i = h.avant(jour) - 1 if len(h) else -1
    if i >= 0:
        em = Tirage(h.dates[i], tuple(h.numeros(i)), tuple(h.etoiles_de(i)))
    return SourcesTirage(jour, em, autres.ed_avant(jour), autres.loto_avant(jour))


@dataclass
class LienElement:
    element: str
    liens: List[str] = field(default_factory=list)

    @property
    def correle(self) -> bool:
        return bool(self.liens)


@dataclass
class DetailCorrel:
    elements: List[LienElement]       # 5 numéros puis 2 étoiles
    sources: SourcesTirage
    regles: ReglesCorrel

    @property
    def nb_numeros(self) -> int:
        return sum(1 for e in self.elements[:5] if e.correle)

    @property
    def nb_etoiles(self) -> int:
        return sum(1 for e in self.elements[5:] if e.correle)

    @property
    def total(self) -> int:
        return self.nb_numeros + self.nb_etoiles

    def texte(self) -> str:
        return " · ".join(f"{e.element} ↔ {' et '.join(e.liens)}" if e.liens else f"{e.element} : aucune"
                          for e in self.elements) + f" — {self.total} élément(s) corrélé(s) sur 7"


def _proches(x: int, valeurs, tol: int) -> List[int]:
    return [v for v in valeurs if abs(int(v) - x) <= tol]


def detailler(numeros, etoiles, s: SourcesTirage, regles: ReglesCorrel = ReglesCorrel()) -> DetailCorrel:
    """Pour chaque élément de la grille : corrélé ou non, avec quelle source et quel numéro."""
    tol, src = regles.tolerance, set(regles.sources)
    elements = []
    for x in sorted(int(n) for n in numeros):
        liens = []
        if "em" in src and s.em:
            liens += [f"{v} de l'EuroMillions du {s.em.date_tirage:%d/%m}" for v in _proches(x, s.em.numeros, tol)]
        if "ed" in src and s.ed:
            liens += [f"{v} de l'EuroDreams du {s.ed.date_tirage:%d/%m}" for v in _proches(x, s.ed.numeros, tol)]
        if s.loto:
            lp = [f"{v} du Loto du {s.loto.date_tirage:%d/%m}" for v in _proches(x, s.loto.numeros, tol)] \
                if "lp" in src else []
            ls = [f"{v} du second tirage du Loto du {s.loto.date_tirage:%d/%m}"
                  for v in _proches(x, s.loto.second, tol)] if "ls" in src else []
            liens += lp + ([] if (regles.priorite_loto and lp) else ls)
        elements.append(LienElement(str(x), liens))
    for e in sorted(int(x) for x in etoiles):
        liens = []
        if "et" in src and s.em:
            liens += [f"étoile {v} de l'EuroMillions du {s.em.date_tirage:%d/%m}"
                      for v in _proches(e, s.em.complement, tol)]
        if "dr" in src and s.ed:
            liens += [f"N°Dream {v} de l'EuroDreams du {s.ed.date_tirage:%d/%m}"
                      for v in _proches(e, s.ed.complement, tol)]
        if "ch" in src and s.loto:
            liens += [f"Chance {v} du Loto du {s.loto.date_tirage:%d/%m}" for v in _proches(e, s.loto.complement, tol)]
        elements.append(LienElement(f"★{e}", liens))
    return DetailCorrel(elements, s, regles)


def couverture(s: SourcesTirage, regles: ReglesCorrel = ReglesCorrel()) -> Tuple[np.ndarray, np.ndarray]:
    """Masques des numéros (indices 0..50) et des étoiles (0..12) qui seraient corrélés.
    Aux extrémités, ± la tolérance ne sort pas du domaine (pas de 0, pas de 51)."""
    tol, src = regles.tolerance, set(regles.sources)
    cn = np.zeros(51 + 2 * tol + 60, dtype=bool)
    ce = np.zeros(13 + 2 * tol + 20, dtype=bool)

    def marque(arr, valeurs):
        for v in valeurs:
            arr[max(0, int(v) - tol):int(v) + tol + 1] = True

    if s.em:
        if "em" in src:
            marque(cn, s.em.numeros)
        if "et" in src:
            marque(ce, s.em.complement)
    if s.ed:
        if "ed" in src:
            marque(cn, s.ed.numeros)
        if "dr" in src:
            marque(ce, s.ed.complement)
    if s.loto:
        if "lp" in src:
            marque(cn, s.loto.numeros)
        if "ls" in src:
            marque(cn, s.loto.second)
        if "ch" in src:
            marque(ce, s.loto.complement)
    cn, ce = cn[:51].copy(), ce[:13].copy()
    cn[0] = ce[0] = False
    return cn, ce


def compter(g: np.ndarray, et: np.ndarray, s: SourcesTirage, regles: ReglesCorrel = ReglesCorrel()):
    """Pour un lot de grilles : (numéros corrélés sur 5, étoiles corrélées sur 2, total sur 7)."""
    cn, ce = couverture(s, regles)
    nb = cn[np.asarray(g, dtype=np.int64)].sum(axis=1)
    ne = ce[np.asarray(et, dtype=np.int64)].sum(axis=1)
    return nb, ne, nb + ne


# --- étude sur tout l'historique -------------------------------------------------------------

@dataclass
class EtudeCorrel:
    regles: ReglesCorrel
    nb_reels: int
    reels: np.ndarray
    hasard: np.ndarray
    gain_hasard: np.ndarray           # numéros communs de chaque grille au hasard avec le tirage du jour
    couverture_moy: float
    premiere_date: Optional[date]
    p_valeur: float
    z: float
    avec_ed: int                      # tirages pour lesquels un EuroDreams précédent existait
    avec_loto: int

    def repartition(self) -> List[dict]:
        r = np.bincount(self.reels, minlength=8) / max(len(self.reels), 1)
        hz = np.bincount(self.hasard, minlength=8) / max(len(self.hasard), 1)
        return [{"total": k, "reels": int((self.reels == k).sum()), "part_reels": float(r[k]),
                 "part_hasard": float(hz[k])} for k in range(8)]

    @property
    def conclusion(self) -> str:
        if self.p_valeur >= 0.05:
            return ("Pas d'écart net : les vrais tirages ne sont pas plus corrélés avec les tirages précédents que "
                    "des grilles prises au hasard. Ce filtre ne change pas les chances de gagner.")
        sens = "plus" if self.z > 0 else "moins"
        return (f"Écart à surveiller : les vrais tirages sont un peu {sens} corrélés que le hasard (p = "
                f"{self.p_valeur:.3f}). Sur beaucoup de tests, un écart de ce genre arrive aussi par simple chance.")


def etude(h, autres: AutresTirages, regles: ReglesCorrel = ReglesCorrel(), nb_hasard: int = 20000,
          graine: int = 12345) -> EtudeCorrel:
    """Chaque vrai tirage EuroMillions (depuis le 2e) est comparé à ses tirages précédents (seules les sources
    qui existent à sa date) ; les mêmes comptes sont faits pour des grilles au hasard réparties sur les mêmes dates,
    étoiles tirées dans le nombre en vigueur à chaque date."""
    from .etude import tirer_etoiles
    rng = np.random.default_rng(graine)
    idx = list(range(1, len(h)))
    reels, hasard, gains, couv = [], [], [], []
    avec_ed = avec_loto = 0
    if idx:
        par = np.full(len(idx), nb_hasard // len(idx))
        par[: nb_hasard - par.sum()] += 1
        for i, k in zip(idx, par):
            s = sources_pour(h, autres, h.dates[i])
            avec_ed += s.ed is not None
            avec_loto += s.loto is not None
            cn, ce = couverture(s, regles)
            nums, ets = h.numeros(i), h.etoiles_de(i)
            reels.append(int(cn[nums].sum() + ce[ets].sum()))
            couv.append(float(cn[1:].mean()))
            if k:
                g = np.argsort(rng.random((int(k), 50)), axis=1)[:, :5] + 1
                e = tirer_etoiles(rng, np.full(int(k), int(h.nb_et[i])))
                hasard.append(cn[g].sum(1) + ce[e].sum(1))
                tir = np.zeros(51, dtype=bool)
                tir[nums] = True
                gains.append(tir[g].sum(1))
    reels = np.array(reels, dtype=int)
    hasard = np.concatenate(hasard).astype(int) if hasard else np.zeros(0, dtype=int)
    gains = np.concatenate(gains).astype(int) if gains else np.zeros(0, dtype=int)
    if len(reels) > 1 and len(hasard) > 1 and hasard.std() > 0:
        z = float((reels.mean() - hasard.mean()) / (hasard.std() / sqrt(len(reels))))
        p = float(erfc(abs(z) / sqrt(2)))
    else:
        z, p = 0.0, 1.0
    return EtudeCorrel(regles, len(reels), reels, hasard, gains, float(np.mean(couv)) if couv else 0.0,
                       h.dates[idx[0]] if idx else None, p, z, avec_ed, avec_loto)
