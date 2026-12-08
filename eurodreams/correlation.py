"""Corrélation d'une grille EuroDreams avec les tirages précédents (EuroDreams, EuroMillions, Loto).

Un élément de la grille est « corrélé » s'il est égal à un numéro d'une source, ou à ce numéro ± la tolérance.
Sources : à chaque date, le dernier tirage publié AVANT le jour du tirage EuroDreams (jamais un tirage du
même jour, qu'on ne peut pas connaître au moment de jouer) :
  - EuroDreams précédent : 6 numéros et N°Dream ;
  - EuroMillions précédent : 5 numéros et 2 étoiles ;
  - Loto précédent : tirage principal (5 numéros et numéro Chance), puis second tirage (5 numéros).
Priorité du Loto : si un numéro est déjà corrélé avec le tirage principal, le second tirage n'est pas regardé.
Les numéros de la grille (1 à 40) sont comparés aux numéros des sources ; le N°Dream (1 à 5) au N°Dream de
l'EuroDreams précédent, aux étoiles de l'EuroMillions et au numéro Chance du Loto.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .autres_jeux import AutresJeux, TirageEM, TirageLoto

# sources activables une à une
SOURCES = {
    "ed": "EuroDreams précédent (6 numéros et N°Dream)",
    "em": "EuroMillions précédent (5 numéros)",
    "et": "Étoiles de l'EuroMillions précédent",
    "lp": "Loto précédent : tirage principal",
    "ls": "Loto précédent : second tirage",
    "ch": "Numéro Chance du Loto précédent",
}


@dataclass(frozen=True)
class ReglesCorrel:
    sources: tuple[str, ...] = tuple(SOURCES)
    tolerance: int = 1
    priorite_loto: bool = True

    def resume(self) -> str:
        if not self.sources:
            return "aucune source"
        noms = {"ed": "EuroDreams", "em": "EuroMillions", "et": "étoiles", "lp": "Loto principal",
                "ls": "Loto second tirage", "ch": "numéro Chance"}
        return (", ".join(noms[s] for s in SOURCES if s in self.sources) + f" ; tolérance ±{self.tolerance}"
                + ("" if self.priorite_loto or not {"lp", "ls"} <= set(self.sources) else " ; sans priorité du Loto"))


@dataclass(frozen=True)
class TirageEDRef:
    date_tirage: date
    numeros: tuple[int, ...]
    dream: int


@dataclass(frozen=True)
class SourcesTirage:
    """Tirages précédents connus avant le tirage EuroDreams du jour `pour`."""
    pour: date
    ed: TirageEDRef | None
    loto: TirageLoto | None
    em: TirageEM | None

    def lignes(self) -> list[str]:
        out = []
        if self.ed:
            out.append(f"EuroDreams du {self.ed.date_tirage:%d/%m/%Y} : {' '.join(map(str, self.ed.numeros))} "
                       f"· N°Dream {self.ed.dream}")
        if self.em:
            out.append(f"EuroMillions du {self.em.date_tirage:%d/%m/%Y} : {' '.join(map(str, self.em.numeros))} "
                       f"· étoiles {' '.join(map(str, self.em.etoiles))}")
        if self.loto:
            out.append(f"Loto du {self.loto.date_tirage:%d/%m/%Y} : {' '.join(map(str, self.loto.numeros))} "
                       f"· Chance {self.loto.chance}"
                       + (f" · second tirage {' '.join(map(str, self.loto.second))}" if self.loto.second else ""))
        return out


def sources_pour(h, autres: AutresJeux, jour: date) -> SourcesTirage:
    """Derniers tirages des trois jeux strictement avant `jour`. `h` : historique EuroDreams."""
    ed = None
    for i in range(len(h) - 1, -1, -1):
        if h.dates[i] < jour:
            ed = TirageEDRef(h.dates[i], tuple(int(x) for x in h.numeros(i)), int(h.dreams[i]))
            break
    return SourcesTirage(jour, ed, autres.loto_avant(jour), autres.em_avant(jour))


@dataclass
class LienElement:
    element: str                      # « 27 » ou « N°Dream 5 »
    liens: list[str] = field(default_factory=list)

    @property
    def correle(self) -> bool:
        return bool(self.liens)


@dataclass
class DetailCorrel:
    elements: list[LienElement]       # 6 numéros puis le N°Dream
    sources: SourcesTirage
    regles: ReglesCorrel

    @property
    def nb_numeros(self) -> int:
        return sum(1 for e in self.elements[:-1] if e.correle)

    @property
    def dream_correle(self) -> bool:
        return self.elements[-1].correle

    @property
    def total(self) -> int:
        return self.nb_numeros + int(self.dream_correle)

    def texte(self) -> str:
        return " · ".join(f"{e.element} ↔ {' et '.join(e.liens)}" if e.liens else f"{e.element} : aucune"
                          for e in self.elements) + f" — {self.total} élément(s) corrélé(s) sur 7"


def _proches(x: int, valeurs, tol: int) -> list[int]:
    return [v for v in valeurs if abs(int(v) - x) <= tol]


def detailler(numeros, dream: int, s: SourcesTirage, regles: ReglesCorrel = ReglesCorrel()) -> DetailCorrel:
    """Pour chaque élément de la grille : corrélé ou non, avec quelle source et quel numéro."""
    tol, src = regles.tolerance, set(regles.sources)
    elements = []
    for x in sorted(int(n) for n in numeros):
        liens = []
        if "ed" in src and s.ed:
            liens += [f"{v} de l'EuroDreams du {s.ed.date_tirage:%d/%m}" for v in _proches(x, s.ed.numeros, tol)]
        if "em" in src and s.em:
            liens += [f"{v} de l'EuroMillions du {s.em.date_tirage:%d/%m}" for v in _proches(x, s.em.numeros, tol)]
        if s.loto:
            lp = [f"{v} du Loto du {s.loto.date_tirage:%d/%m}" for v in _proches(x, s.loto.numeros, tol)] \
                if "lp" in src else []
            ls = [f"{v} du second tirage du Loto du {s.loto.date_tirage:%d/%m}"
                  for v in _proches(x, s.loto.second, tol)] if "ls" in src else []
            liens += lp + ([] if (regles.priorite_loto and lp) else ls)
        elements.append(LienElement(str(x), liens))
    d = int(dream)
    liens = []
    if "ed" in src and s.ed and abs(s.ed.dream - d) <= tol:
        liens.append(f"N°Dream {s.ed.dream} de l'EuroDreams du {s.ed.date_tirage:%d/%m}")
    if "et" in src and s.em:
        liens += [f"étoile {v} de l'EuroMillions du {s.em.date_tirage:%d/%m}" for v in _proches(d, s.em.etoiles, tol)]
    if "ch" in src and s.loto and abs(s.loto.chance - d) <= tol:
        liens.append(f"numéro Chance {s.loto.chance} du Loto du {s.loto.date_tirage:%d/%m}")
    elements.append(LienElement(f"N°Dream {d}", liens))
    return DetailCorrel(elements, s, regles)


def couverture(s: SourcesTirage, regles: ReglesCorrel = ReglesCorrel()) -> tuple[np.ndarray, np.ndarray]:
    """Masques des numéros (indices 0..40) et des N°Dream (0..5) qui seraient corrélés.
    La priorité du Loto ne change que l'affichage : un numéro proche du second tirage est corrélé dans
    tous les cas (avec le principal ou, à défaut, avec le second)."""
    tol, src = regles.tolerance, set(regles.sources)
    cn = np.zeros(41 + 2 * tol + 60, dtype=bool)
    cd = np.zeros(6 + 2 * tol + 20, dtype=bool)

    def marque(arr, valeurs):
        for v in valeurs:
            arr[max(0, int(v) - tol):int(v) + tol + 1] = True

    if "ed" in src and s.ed:
        marque(cn, s.ed.numeros)
        marque(cd, [s.ed.dream])
    if "em" in src and s.em:
        marque(cn, s.em.numeros)
    if "et" in src and s.em:
        marque(cd, s.em.etoiles)
    if s.loto:
        if "lp" in src:
            marque(cn, s.loto.numeros)
        if "ls" in src:
            marque(cn, s.loto.second)
        if "ch" in src:
            marque(cd, [s.loto.chance])
    cn, cd = cn[:41].copy(), cd[:6].copy()
    cn[0] = cd[0] = False
    return cn, cd


def compter(g: np.ndarray, dr: np.ndarray, s: SourcesTirage, regles: ReglesCorrel = ReglesCorrel()):
    """Pour un lot de grilles : (numéros corrélés sur 6, N°Dream corrélé, total sur 7)."""
    cn, cd = couverture(s, regles)
    nb = cn[np.asarray(g, dtype=np.int64)].sum(axis=1)
    d = cd[np.asarray(dr, dtype=np.int64)]
    return nb, d, nb + d.astype(int)


# --- étude sur tout l'historique -------------------------------------------------------------

@dataclass
class EtudeCorrel:
    regles: ReglesCorrel
    nb_reels: int
    reels: np.ndarray               # total corrélé de chaque vrai tirage (sur 7)
    hasard: np.ndarray              # total corrélé de chaque grille au hasard
    gain_hasard: np.ndarray         # numéros communs de chaque grille au hasard avec le tirage du jour
    couverture_moy: float           # part moyenne des numéros 1-40 couverts par les sources
    premiere_date: date | None
    p_valeur: float
    z: float

    def repartition(self) -> list[dict]:
        r = np.bincount(self.reels, minlength=8) / max(len(self.reels), 1)
        hz = np.bincount(self.hasard, minlength=8) / max(len(self.hasard), 1)
        return [{"total": k, "reels": int((self.reels == k).sum()), "part_reels": float(r[k]),
                 "part_hasard": float(hz[k])} for k in range(8)]

    def gains_selon_total(self) -> list[dict]:
        """Grilles au hasard regroupées selon leur total corrélé : part qui gagne au moins le rang 6
        (2 bons numéros) et au moins le rang 5 (3 bons numéros) au tirage du jour."""
        out = []
        for k in range(8):
            m = self.hasard == k
            n = int(m.sum())
            if not n:
                continue
            out.append({"total": k, "grilles": n, "gain_2": float((self.gain_hasard[m] >= 2).mean()),
                        "gain_3": float((self.gain_hasard[m] >= 3).mean())})
        return out

    @property
    def taux_gain_global(self) -> float:
        return float((self.gain_hasard >= 2).mean()) if len(self.gain_hasard) else 0.0

    @property
    def conclusion(self) -> str:
        if self.p_valeur >= 0.05:
            return ("Pas d'écart net : les vrais tirages ne sont pas plus corrélés avec les tirages précédents que "
                    "des grilles prises au hasard. Ce filtre ne change pas les chances de gagner.")
        sens = "plus" if self.z > 0 else "moins"
        return (f"Écart à surveiller : les vrais tirages sont un peu {sens} corrélés que le hasard (p = "
                f"{self.p_valeur:.3f}). Sur beaucoup de tests, un écart de ce genre arrive aussi par simple chance.")


def etude(h, autres: AutresJeux, regles: ReglesCorrel = ReglesCorrel(), nb_hasard: int = 20000,
          graine: int = 12345, numeros_total: int = 40, dreams_total: int = 5) -> EtudeCorrel:
    """Chaque vrai tirage EuroDreams (depuis le 2e) est comparé à ses tirages précédents ; les mêmes
    comptes sont faits pour `nb_hasard` grilles au hasard réparties sur les mêmes dates."""
    from math import erfc, sqrt
    rng = np.random.default_rng(graine)
    idx = [i for i in range(1, len(h))
           if autres.loto_avant(h.dates[i]) is not None and autres.em_avant(h.dates[i]) is not None]
    reels, hasard, gains, couv = [], [], [], []
    if idx:
        par = np.full(len(idx), nb_hasard // len(idx))
        par[: nb_hasard - par.sum()] += 1
        for i, k in zip(idx, par):
            s = sources_pour(h, autres, h.dates[i])
            cn, cd = couverture(s, regles)
            nums = [int(x) for x in h.numeros(i)]
            reels.append(int(cn[nums].sum() + cd[int(h.dreams[i])]))
            couv.append(float(cn[1:].mean()))
            if k:
                g = np.argsort(rng.random((int(k), numeros_total)), axis=1)[:, :6] + 1
                d = rng.integers(1, dreams_total + 1, int(k))
                hasard.append(cn[g].sum(1) + cd[d])
                tir = np.zeros(numeros_total + 1, dtype=bool)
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
                       h.dates[idx[0]] if idx else None, p, z)
