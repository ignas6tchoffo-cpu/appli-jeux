"""Critères de la « Méthode optimum » (Loto, 3 décembre 2026), sur le modèle de l'EuroDreams et de l'EuroMillions.

Deux familles de critères, toutes recalculées automatiquement à chaque nouveau tirage :

1. Délai de retour des groupes de 4, 3 et 2 numéros (le Numéro Chance reste en dehors des groupes, choix d'IG).
   Une grille de 5 numéros contient 5 groupes de 4, 10 groupes de 3 et 10 paires. Certains sont déjà sortis
   ensemble dans un tirage passé. Si la grille sortait le jour J, chacun de ces groupes « reviendrait » après un
   certain délai (jours entre sa dernière sortie et le jour J). La mesure d'une grille, pour une taille k, est le
   délai moyen de ses groupes de k déjà sortis. Une grille dont aucun groupe de k n'est jamais sorti n'a pas de
   délai : elle n'est pas concernée par ce critère (elle passe).

   La zone de comparaison vient des vrais tirages, avec une pondération : chaque vrai tirage est classé parmi les
   grilles possibles de son propre jour (même longueur d'historique que lui), puis ce classement est reporté au
   jour visé. Choix possibles : entre le plus court et le plus long ; autour de la moyenne (intervalle pré-rempli
   avec la zone de 80 % des vrais tirages, ajustable) ; tranche la plus chargée (la plus courte plage qui contient
   la moitié des vrais tirages).

2. Limites par mois : dans un même mois de l'historique, nombre de tirages ayant exactement 3 (ou 2) numéros en
   commun avec la grille. On regarde le mois le plus chargé. Règle de départ (étude du 3 décembre 2026, 13 tirages
   par mois) : au plus 2 tirages à 3 numéros, au plus 5 tirages à 2 numéros dans un même mois.

Seuls les tirages principaux comptent ici (pas les 2nd tirages). Le rejet direct de la Méthode optimum Loto est à
5 éléments communs ou plus (4 numéros + Chance, ou 5 numéros), choix d'IG ; il passe par la méthode de rareté
habituelle (les 2nd tirages y comptent si la case est cochée).

Ces critères décrivent le passé. L'étude du 3 décembre 2026 a montré que les vrais tirages s'y placent comme des
grilles au hasard : ils servent à choisir une grille « dans la normale », pas à augmenter les chances.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from typing import List, Optional, Tuple

import numpy as np

TAILLES = (4, 3, 2)
BASE = 50                       # codage des groupes de numéros (1 à 49)
COMBIS = {k: np.array(list(combinations(range(5), k)), dtype=np.int64) for k in TAILLES}
CENTILES = (10, 90)             # zone « autour de la moyenne » : 80 % des vrais tirages
PART_TRANCHE = 0.5              # tranche la plus chargée : la moitié des vrais tirages
LIMITES_MOIS = {3: 2, 2: 5}     # au plus 2 tirages à 3 numéros, 5 à 2 numéros dans un même mois
MIN_TIRAGES = 30

CHOIX_DELAI = ["indifferent", "extremes", "moyenne", "tranche"]
NOMS_CHOIX_DELAI = {"indifferent": "Indifférent", "extremes": "Entre le plus court et le plus long",
                    "moyenne": "Autour de la moyenne (intervalle réglable)", "tranche": "Tranche la plus chargée"}


def nom_groupe(k: int) -> str:
    return {4: "groupes de 4 numéros", 3: "groupes de 3 numéros", 2: "paires de numéros"}[k]


def _cle(g: np.ndarray, k: int) -> np.ndarray:
    """Code unique de chaque groupe de k numéros : (grilles, nombre de groupes). g trié."""
    g = np.asarray(g, dtype=np.int64)
    c = COMBIS[k]
    out = np.zeros((len(g), len(c)), dtype=np.int64)
    for j in range(k):
        out = out * BASE + g[:, c[:, j]]
    return out


class DernieresSorties:
    """Jour (ordinal) de la dernière sortie de chaque groupe de numéros, -1 si jamais sorti."""

    def __init__(self):
        self.jours = {k: np.full(BASE ** k, -1, dtype=np.int32) for k in TAILLES}

    def ajouter(self, nums, jour: int):
        g = np.sort(np.asarray(nums, dtype=np.int64).reshape(1, 5), axis=1)
        for k in TAILLES:
            self.jours[k][_cle(g, k)[0]] = jour

    def delais(self, g: np.ndarray, k: int, jour: int) -> np.ndarray:
        """(grilles, groupes) : délai en jours depuis la dernière sortie, nan si le groupe n'est jamais sorti."""
        d = self.jours[k][_cle(np.sort(np.asarray(g, dtype=np.int64), axis=1), k)]
        return np.where(d >= 0, jour - d, np.nan).astype(float)

    def mesure(self, g: np.ndarray, k: int, jour: int) -> np.ndarray:
        """Délai moyen des groupes de k déjà sortis (nan si aucun)."""
        d = self.delais(g, k, jour)
        n = (~np.isnan(d)).sum(axis=1)
        s = np.nansum(d, axis=1)
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def principal(h):
    """Tirages principaux seulement (les lignes « 2nd tirage » éventuelles sont retirées)."""
    return h.sans_seconds() if hasattr(h, "sans_seconds") else h


_CACHE_SORTIES: dict = {}


def sorties_avant(h, fin: int) -> DernieresSorties:
    """Dernières sorties des groupes sur les `fin` premiers tirages (gardées en mémoire : ne pas modifier)."""
    cle = (id(h), len(h), fin, h.dates[fin - 1] if fin else None)
    if cle not in _CACHE_SORTIES:
        if len(_CACHE_SORTIES) > 4:
            _CACHE_SORTIES.clear()
        s = DernieresSorties()
        for i in range(fin):
            s.ajouter(h.nums[i], int(h.jours[i]))
        _CACHE_SORTIES[cle] = s
    return _CACHE_SORTIES[cle]


def tranche_chargee(v: np.ndarray, part: float = PART_TRANCHE) -> Tuple[int, int]:
    """La plus courte plage [a, b] qui contient au moins `part` des valeurs."""
    v = np.sort(np.asarray(v, dtype=float))
    n = len(v)
    m = max(1, int(np.ceil(part * n)))
    larg = v[m - 1:] - v[:n - m + 1]
    i = int(np.argmin(larg))
    return int(np.floor(v[i])), int(np.ceil(v[i + m - 1]))


@dataclass(frozen=True)
class ZoneDelai:
    k: int
    nb: int                    # vrais tirages comparés (ayant au moins un groupe déjà sorti)
    sans: int                  # vrais tirages sans aucun groupe de k déjà sorti
    moyenne: float
    plus_court: int
    plus_long: int
    bas: int                   # zone de 80 %
    haut: int
    tranche: Tuple[int, int]
    retours: dict              # délais entre deux sorties d'un même groupe
    part_sans: float = 0.0     # part des grilles au hasard sans aucun groupe de k déjà sorti (jour visé)

    def plage(self, choix: str, intervalle=None):
        if choix == "extremes":
            return self.plus_court, self.plus_long
        if choix == "moyenne":
            return tuple(intervalle) if intervalle else (self.bas, self.haut)
        if choix == "tranche":
            return self.tranche
        return None


@dataclass(frozen=True)
class ZoneMois:
    k: int
    moyenne: float
    bas: int
    haut: int
    repartition: dict          # mois le plus chargé : valeur -> part des vrais tirages


@dataclass
class ZonesOptimum:
    reference: date
    nb_tirages: int
    delais: dict               # k -> ZoneDelai
    mois: dict                 # k -> ZoneMois


def _retours(h, fin: int, k: int) -> dict:
    """Délais entre deux sorties successives d'un même groupe, sur les tirages d'avant."""
    der: dict = {}
    gaps = []
    cles = _cle(np.sort(np.asarray(h.nums[:fin], dtype=np.int64), axis=1), k) if fin else np.zeros((0, 0))
    for i in range(fin):
        for c in cles[i]:
            c = int(c)
            if c in der:
                gaps.append(int(h.jours[i]) - der[c])
            der[c] = int(h.jours[i])
    if not gaps:
        return {}
    g = np.array(gaps)
    return {"nb": len(g), "moyenne": float(g.mean()), "mediane": float(np.median(g)), "min": int(g.min()),
            "max": int(g.max()), "groupes": len(der)}


def mois_index(h, fin: int) -> np.ndarray:
    return np.array([d.year * 12 + d.month for d in h.dates[:fin]], dtype=np.int64)


def max_par_mois(nums_communs: np.ndarray, mois: np.ndarray, k: int) -> np.ndarray:
    """nums_communs : (grilles, tirages) numéros communs. Renvoie, pour chaque grille, le plus grand nombre de
    tirages d'un même mois ayant exactement k numéros communs avec elle."""
    if not nums_communs.shape[1]:
        return np.zeros(len(nums_communs), dtype=np.int64)
    mois = np.asarray(mois)
    if np.all(mois[1:] >= mois[:-1]):
        debuts = np.concatenate([[0], np.nonzero(np.diff(mois))[0] + 1])
        return np.add.reduceat((nums_communs == k), debuts, axis=1, dtype=np.int16).max(axis=1).astype(np.int64)
    u, inv = np.unique(mois, return_inverse=True)
    M = np.zeros((len(mois), len(u)), dtype=np.float32)
    M[np.arange(len(mois)), inv] = 1
    return ((nums_communs == k).astype(np.float32) @ M).max(axis=1).astype(np.int64)


_CACHE: dict = {}

NB_HASARD_DATE = 1500         # grilles au hasard pour classer chaque vrai tirage parmi les grilles de son jour
NB_HASARD_T = 20000           # grilles au hasard pour reporter le classement au tirage visé


def grilles_hasard(n: int, graine: int) -> np.ndarray:
    rng = np.random.default_rng(graine)
    return np.sort(np.argsort(rng.random((n, 49)), axis=1)[:, :5] + 1, axis=1).astype(np.int64)


def _rang(v: float, dist: np.ndarray) -> float:
    """Place de v parmi les valeurs `dist` (0 = plus petit, 1 = plus grand)."""
    return float((dist < v).mean() + 0.5 * (dist == v).mean())


def onehot_nums(h, fin: int) -> np.ndarray:
    """(tirages, 50) en virgule flottante : case n pour le numéro n."""
    o = np.zeros((fin, 50), dtype=np.float32)
    if fin:
        o[np.arange(fin)[:, None], np.asarray(h.nums[:fin], dtype=np.int64)] = 1
    return o


def calculer_zones(h, T: date) -> ZonesOptimum:
    """Zones de comparaison pour un tirage visé à la date T (tirages principaux publiés avant T seulement).

    Délais (pondération) : chaque vrai tirage d'avant T est classé parmi des grilles au hasard de SON jour (même
    historique que lui). On obtient sa place (0 à 1). Ces places sont reportées au jour T, en jours, à l'aide de
    grilles au hasard du jour T."""
    h = principal(h)
    fin = h.avant(T) if len(h) else 0
    cle = (id(h), len(h), fin, T, h.dates[fin - 1] if fin else None)
    if cle in _CACHE:
        return _CACHE[cle]
    delais, mois = {}, {}
    if fin >= MIN_TIRAGES:
        jT = T.toordinal()
        s = DernieresSorties()
        gz = grilles_hasard(NB_HASARD_DATE, 2468)
        places = {k: [] for k in TAILLES}
        sans = {k: 0 for k in TAILLES}
        for i in range(fin):
            if i >= MIN_TIRAGES:
                j = int(h.jours[i])
                for k in TAILLES:
                    v = float(s.mesure(h.nums[i:i + 1], k, j)[0])
                    if np.isnan(v):
                        sans[k] += 1
                        continue
                    d = s.mesure(gz, k, j)
                    d = d[~np.isnan(d)]
                    if len(d):
                        places[k].append(_rang(v, d))
            s.ajouter(h.nums[i], int(h.jours[i]))
        gT = grilles_hasard(NB_HASARD_T, 1357)
        for k in TAILLES:
            p = np.array(places[k])
            dT = s.mesure(gT, k, jT)
            part_sans = float(np.isnan(dT).mean())
            dT = dT[~np.isnan(dT)]
            if len(p) < 10 or not len(dT):
                continue

            def jours(q):
                return np.quantile(dT, np.clip(q, 0, 1))
            a, b = np.percentile(p, CENTILES)
            t0, t1 = tranche_chargee(p * 1e6)
            delais[k] = ZoneDelai(k, int(len(p)), int(sans[k]), float(jours(p).mean()),
                                  int(np.floor(jours(p.min()))), int(np.ceil(jours(p.max()))),
                                  int(np.floor(jours(a))), int(np.ceil(jours(b))),
                                  (int(np.floor(jours(t0 / 1e6))), int(np.ceil(jours(t1 / 1e6)))),
                                  _retours(h, fin, k), part_sans)
        # limites par mois : chaque vrai tirage comparé à tous les autres tirages d'avant T
        o = onehot_nums(h, fin)
        nc = o @ o.T
        np.fill_diagonal(nc, -1)
        mi = mois_index(h, fin)
        for k in LIMITES_MOIS:
            v = max_par_mois(nc, mi, k)
            a, b = np.percentile(v, CENTILES)
            vals, cnt = np.unique(v, return_counts=True)
            mois[k] = ZoneMois(k, float(v.mean()), int(np.floor(a)), int(np.ceil(b)),
                               {int(x): float(c / len(v)) for x, c in zip(vals, cnt)})
    z = ZonesOptimum(T, int(fin), delais, mois)
    if len(_CACHE) > 16:
        _CACHE.clear()
    _CACHE[cle] = z
    return z


# --- règles choisies -------------------------------------------------------------------------------

@dataclass
class ReglesOptimum:
    """Réglages choisis : pour chaque taille k, le choix du délai (et l'intervalle si « moyenne ») ; pour 3 et 2,
    la limite par mois (None = indifférent)."""
    delais: dict = field(default_factory=dict)          # k -> (choix, (de, à) ou None)
    mois: dict = field(default_factory=dict)            # k -> maximum ou None

    @property
    def actives(self) -> bool:
        return any(c != "indifferent" for c, _ in self.delais.values()) or any(
            v is not None for v in self.mois.values())

    def plages(self, z: ZonesOptimum) -> dict:
        out = {}
        for k, (choix, iv) in self.delais.items():
            if choix == "indifferent":
                continue
            if iv:                                   # plage déjà résolue (affichée à l'écran)
                out[k] = (int(iv[0]), int(iv[1]))
            elif k in z.delais:
                out[k] = z.delais[k].plage(choix, None)
        return out

    def resume(self, z: Optional[ZonesOptimum] = None) -> List[str]:
        r = []
        for k, (choix, iv) in sorted(self.delais.items(), reverse=True):
            if choix == "indifferent":
                continue
            p = iv or (z.delais[k].plage(choix, None) if z is not None and k in z.delais else None)
            r.append(f"délai moyen de retour des {nom_groupe(k)} : {NOMS_CHOIX_DELAI[choix].lower()}"
                     + (f" ({p[0]} à {p[1]} jours)" if p else ""))
        for k, v in sorted(self.mois.items(), reverse=True):
            if v is not None:
                r.append(f"au plus {v} tirage(s) à {k} numéros communs dans un même mois")
        return r


def nom_critere_delai(k: int) -> str:
    return f"Optimum : délai moyen de retour des {nom_groupe(k)}"


def nom_critere_mois(k: int) -> str:
    return f"Optimum : tirages à {k} numéros communs dans un même mois (le plus chargé)"


def _communs(h, g: np.ndarray, fin: int) -> np.ndarray:
    o = np.zeros((len(g), 50), dtype=np.float32)
    o[np.arange(len(g))[:, None], np.asarray(g, dtype=np.int64)] = 1
    return (o @ onehot_nums(h, fin).T).astype(np.int8)


def mesures(h, g: np.ndarray, T: date) -> dict:
    """Valeurs des critères pour des grilles (tirages principaux d'avant T) :
    {("delai", k): array, ("mois", k): array}."""
    h = principal(h)
    fin = h.avant(T)
    s = sorties_avant(h, fin)
    g = np.asarray(g, dtype=np.int64)[:, :5]
    out = {("delai", k): s.mesure(g, k, T.toordinal()) for k in TAILLES}
    nc = _communs(h, g, fin)
    mi = mois_index(h, fin)
    for k in LIMITES_MOIS:
        out[("mois", k)] = max_par_mois(nc, mi, k)
    return out


def masques(h, regles: ReglesOptimum, g: np.ndarray, T: date, morceau: int = 20000, tailles=None) -> dict:
    """Une entrée par critère activé : booléen = la grille (5 numéros) respecte le critère.
    tailles : limiter aux délais de ces tailles (et aux limites par mois si « mois » y figure)."""
    out: dict = {}
    if regles is None or not regles.actives or not len(h) or not len(g):
        return out
    h = principal(h)
    g = np.asarray(g, dtype=np.int64)[:, :5]
    z = calculer_zones(h, T)
    plages = regles.plages(z)
    lim = {k: v for k, v in regles.mois.items() if v is not None}
    if tailles is not None:
        plages = {k: v for k, v in plages.items() if k in tailles}
        lim = lim if "mois" in tailles else {}
    fin = h.avant(T)
    s = sorties_avant(h, fin)
    mi = mois_index(h, fin)
    oh = onehot_nums(h, fin) if lim else None
    for k in plages:
        out[nom_critere_delai(k)] = np.ones(len(g), dtype=bool)
    for k in lim:
        out[nom_critere_mois(k)] = np.ones(len(g), dtype=bool)
    for d0 in range(0, len(g), morceau):
        sl = slice(d0, d0 + morceau)
        for k, (a, b) in plages.items():
            m = s.mesure(g[sl], k, T.toordinal())
            out[nom_critere_delai(k)][sl] = np.isnan(m) | ((m >= a) & (m <= b))
        if lim:
            o = np.zeros((len(g[sl]), 50), dtype=np.float32)
            o[np.arange(len(g[sl]))[:, None], g[sl]] = 1
            nc = (o @ oh.T).astype(np.int8)
            for k, v in lim.items():
                out[nom_critere_mois(k)][sl] = max_par_mois(nc, mi, k) <= v
    return out


# --- réglages par défaut des boutons --------------------------------------------------------------

def regles_moyenne(z: ZonesOptimum, delais: bool = True) -> ReglesOptimum:
    """« Moyenne des tirages » : seulement les délais de retour, autour de la moyenne (intervalle de 80 %), si la
    case est cochée. Pas de limite par mois (elles appartiennent à la Méthode optimum)."""
    return ReglesOptimum({k: ("moyenne", (zd.bas, zd.haut)) for k, zd in z.delais.items()} if delais else {}, {})


def regles_optimum(z: ZonesOptimum) -> ReglesOptimum:
    """« Méthode optimum » : tranche la plus chargée pour chaque délai (choix modifiable), et au plus 2 (3 numéros)
    / 5 (2 numéros) tirages par mois."""
    return ReglesOptimum({k: ("tranche", None) for k in z.delais}, dict(LIMITES_MOIS))
