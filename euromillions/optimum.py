"""Critères de la « Méthode optimum » (EuroMillions, 3 décembre 2026), sur le modèle de l'EuroDreams.

Deux familles de critères, toutes recalculées automatiquement à chaque nouveau tirage :

1. Délai de retour des groupes.
   - Groupes de 4, 3 et 2 numéros : une grille de 5 numéros contient 5 groupes de 4, 10 groupes de 3 et 10 paires.
   - Groupes de 5 éléments (numéros + étoiles, choix d'IG) : les 21 façons de prendre 5 des 7 éléments de la grille
     (5 numéros ; 4 numéros + 1 étoile ; 3 numéros + 2 étoiles).
   Certains groupes sont déjà sortis ensemble dans un tirage passé. Si la grille sortait le jour J, chacun de ces
   groupes « reviendrait » après un certain délai (jours entre sa dernière sortie et le jour J). La mesure d'une
   grille, pour une taille k, est le délai moyen de ses groupes de k déjà sortis. Une grille dont aucun groupe de k
   n'est jamais sorti n'a pas de délai : elle n'est pas concernée par ce critère (elle passe).

   La zone de comparaison vient des vrais tirages, avec une pondération : chaque vrai tirage est classé parmi les
   grilles possibles de son propre jour (même longueur d'historique que lui), puis ce classement est reporté au
   jour visé. Choix possibles : entre le plus court et le plus long ; autour de la moyenne (intervalle pré-rempli
   avec la zone de 80 % des vrais tirages, ajustable) ; tranche la plus chargée (la plus courte plage qui contient
   la moitié des vrais tirages).

2. Limites par mois : dans un même mois de l'historique, nombre de tirages ayant exactement 3 (ou 2) numéros en
   commun avec la grille. On regarde le mois le plus chargé. Règle de départ (étude du 3 décembre 2026, 7 tirages
   par mois en moyenne) : au plus 1 tirage à 3 numéros, au plus 4 tirages à 2 numéros dans un même mois.

Le rejet direct de la Méthode optimum EuroMillions est à 6 éléments communs ou plus (5+1, 4+2, 5+2), choix d'IG ;
il passe par les cases de rareté habituelles.

Ces critères décrivent le passé. L'étude du 3 décembre 2026 a montré que les vrais tirages s'y placent comme des
grilles au hasard : ils servent à choisir une grille « dans la normale », pas à augmenter les chances.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np

TAILLES = (5, 4, 3, 2)          # 5 = groupes de 5 éléments (numéros + étoiles) ; 4, 3, 2 = groupes de numéros
TAILLES_NUM = (4, 3, 2)
BASE = 51                       # codage des groupes de numéros (1 à 50)
BASE5 = 63                      # codage des groupes d'éléments : numéros 1 à 50, étoiles 51 à 62
COMBIS = {k: np.array(list(combinations(range(5), k)), dtype=np.int64) for k in TAILLES_NUM}
COMBIS5 = np.array(list(combinations(range(7), 5)), dtype=np.int64)       # 21 groupes de 5 éléments sur 7
CENTILES = (10, 90)             # zone « autour de la moyenne » : 80 % des vrais tirages
PART_TRANCHE = 0.5              # tranche la plus chargée : la moitié des vrais tirages
LIMITES_MOIS = {3: 1, 2: 4}     # au plus 1 tirage à 3 numéros, 4 à 2 numéros dans un même mois
REJETS_OPTIMUM = (7, 6)         # rejet direct à 6 éléments communs ou plus
MIN_TIRAGES = 30

CHOIX_DELAI = ["indifferent", "extremes", "moyenne", "tranche"]
NOMS_CHOIX_DELAI = {"indifferent": "Indifférent", "extremes": "Entre le plus court et le plus long",
                    "moyenne": "Autour de la moyenne (intervalle réglable)", "tranche": "Tranche la plus chargée"}


def nom_groupe(k: int) -> str:
    return {5: "groupes de 5 éléments (numéros + étoiles)", 4: "groupes de 4 numéros", 3: "groupes de 3 numéros",
            2: "paires de numéros"}[k]


def _cle(g: np.ndarray, k: int) -> np.ndarray:
    """Code unique de chaque groupe de k numéros : (grilles, nombre de groupes). g trié."""
    g = np.asarray(g, dtype=np.int64)
    c = COMBIS[k]
    out = np.zeros((len(g), len(c)), dtype=np.int64)
    for j in range(k):
        out = out * BASE + g[:, c[:, j]]
    return out


def elements7(g: np.ndarray, et: np.ndarray) -> np.ndarray:
    """(grilles, 7) : numéros triés puis étoiles + 50 triées (déjà dans l'ordre croissant)."""
    g = np.sort(np.asarray(g, dtype=np.int64).reshape(-1, 5), axis=1)
    e = np.sort(np.asarray(et, dtype=np.int64).reshape(-1, 2), axis=1) + 50
    return np.concatenate([g, e], axis=1)


def cle5(g: np.ndarray, et: np.ndarray) -> np.ndarray:
    """Code unique des 21 groupes de 5 éléments de chaque grille : (grilles, 21)."""
    el = elements7(g, et)
    out = np.zeros((len(el), len(COMBIS5)), dtype=np.int64)
    for j in range(5):
        out = out * BASE5 + el[:, COMBIS5[:, j]]
    return out


class DernieresSorties:
    """Jour (ordinal) de la dernière sortie de chaque groupe, -1 si jamais sorti.
    Groupes de numéros : tableaux complets. Groupes de 5 éléments : liste triée des groupes connus (cles5)."""

    def __init__(self, cles5_connues: Optional[np.ndarray] = None):
        self.jours = {k: np.full(BASE ** k, -1, dtype=np.int32) for k in TAILLES_NUM}
        self.cles5 = np.unique(cles5_connues) if cles5_connues is not None else np.zeros(0, dtype=np.int64)
        self.jours5 = np.full(len(self.cles5), -1, dtype=np.int32)

    def ajouter(self, nums, etoiles, jour: int):
        g = np.sort(np.asarray(nums, dtype=np.int64).reshape(1, 5), axis=1)
        for k in TAILLES_NUM:
            self.jours[k][_cle(g, k)[0]] = jour
        c = cle5(g, np.asarray(etoiles).reshape(1, 2))[0]
        pos = np.searchsorted(self.cles5, c)
        ok = (pos < len(self.cles5)) & (self.cles5[np.minimum(pos, len(self.cles5) - 1)] == c) if len(self.cles5) \
            else np.zeros(len(c), dtype=bool)
        self.jours5[pos[ok]] = jour

    def _jours5(self, g, et) -> np.ndarray:
        c = cle5(g, et)
        if not len(self.cles5):
            return np.full(c.shape, -1, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self.cles5, c), len(self.cles5) - 1)
        return np.where(self.cles5[pos] == c, self.jours5[pos], -1).astype(np.int64)

    def delais(self, g: np.ndarray, et: Optional[np.ndarray], k: int, jour: int) -> np.ndarray:
        """(grilles, groupes) : délai en jours depuis la dernière sortie, nan si le groupe n'est jamais sorti."""
        if k == 5:
            d = self._jours5(g, et)
        else:
            d = self.jours[k][_cle(np.sort(np.asarray(g, dtype=np.int64), axis=1), k)]
        return np.where(d >= 0, jour - d, np.nan).astype(float)

    def mesure(self, g: np.ndarray, et: Optional[np.ndarray], k: int, jour: int) -> np.ndarray:
        """Délai moyen des groupes de k déjà sortis (nan si aucun)."""
        d = self.delais(g, et, k, jour)
        n = (~np.isnan(d)).sum(axis=1)
        s = np.nansum(d, axis=1)
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


_CACHE_SORTIES: dict = {}


def sorties_avant(h, fin: int) -> DernieresSorties:
    """Dernières sorties des groupes sur les `fin` premiers tirages (gardées en mémoire : ne pas modifier)."""
    cle = (id(h), len(h), fin, h.dates[fin - 1] if fin else None)
    if cle not in _CACHE_SORTIES:
        if len(_CACHE_SORTIES) > 4:
            _CACHE_SORTIES.clear()
        _CACHE_SORTIES[cle] = _sorties_avant(h, fin)
    return _CACHE_SORTIES[cle]


def _sorties_avant(h, fin: int) -> DernieresSorties:
    s = DernieresSorties(cle5(h.nums[:fin], h.etoiles[:fin]).ravel() if fin else None)
    for i in range(fin):
        s.ajouter(h.nums[i], h.etoiles[i], int(h.jours[i]))
    return s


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
    for i in range(fin):
        cles = cle5(h.nums[i:i + 1], h.etoiles[i:i + 1])[0] if k == 5 else _cle(np.sort(h.nums[i:i + 1], axis=1), k)[0]
        for c in cles:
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
    tirages d'un même mois ayant exactement k numéros communs avec elle. Les tirages sont rangés par date : les
    tirages d'un même mois se suivent."""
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


def grilles_hasard(n: int, graine: int, nb_etoiles: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(graine)
    g = np.sort(np.argsort(rng.random((n, 50)), axis=1)[:, :5] + 1, axis=1).astype(np.int64)
    e = np.sort(np.argsort(rng.random((n, nb_etoiles)), axis=1)[:, :2] + 1, axis=1).astype(np.int64)
    return g, e


def _rang(v: float, dist: np.ndarray) -> float:
    """Place de v parmi les valeurs `dist` (0 = plus petit, 1 = plus grand)."""
    return float((dist < v).mean() + 0.5 * (dist == v).mean())


def calculer_zones(h, T: date) -> ZonesOptimum:
    """Zones de comparaison pour un tirage visé à la date T (tirages publiés avant T seulement).

    Délais (pondération) : chaque vrai tirage d'avant T est classé parmi des grilles au hasard de SON jour (même
    historique que lui, et étoiles tirées parmi celles en jeu ce jour-là). On obtient sa place (0 à 1). Ces places
    sont reportées au jour T, en jours, à l'aide de grilles au hasard du jour T."""
    fin = h.avant(T) if len(h) else 0
    cle = (id(h), len(h), fin, T)
    if cle in _CACHE:
        return _CACHE[cle]
    delais, mois = {}, {}
    if fin >= MIN_TIRAGES:
        jT = T.toordinal()
        s = DernieresSorties(cle5(h.nums[:fin], h.etoiles[:fin]).ravel())
        hz = {n: grilles_hasard(NB_HASARD_DATE, 2468 + n, n) for n in sorted({int(x) for x in h.nb_et[:fin]} | {12})}
        places = {k: [] for k in TAILLES}
        sans = {k: 0 for k in TAILLES}
        for i in range(fin):
            if i >= MIN_TIRAGES:
                j = int(h.jours[i])
                gz, ez = hz.get(int(h.nb_et[i]), hz[12])
                for k in TAILLES:
                    v = float(s.mesure(h.nums[i:i + 1], h.etoiles[i:i + 1], k, j)[0])
                    if np.isnan(v):
                        sans[k] += 1
                        continue
                    d = s.mesure(gz, ez, k, j)
                    d = d[~np.isnan(d)]
                    if len(d):
                        places[k].append(_rang(v, d))
            s.ajouter(h.nums[i], h.etoiles[i], int(h.jours[i]))
        gT, eT = grilles_hasard(NB_HASARD_T, 1357, int(h.nb_et[fin - 1]))
        for k in TAILLES:
            p = np.array(places[k])
            dT = s.mesure(gT, eT, k, jT)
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
        o = h.onehot[:fin].astype(np.float32)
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


def mesures(h, g: np.ndarray, et: np.ndarray, T: date, nums_communs: Optional[np.ndarray] = None) -> dict:
    """Valeurs des critères pour des grilles (tirages d'avant T) : {("delai", k): array, ("mois", k): array}."""
    fin = h.avant(T)
    s = sorties_avant(h, fin)
    out = {("delai", k): s.mesure(g, et, k, T.toordinal()) for k in TAILLES}
    if nums_communs is None:
        nums_communs = _communs(h, g, fin)
    mi = mois_index(h, fin)
    for k in LIMITES_MOIS:
        out[("mois", k)] = max_par_mois(np.asarray(nums_communs)[:, :fin], mi, k)
    return out


def _communs(h, g: np.ndarray, fin: int) -> np.ndarray:
    o = np.zeros((len(g), 51), dtype=np.float32)
    o[np.arange(len(g))[:, None], np.asarray(g, dtype=np.int64)] = 1
    return (o @ h.onehot_f[:fin].T).astype(np.int8)


def masques(h, regles: ReglesOptimum, g: np.ndarray, et: np.ndarray, T: date, morceau: int = 20000,
            tailles=None) -> dict:
    """Une entrée par critère activé : booléen = la grille respecte le critère.
    tailles : limiter aux délais de ces tailles (et aux limites par mois si « mois » y figure)."""
    out: dict = {}
    if regles is None or not regles.actives or not len(h) or not len(g):
        return out
    z = calculer_zones(h, T)
    plages = regles.plages(z)
    lim = {k: v for k, v in regles.mois.items() if v is not None}
    if tailles is not None:
        plages = {k: v for k, v in plages.items() if k in tailles}
        lim = lim if "mois" in tailles else {}
    fin = h.avant(T)
    s = sorties_avant(h, fin)
    mi = mois_index(h, fin)
    for k in plages:
        out[nom_critere_delai(k)] = np.ones(len(g), dtype=bool)
    for k in lim:
        out[nom_critere_mois(k)] = np.ones(len(g), dtype=bool)
    for d0 in range(0, len(g), morceau):
        sl = slice(d0, d0 + morceau)
        for k, (a, b) in plages.items():
            m = s.mesure(g[sl], et[sl] if et is not None else None, k, T.toordinal())
            out[nom_critere_delai(k)][sl] = np.isnan(m) | ((m >= a) & (m <= b))
        if lim:
            nc = _communs(h, g[sl], fin)
            for k, v in lim.items():
                out[nom_critere_mois(k)][sl] = max_par_mois(nc, mi, k) <= v
    return out


# --- groupes de 5 éléments pour le compteur exact (toutes les paires d'étoiles d'un coup) -----------------

def delai5_toutes_paires(s: DernieresSorties, h, fin: int, g: np.ndarray, nc: np.ndarray, paires: np.ndarray,
                         jour: int) -> np.ndarray:
    """Délai moyen des groupes de 5 éléments déjà sortis, pour chaque grille de numéros g et CHAQUE paire
    d'étoiles de `paires` : (grilles, paires), nan si aucun groupe. nc : numéros communs (grilles, tirages d'avant).
    Un groupe de 5 éléments partagé avec un tirage demande au moins 3 numéros communs : seuls ces tirages comptent
    (calcul vectorisé : une ligne par grille, tirage et groupe partagé)."""
    P = len(paires)
    paires = np.sort(np.asarray(paires, dtype=np.int64), axis=1)
    idx_paire = np.full((13, 13), -1, dtype=np.int64)
    idx_paire[paires[:, 0], paires[:, 1]] = np.arange(P)
    gi, di = np.nonzero(nc[:, :fin] >= 3)
    if not len(gi) or not len(s.cles5):
        return np.full((len(g), P), np.nan)
    gs = np.sort(np.asarray(g, dtype=np.int64), axis=1)
    hn = np.asarray(h.nums[:fin], dtype=np.int64)
    he = np.sort(np.asarray(h.etoiles[:fin], dtype=np.int64), axis=1)
    # numéros communs triés (complétés par 99)
    commun_m = (gs[gi][:, :, None] == hn[di][:, None, :]).any(axis=2)          # (lignes, 5) sur les numéros de g
    vals = np.where(commun_m, gs[gi], 99)
    vals.sort(axis=1)
    n_c = commun_m.sum(axis=1)
    e1, e2 = he[di, 0], he[di, 1]
    X, J, K = [], [], []

    def code(cols):
        c = np.zeros(len(cols[0]), dtype=np.int64)
        for v in cols:
            c = c * BASE5 + v
        return c
    for nb in (3, 4, 5):
        sel = n_c == nb
        if not sel.any():
            continue
        v = vals[sel][:, :nb]
        x = gi[sel]
        a, b = e1[sel], e2[sel]
        jp = idx_paire[a, b]
        for A in combinations(range(nb), 3):                    # 3 numéros + les 2 étoiles du tirage
            ok = jp >= 0
            X.append(x[ok]); J.append(jp[ok])
            K.append(code([v[ok, A[0]], v[ok, A[1]], v[ok, A[2]], 50 + a[ok], 50 + b[ok]]))
        if nb >= 4:
            for B in combinations(range(nb), 4):                # 4 numéros + 1 étoile du tirage
                for e in (a, b):
                    k = code([v[:, B[0]], v[:, B[1]], v[:, B[2]], v[:, B[3]], 50 + e])
                    for j in range(P):
                        ok = (paires[j, 0] == e) | (paires[j, 1] == e)
                        X.append(x[ok]); J.append(np.full(int(ok.sum()), j)); K.append(k[ok])
        if nb == 5:
            k = code([v[:, 0], v[:, 1], v[:, 2], v[:, 3], v[:, 4]])
            for j in range(P):                                  # les 5 numéros, quelle que soit la paire
                X.append(x); J.append(np.full(len(x), j)); K.append(k)
    X, J, K = np.concatenate(X), np.concatenate(J), np.concatenate(K)
    # un même groupe ne compte qu'une fois par grille et par paire
    lin = X * P + J
    o = np.lexsort((K, lin))
    lin, K = lin[o], K[o]
    garde = np.ones(len(lin), dtype=bool)
    garde[1:] = (lin[1:] != lin[:-1]) | (K[1:] != K[:-1])
    lin, K = lin[garde], K[garde]
    pos = np.minimum(np.searchsorted(s.cles5, K), len(s.cles5) - 1)
    trouve = (s.cles5[pos] == K) & (s.jours5[pos] >= 0)
    dl = np.where(trouve, jour - s.jours5[pos].astype(np.int64), 0).astype(float)
    somme = np.bincount(lin, weights=dl, minlength=len(g) * P)
    nb_ = np.bincount(lin, weights=trouve.astype(float), minlength=len(g) * P)
    return np.where(nb_ > 0, somme / np.maximum(nb_, 1), np.nan).reshape(len(g), P)


# --- réglages par défaut des boutons --------------------------------------------------------------

def regles_moyenne(z: ZonesOptimum, delais: bool = True) -> ReglesOptimum:
    """« Moyenne des tirages » : seulement les délais de retour, autour de la moyenne (intervalle de 80 %), si la
    case est cochée. Pas de limite par mois (elles appartiennent à la Méthode optimum)."""
    return ReglesOptimum({k: ("moyenne", (zd.bas, zd.haut)) for k, zd in z.delais.items()} if delais else {}, {})


def regles_optimum(z: ZonesOptimum) -> ReglesOptimum:
    """« Méthode optimum » : tranche la plus chargée pour chaque délai (choix modifiable), et au plus 1 (3 numéros)
    / 4 (2 numéros) tirages par mois."""
    return ReglesOptimum({k: ("tranche", None) for k in z.delais}, dict(LIMITES_MOIS))
