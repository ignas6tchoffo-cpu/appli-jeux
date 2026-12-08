"""Critères de la « Méthode optimum » (EuroDreams, 3 décembre 2026).

Deux familles de critères, toutes recalculées automatiquement à chaque nouveau tirage :

1. Délai de retour des groupes de 4, 3 et 2 numéros.
   Une grille de 6 numéros contient 15 groupes de 4, 20 groupes de 3 et 15 paires. Certains sont déjà sortis
   ensemble dans un tirage passé. Si la grille sortait le jour J, chacun de ces groupes « reviendrait » après un
   certain délai (jours entre sa dernière sortie et le jour J). La mesure d'une grille, pour une taille k, est le
   délai moyen de ses groupes de k déjà sortis. Une grille dont aucun groupe de k n'est jamais sorti n'a pas de
   délai : elle n'est pas concernée par ce critère (elle passe).

   La zone de comparaison vient des vrais tirages, avec une pondération : chaque vrai tirage est classé parmi les
   grilles possibles de son propre jour (même longueur d'historique que lui), puis ce classement est reporté au
   jour visé. Choix possibles : entre le plus court et le plus long ; moyenne avec un intervalle (pré-rempli
   avec la zone de 80 % des vrais tirages, ajustable) ; tranche la plus chargée (la plus courte plage qui contient
   la moitié des vrais tirages).

2. Limites par mois : dans un même mois de l'historique, nombre de tirages ayant exactement 3 (ou 2) numéros en
   commun avec la grille. On regarde le mois le plus chargé. Règle de départ : au plus 2 tirages à 3 numéros, au
   plus 5 tirages à 2 numéros dans un même mois.

Ces critères décrivent le passé. L'étude du 3 décembre 2026 a montré que les vrais tirages s'y placent comme des
grilles au hasard : ils servent à choisir une grille « dans la normale », pas à augmenter les chances.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from itertools import combinations

import numpy as np

TAILLES = (4, 3, 2)
COMBIS = {k: np.array(list(combinations(range(6), k)), dtype=np.int64) for k in TAILLES}
CENTILES = (10, 90)            # zone « moyenne avec intervalle » : 80 % des vrais tirages
PART_TRANCHE = 0.5             # tranche la plus chargée : la moitié des vrais tirages
LIMITES_MOIS = {3: 2, 2: 5}    # règle de départ : au plus 2 tirages à 3 numéros, 5 à 2 numéros par mois
MIN_TIRAGES = 30

CHOIX_DELAI = ["indifferent", "extremes", "moyenne", "tranche"]
NOMS_CHOIX_DELAI = {"indifferent": "Indifférent", "extremes": "Entre le plus court et le plus long",
                    "moyenne": "Autour de la moyenne (intervalle réglable)", "tranche": "Tranche la plus chargée"}


def nom_groupe(k: int) -> str:
    return {4: "groupes de 4 numéros", 3: "groupes de 3 numéros", 2: "paires de numéros"}[k]


def _cle(g: np.ndarray, k: int) -> np.ndarray:
    """Code unique de chaque groupe de k numéros (base 41) : (grilles, nombre de groupes)."""
    g = np.asarray(g, dtype=np.int64)
    c = COMBIS[k]
    out = np.zeros((len(g), len(c)), dtype=np.int64)
    for j in range(k):
        out = out * 41 + g[:, c[:, j]]
    return out


@dataclass
class DernieresSorties:
    """Pour chaque taille k : jour (ordinal) de la dernière sortie de chaque groupe, -1 si jamais sorti."""
    jours: dict = field(default_factory=dict)

    @classmethod
    def vide(cls) -> "DernieresSorties":
        return cls({k: np.full(41 ** k, -1, dtype=np.int64) for k in TAILLES})

    def ajouter(self, nums, jour: int):
        g = np.sort(np.asarray(nums, dtype=np.int64).reshape(1, 6), axis=1)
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


def sorties_avant(h, fin: int) -> DernieresSorties:
    s = DernieresSorties.vide()
    for i in range(fin):
        s.ajouter(h.nums[i], int(h.jours[i]))
    return s


def tranche_chargee(v: np.ndarray, part: float = PART_TRANCHE) -> tuple[int, int]:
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
    tranche: tuple[int, int]
    retours: dict              # statistiques des retours de groupes (délai entre deux sorties d'un même groupe)

    def plage(self, choix: str, intervalle: tuple[int, int] | None = None) -> tuple[int, int] | None:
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
    """Délais entre deux sorties successives d'un même groupe de k numéros, sur les tirages d'avant."""
    der: dict = {}
    gaps = []
    for i in range(fin):
        for c in _cle(h.nums[i:i + 1], k)[0]:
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
    u, inv = np.unique(mois, return_inverse=True)
    M = np.zeros((len(mois), len(u)), dtype=np.float32)
    M[np.arange(len(mois)), inv] = 1
    return ((nums_communs == k).astype(np.float32) @ M).max(axis=1).astype(np.int64)


_CACHE: dict = {}


NB_HASARD_DATE = 1500         # grilles au hasard pour classer chaque vrai tirage parmi les grilles de son jour
NB_HASARD_T = 20000           # grilles au hasard pour reporter le classement au tirage visé


def grilles_hasard(n: int, graine: int) -> np.ndarray:
    rng = np.random.default_rng(graine)
    return np.sort(np.argsort(rng.random((n, 40)), axis=1)[:, :6] + 1, axis=1).astype(np.int64)


def _rang(v: float, dist: np.ndarray) -> float:
    """Place de v parmi les valeurs `dist` (0 = plus petit, 1 = plus grand)."""
    return float((dist < v).mean() + 0.5 * (dist == v).mean())


def calculer_zones(h, T: date) -> ZonesOptimum:
    """Zones de comparaison pour un tirage visé à la date T (tirages publiés avant T seulement).

    Délais (pondération) : chaque vrai tirage d'avant T est classé parmi des grilles au hasard de SON jour (même
    historique que lui). On obtient sa place (0 à 1). Ces places sont reportées au jour T, en jours, à l'aide de
    grilles au hasard du jour T. Ainsi un tirage de 2024 (historique court) et une grille d'aujourd'hui (historique
    long) sont comparés à égalité."""
    fin = h.avant(T) if len(h) else 0
    cle = (id(h), len(h), fin, T)
    if cle in _CACHE:
        return _CACHE[cle]
    delais, mois = {}, {}
    if fin >= MIN_TIRAGES:
        jT = T.toordinal()
        s = DernieresSorties.vide()
        hz = grilles_hasard(NB_HASARD_DATE, 2468)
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
                    d = s.mesure(hz, k, j)
                    d = d[~np.isnan(d)]
                    if len(d):
                        places[k].append(_rang(v, d))
            s.ajouter(h.nums[i], int(h.jours[i]))
        gT = grilles_hasard(NB_HASARD_T, 1357)
        for k in TAILLES:
            p = np.array(places[k])
            dT = s.mesure(gT, k, jT)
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
                                  _retours(h, fin, k))
        # limites par mois : chaque vrai tirage comparé à tous les autres tirages d'avant T
        o = h.onehot[:fin].astype(np.int32)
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

    def resume(self, z: ZonesOptimum | None = None) -> list[str]:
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


def mesures(h, g: np.ndarray, T: date, nums_communs: np.ndarray | None = None) -> dict:
    """Valeurs des critères pour des grilles (tirages d'avant T) : {("delai", k): array, ("mois", k): array}."""
    fin = h.avant(T)
    s = sorties_avant(h, fin)
    out = {("delai", k): s.mesure(g, k, T.toordinal()) for k in TAILLES}
    if nums_communs is None:
        from .moteur import onehot
        nums_communs = (onehot(g).astype(np.float32) @ h.onehot[:fin].T.astype(np.float32)).astype(np.int16)
    mi = mois_index(h, fin)
    for k in LIMITES_MOIS:
        out[("mois", k)] = max_par_mois(np.asarray(nums_communs)[:, :fin], mi, k)
    return out


def masques(h, regles: ReglesOptimum, g: np.ndarray, T: date, morceau: int = 20000) -> dict:
    """Une entrée par critère activé : booléen = la grille respecte le critère."""
    out: dict = {}
    if regles is None or not regles.actives or not len(h) or not len(g):
        return out
    z = calculer_zones(h, T)
    plages = regles.plages(z)
    fin = h.avant(T)
    s = sorties_avant(h, fin)
    mi = mois_index(h, fin)
    from .moteur import onehot
    for k in plages:
        out[nom_critere_delai(k)] = np.ones(len(g), dtype=bool)
    lim = {k: v for k, v in regles.mois.items() if v is not None}
    for k in lim:
        out[nom_critere_mois(k)] = np.ones(len(g), dtype=bool)
    for d0 in range(0, len(g), morceau):
        sl = slice(d0, d0 + morceau)
        for k, (a, b) in plages.items():
            m = s.mesure(g[sl], k, T.toordinal())
            out[nom_critere_delai(k)][sl] = np.isnan(m) | ((m >= a) & (m <= b))
        if lim:
            nc = (onehot(g[sl]).astype(np.float32) @ h.onehot[:fin].T.astype(np.float32)).astype(np.int16)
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
    / 5 (2 numéros) tirages par mois (toujours)."""
    return ReglesOptimum({k: ("tranche", None) for k in z.delais}, dict(LIMITES_MOIS))
