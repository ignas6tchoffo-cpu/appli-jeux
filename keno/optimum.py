"""Méthode optimum adaptée au Keno (3 décembre 2026, demande d'IG).

Le Keno tire 16 numéros sur 56, une fois par jour ; on joue de 4 à 10 numéros. Comme pour les autres jeux, la
Méthode optimum ajoute :
  1. un rejet d'office des grilles qui ont déjà eu un très haut score sur un tirage passé (8, 9 ou 10 bons pour une
     grille de 10) : seuil calculé pour chaque nombre de numéros cochés ;
  2. l'élimination d'office des formes rares (4 numéros ou plus qui se suivent, 5 ou plus dans une même dizaine,
     4 ou plus avec la même finale pour une grille de 10) : seuils calculés pour chaque nombre de numéros cochés,
     au niveau où moins de 6 % des grilles au hasard ont la forme ;
  3. les délais de retour des groupes de 2, 3 et 4 numéros de la grille (jours écoulés depuis leur dernière sortie,
     en moyenne) : par défaut sur leur tranche la plus chargée, calculée sur des grilles prises dans les vrais
     tirages (comme la Moyenne des tirages) ;
  4. des limites par mois : nombre de tirages, dans le mois le plus chargé, où la grille a eu beaucoup de bons
     numéros (5 et plus, 6 et plus pour une grille de 10).
Tout est recalculé à chaque nouveau tirage. Aucun de ces réglages ne change les chances d'une grille : ils servent à
choisir une grille « dans la normale » et à limiter les pertes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from math import comb
from typing import Dict, Optional, Tuple

import numpy as np

from .moteur import Historique, numeros_de

TAILLES = (4, 3, 2)
CHOIX_DELAI = ["indifferent", "extremes", "moyenne", "tranche"]
NOMS_CHOIX_DELAI = {"indifferent": "Indifférent", "extremes": "Entre le plus court et le plus long",
                    "moyenne": "Autour de la moyenne (80 %, réglable)", "tranche": "Tranche la plus chargée"}
AIDE_DELAI = ("Pour chaque groupe de k numéros de la grille, on compte les jours depuis sa dernière sortie dans un "
              "tirage, puis on fait la moyenne. Les groupes jamais sortis ne comptent pas ; une grille dont aucun "
              "groupe n'est sorti passe. La zone vient de grilles prises dans les vrais tirages (comme la Moyenne "
              "des tirages), chacune mesurée avec les tirages d'avant elle.")
PART_RARE = 0.06            # une forme est « rare » quand moins de 6 % des grilles au hasard l'ont
FENETRE = 100               # zones mesurées sur les 100 derniers tirages : délais et mois le plus chargé grandissent
PAR_TIRAGE = 30             # avec la longueur de l'historique, on compare donc à des grilles d'un historique récent


def niveaux_mois(t: int) -> Tuple[int, int]:
    """Niveaux de bons numéros suivis par mois : le premier où l'on attend 8 tirages par mois ou moins, et le
    suivant (5 et 6 pour une grille de 10)."""
    for k in range(1, t + 1):
        p = sum(comb(t, j) * comb(56 - t, 16 - j) for j in range(k, t + 1)) / comb(56, 16)
        if 30 * p <= 8:
            return k, min(t, k + 1)
    return t, t


def rejet_min(t: int, nb_tirages: int) -> int:
    """Plus petit score rejeté d'office : celui qu'on n'attend pas plus de 0,2 fois sur tout l'historique
    (8 bons et plus pour une grille de 10 sur environ 400 tirages)."""
    for k in range(1, t + 1):
        p = sum(comb(t, j) * comb(56 - t, 16 - j) for j in range(k, t + 1)) / comb(56, 16)
        if nb_tirages * p <= 0.2:
            return k
    return t


def formes(g: np.ndarray) -> Dict[str, np.ndarray]:
    """Plus longue suite de numéros qui se suivent, plus grand groupe dans une même dizaine (1-9, ..., 50-56),
    plus grand groupe avec la même finale."""
    g = np.sort(np.asarray(g, dtype=np.int64).reshape(len(g), -1), axis=1)
    if not len(g):
        z = np.zeros(0, dtype=np.int64)
        return {"suite": z, "dizaine": z, "finale": z}
    d = np.diff(g, axis=1) == 1
    L = np.ones(len(g), dtype=np.int64)
    pl = np.ones(len(g), dtype=np.int64)
    for j in range(d.shape[1]):
        L = np.where(d[:, j], L + 1, 1)
        pl = np.maximum(pl, L)
    diz = g // 10
    md = np.stack([(diz == x).sum(1) for x in range(6)], axis=1).max(1)
    mu = np.stack([(g % 10 == x).sum(1) for x in range(10)], axis=1).max(1)
    return {"suite": pl, "dizaine": md, "finale": mu}


NOMS_FORMES = {"suite": "numéros qui se suivent", "dizaine": "numéros dans une même dizaine",
               "finale": "numéros avec la même finale"}
_SEUILS: Dict[int, Dict[str, int]] = {}


def seuils_formes(t: int) -> Dict[str, int]:
    """Pour une grille de t numéros : à partir de combien la forme est rare (moins de 6 % des grilles au hasard)."""
    if t not in _SEUILS:
        rng = np.random.default_rng(2026)
        g = np.argsort(rng.random((200_000, 56)), axis=1)[:, :t] + 1
        f = formes(g)
        out = {}
        for nom, v in f.items():
            k = 1
            while (v >= k).mean() > PART_RARE:
                k += 1
            out[nom] = k
        _SEUILS[t] = out
    return _SEUILS[t]


def texte_formes(t: int) -> str:
    s = seuils_formes(t)
    return ", ".join(f"{s[n]} {NOMS_FORMES[n]} ou plus" for n in ("suite", "dizaine", "finale"))


# --- dernières sorties des groupes -------------------------------------------------------------------

class Sorties:
    """Dernier tirage (indice) où chaque groupe de 2, 3 et 4 numéros est sorti ; -1 : jamais."""

    def __init__(self):
        self.der = {2: np.full((57,) * 2, -1, dtype=np.int16), 3: np.full((57,) * 3, -1, dtype=np.int16),
                    4: np.full((57,) * 4, -1, dtype=np.int16)}
        self.fin = 0

    def ajouter(self, nums, i: int):
        nums = np.sort(np.asarray(nums, dtype=np.int64))
        for k, arr in self.der.items():
            c = np.array(list(combinations(nums, k)), dtype=np.int64)
            arr[tuple(c.T)] = i
        self.fin = i + 1


_POS: Dict[Tuple[int, int], np.ndarray] = {}


def _positions(t: int, k: int) -> np.ndarray:
    if (t, k) not in _POS:
        _POS[(t, k)] = np.array(list(combinations(range(t), k)), dtype=np.int64)
    return _POS[(t, k)]


def delais(s: Sorties, jours: np.ndarray, g: np.ndarray, k: int, T: int) -> np.ndarray:
    """Délai moyen (jours) des groupes de k numéros de chaque grille déjà sortis ; nan si aucun."""
    g = np.sort(np.asarray(g, dtype=np.int64), axis=1)
    pos = _positions(g.shape[1], k)
    idx = s.der[k][tuple(g[:, pos].transpose(2, 0, 1))]                  # (n, C(t, k))
    vu = idx >= 0
    j = np.where(vu, T - jours[np.maximum(idx, 0)], 0).astype(float)
    nb = vu.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(nb > 0, j.sum(1) / np.maximum(nb, 1), np.nan)


_CACHE_SORTIES: dict = {}


def sorties_avant(h: Historique, fin: int) -> Sorties:
    cle = (id(h), len(h), fin)
    if cle not in _CACHE_SORTIES:
        if len(_CACHE_SORTIES) > 4:
            _CACHE_SORTIES.clear()
        s = Sorties()
        for i in range(fin):
            s.ajouter(numeros_de(int(h.masques[i])), i)
        _CACHE_SORTIES[cle] = s
    return _CACHE_SORTIES[cle]


def _jours(h: Historique) -> np.ndarray:
    return np.array([d.toordinal() for d in h.dates], dtype=np.int64)


def _mois(h: Historique) -> np.ndarray:
    return np.array([d.year * 12 + d.month for d in h.dates], dtype=np.int64)


def _onehot(g: np.ndarray) -> np.ndarray:
    oh = np.zeros((len(g), 57), dtype=np.float32)
    oh[np.arange(len(g))[:, None], np.asarray(g, dtype=np.int64)] = 1
    return oh


def onehot_tirages(h: Historique, fin: int) -> np.ndarray:
    oh = np.zeros((fin, 57), dtype=np.float32)
    for i in range(fin):
        oh[i, numeros_de(int(h.masques[i]))] = 1
    return oh


def max_par_mois(bons: np.ndarray, mois: np.ndarray, k: int) -> np.ndarray:
    """bons : (n, N) bons numéros par tirage ; nombre de tirages à k bons ou plus dans le mois le plus chargé."""
    if not bons.shape[1]:
        return np.zeros(len(bons), dtype=np.int64)
    m = bons >= k
    return np.stack([m[:, mois == mm].sum(1) for mm in np.unique(mois)], axis=1).max(1)


# --- zones calculées sur les vrais tirages ------------------------------------------------------------

def tranche_chargee(v: np.ndarray, part: float = 0.5) -> Tuple[int, int]:
    v = np.sort(np.asarray(v, dtype=float))
    n = len(v)
    m = max(1, int(np.ceil(part * n)))
    larg = v[m - 1:] - v[:n - m + 1]
    i = int(np.argmin(larg))
    return int(np.floor(v[i])), int(np.ceil(v[i + m - 1]))


@dataclass(frozen=True)
class ZoneDelai:
    nb: int
    moyenne: float
    plus_court: int
    plus_long: int
    bas: int
    haut: int
    tranche: Tuple[int, int]
    sans: float              # part des grilles dont aucun groupe n'était déjà sorti

    def plage(self, choix: str) -> Tuple[int, int]:
        if choix == "extremes":
            return self.plus_court, self.plus_long
        if choix == "tranche":
            return self.tranche
        return self.bas, self.haut


@dataclass(frozen=True)
class ZoneMois:
    niveau: int
    moyenne: float
    bas: int
    haut: int
    limite: int              # règle de départ : au plus (90e centile des vrais tirages)


@dataclass
class ZonesKeno:
    taille: int
    nb_tirages: int
    delais: Dict[int, ZoneDelai] = field(default_factory=dict)
    mois: Dict[int, ZoneMois] = field(default_factory=dict)
    rejet: int = 0


def _zone_delai(v: np.ndarray) -> Optional[ZoneDelai]:
    ok = v[~np.isnan(v)]
    if len(ok) < 30:
        return None
    a, b = np.percentile(ok, (10, 90))
    return ZoneDelai(len(ok), float(ok.mean()), int(np.floor(ok.min())), int(np.ceil(ok.max())), int(np.floor(a)),
                     int(np.ceil(b)), tranche_chargee(ok), float(np.isnan(v).mean()))


def calculer_zones(h: Historique, T: date, taille: int = 10, graine: int = 12345) -> ZonesKeno:
    """Grilles de `taille` numéros prises dans les 100 derniers vrais tirages d'avant T, chacune mesurée avec les
    tirages d'avant elle (comme une grille jouée ce jour-là)."""
    fin = h.avant(T)
    z = ZonesKeno(taille, fin, rejet=rejet_min(taille, fin))
    if fin < 2 * FENETRE:
        return z
    debut = fin - FENETRE
    rng = np.random.default_rng(graine)
    jours, mois = _jours(h), _mois(h)
    s = Sorties()
    oh = onehot_tirages(h, fin)
    niv = niveaux_mois(taille)
    d = {k: [] for k in TAILLES}
    mm = {k: [] for k in niv}
    for i in range(fin):
        nums = numeros_de(int(h.masques[i]))
        if i >= debut:
            g = np.sort(np.array([rng.choice(nums, taille, replace=False) for _ in range(PAR_TIRAGE)]), axis=1)
            for k in TAILLES:
                d[k].append(delais(s, jours, g, k, int(jours[i])))
            bons = (_onehot(g) @ oh[:i].T).astype(np.int64)
            for k in niv:
                mm[k].append(max_par_mois(bons, mois[:i], k))
        s.ajouter(nums, i)
    for k in TAILLES:
        zd = _zone_delai(np.concatenate(d[k]))
        if zd is not None:
            z.delais[k] = zd
    for k in niv:
        v = np.concatenate(mm[k])
        a, b = np.percentile(v, (10, 90))
        z.mois[k] = ZoneMois(k, float(v.mean()), int(np.floor(a)), int(np.ceil(b)), int(np.ceil(b)))
    return z


# --- règles -----------------------------------------------------------------------------------------

@dataclass
class ReglesOptimumKeno:
    formes: bool = False                                                   # élimine les formes rares
    delais: Dict[int, Tuple[str, Optional[Tuple[int, int]]]] = field(default_factory=dict)   # k -> (choix, plage)
    mois: Dict[int, Optional[int]] = field(default_factory=dict)          # niveau -> au plus (None : indifférent)

    @property
    def actives(self) -> bool:
        return self.formes or any(c != "indifferent" for c, _ in self.delais.values()) or \
            any(v is not None for v in self.mois.values())

    def resume(self, taille: int = 10) -> list:
        r = []
        if self.formes:
            r.append(f"formes rares éliminées ({texte_formes(taille)})")
        for k, (c, p) in sorted(self.delais.items(), reverse=True):
            if c != "indifferent" and p is not None:
                r.append(f"délai moyen de retour des groupes de {k} : de {p[0]} à {p[1]} jours")
        for k, v in sorted(self.mois.items()):
            if v is not None:
                r.append(f"au plus {v} tirage(s) à {k} bons ou plus dans un même mois")
        return r


def regles_optimum(z: ZonesKeno) -> ReglesOptimumKeno:
    """Réglages de départ : formes rares éliminées, délais sur la tranche la plus chargée, limites par mois."""
    return ReglesOptimumKeno(True, {k: ("tranche", zd.tranche) for k, zd in z.delais.items()},
                             {k: zm.limite for k, zm in z.mois.items()})


def nom_delai(k: int) -> str:
    return f"Optimum : délai moyen de retour des groupes de {k}"


def nom_mois(k: int) -> str:
    return f"Optimum : tirages à {k} bons ou plus dans un même mois"


NOM_FORMES = "Optimum : formes rares"


def mesures(h: Historique, g: np.ndarray, T: date) -> Dict[str, np.ndarray]:
    """Mesures d'optimum de chaque grille contre les tirages d'avant T."""
    g = np.sort(np.asarray(g, dtype=np.int64), axis=1)
    t = g.shape[1]
    fin = h.avant(T)
    out: Dict[str, np.ndarray] = {}
    f = formes(g)
    s_ = seuils_formes(t)
    out["formes"] = np.zeros(len(g), dtype=bool)
    for n, v in f.items():
        out["formes"] |= v >= s_[n]
        out[n] = v
    s = sorties_avant(h, fin)
    jours = _jours(h)
    T_ = T.toordinal()
    for k in TAILLES:
        out[("delai", k)] = delais(s, jours, g, k, T_)
    bons = (_onehot(g) @ onehot_tirages(h, fin).T).astype(np.int64)
    mois = _mois(h)[:fin]
    for k in niveaux_mois(t):
        out[("mois", k)] = max_par_mois(bons, mois, k)
    return out


def masques(h: Historique, r: ReglesOptimumKeno, g: np.ndarray, T: date) -> Dict[str, np.ndarray]:
    """Une entrée par règle active ; booléen = la grille respecte la règle."""
    out: Dict[str, np.ndarray] = {}
    if r is None or not r.actives or not len(g):
        return out
    m = mesures(h, g, T)
    if r.formes:
        out[NOM_FORMES] = ~m["formes"]
    for k, (c, p) in r.delais.items():
        if c != "indifferent" and p is not None:
            v = m[("delai", k)]
            out[nom_delai(k)] = np.isnan(v) | ((v >= p[0]) & (v <= p[1]))
    for k, v in r.mois.items():
        if v is not None and ("mois", k) in m:
            out[nom_mois(k)] = m[("mois", k)] <= v
    return out
