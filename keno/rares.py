"""Rétro-test « grilles rares contre grilles au hasard » (Loto, EuroMillions, EuroDreams).

Pour chaque tirage passé visé, on tire des grilles au hasard, puis on les classe par rareté avec uniquement les
tirages qui le précèdent :
  1. groupes de 5 éléments ou plus déjà sortis ensemble (tirages passés ayant 5 éléments communs ou plus) ;
  2. groupes de 4 éléments déjà sortis (tirages passés à exactement 4 éléments communs) ;
  3. triplets de numéros déjà sortis ensemble ;
  4. cumul des sorties des paires de numéros.
Les « rares » sont la part la plus rare, les « fréquentes » la part la plus fréquente, et « hasard » toutes les
grilles tirées. Chaque groupe est ensuite confronté au vrai tirage, avec les gains réellement versés ce jour-là.
Rien n'est écrit en dur : le jeu fournit ses tirages, son prix et sa table de gains.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import sqrt
from typing import Callable, Dict, List, Sequence

import numpy as np

GROUPES = ("Grilles rares", "Grilles au hasard", "Grilles fréquentes")


@dataclass
class Jeu:
    nom: str
    nums: np.ndarray                    # (N, k) numéros de chaque tirage
    spec: np.ndarray                    # (N, s) numéros spéciaux (Chance, étoiles, N°Dream)
    n_max: int                          # numéros de 1 à n_max
    s_max: int                          # spéciaux de 1 à s_max
    prix: float                         # prix d'une grille simple
    passe: np.ndarray                   # (N,) vrai si le tirage compte comme tirage passé
    cibles: np.ndarray                  # indices des tirages qui peuvent être visés (ordre croissant)
    table_gains: Callable[[int], np.ndarray]   # i -> (k + 1, s + 1) gain d'une grille simple au tirage i
    dates: Sequence = ()


@dataclass
class ResultatGroupe:
    nom: str
    grilles: int = 0
    mise: float = 0.0
    gain: float = 0.0
    gagnantes: int = 0
    bons: float = 0.0                   # somme des bons numéros
    plus_gros: float = 0.0
    par_tirage: List[float] = field(default_factory=list)     # gain moyen par grille, tirage par tirage

    @property
    def retour(self) -> float:
        return self.gain / self.mise if self.mise else 0.0

    @property
    def part_gagnantes(self) -> float:
        return self.gagnantes / self.grilles if self.grilles else 0.0

    @property
    def bons_moyens(self) -> float:
        return self.bons / self.grilles if self.grilles else 0.0


@dataclass
class Comparaison:
    jeu: str
    nb_tirages: int
    grilles_par_tirage: int
    part: float
    debut: object
    fin: object
    groupes: Dict[str, ResultatGroupe]

    def ecart_significatif(self, a: str = "Grilles rares", b: str = "Grilles au hasard") -> bool:
        """Vrai si l'écart de gain moyen par grille dépasse trois erreurs types (mesurées tirage par tirage)."""
        x, y = np.asarray(self.groupes[a].par_tirage), np.asarray(self.groupes[b].par_tirage)
        if len(x) < 2:
            return False
        d = x - y
        se = d.std(ddof=1) / sqrt(len(d))
        return bool(se > 0 and abs(d.mean()) > 3 * se)

    def ecart_gagnantes_significatif(self, a: str = "Grilles rares", b: str = "Grilles au hasard") -> bool:
        ga, gb = self.groupes[a], self.groupes[b]
        if not ga.grilles or not gb.grilles:
            return False
        p = (ga.gagnantes + gb.gagnantes) / (ga.grilles + gb.grilles)
        se = sqrt(max(p * (1 - p), 1e-12) * (1 / ga.grilles + 1 / gb.grilles))
        return abs(ga.part_gagnantes - gb.part_gagnantes) > 3 * se


def _onehot(v: np.ndarray, taille: int) -> np.ndarray:
    o = np.zeros((len(v), taille + 1), dtype=np.float32)
    if len(v):
        o[np.arange(len(v))[:, None], v] = 1
    return o


def _tirer(rng: np.random.Generator, n: int, k: int, maxi: int) -> np.ndarray:
    return np.sort(np.argsort(rng.random((n, maxi)), axis=1)[:, :k] + 1, axis=1)


def comparer(jeu: Jeu, nb_tirages: int, grilles_par_tirage: int = 2000, part: float = 0.10,
             graine: int = 12345) -> Comparaison:
    rng = np.random.default_rng(graine)
    cibles = np.asarray(jeu.cibles, dtype=np.int64)
    cibles = cibles[cibles > 0][-int(nb_tirages):] if nb_tirages else cibles[cibles > 0]
    k, s = jeu.nums.shape[1], jeu.spec.shape[1]
    oh, ohs = _onehot(jeu.nums.astype(np.int64), jeu.n_max), _onehot(jeu.spec.astype(np.int64), jeu.s_max)
    paires = np.zeros((jeu.n_max + 1, jeu.n_max + 1), dtype=np.int32)
    triplets = np.zeros((jeu.n_max + 1,) * 3, dtype=np.int32)
    idx_pai, idx_tri = list(combinations(range(k), 2)), list(combinations(range(k), 3))
    res = {g: ResultatGroupe(g) for g in GROUPES}
    m = max(1, int(round(grilles_par_tirage * part)))
    deja = 0                                            # tirages déjà ajoutés aux tables

    def ajouter(jusqu_a: int):
        nonlocal deja
        for j in range(deja, jusqu_a):
            if jeu.passe[j]:
                t = np.sort(jeu.nums[j].astype(np.int64))
                for a, b in idx_pai:
                    paires[t[a], t[b]] += 1
                for a, b, c in idx_tri:
                    triplets[t[a], t[b], t[c]] += 1
        deja = max(deja, jusqu_a)

    for i in cibles:
        ajouter(int(i))
        avant = np.nonzero(jeu.passe[:i])[0]
        g = _tirer(rng, grilles_par_tirage, k, jeu.n_max)
        gs = _tirer(rng, grilles_par_tirage, s, jeu.s_max)
        go, gso = _onehot(g, jeu.n_max), _onehot(gs, jeu.s_max)
        c = (go @ oh[avant].T + gso @ ohs[avant].T).astype(np.int16)
        n5, n4 = (c >= 5).sum(axis=1), (c == 4).sum(axis=1)
        tri = np.zeros(len(g), dtype=np.int64)
        for a, b, cc in idx_tri:
            tri += triplets[g[:, a], g[:, b], g[:, cc]] > 0
        pai = np.zeros(len(g), dtype=np.int64)
        for a, b in idx_pai:
            pai += paires[g[:, a], g[:, b]]
        ordre = np.lexsort((rng.random(len(g)), pai, tri, n4, n5))
        bons = go[:, jeu.nums[i].astype(np.int64)].sum(axis=1).astype(np.int64)
        bons_s = gso[:, jeu.spec[i].astype(np.int64)].sum(axis=1).astype(np.int64)
        gains = jeu.table_gains(int(i))[bons, bons_s]
        for nom, sel in (("Grilles rares", ordre[:m]), ("Grilles au hasard", ordre),
                         ("Grilles fréquentes", ordre[-m:])):
            r = res[nom]
            r.grilles += len(sel)
            r.mise += len(sel) * jeu.prix
            r.gain += float(gains[sel].sum())
            r.gagnantes += int((gains[sel] > 0).sum())
            r.bons += float(bons[sel].sum())
            r.plus_gros = max(r.plus_gros, float(gains[sel].max()) if len(sel) else 0.0)
            r.par_tirage.append(float(gains[sel].mean()) if len(sel) else 0.0)
    d = list(jeu.dates) if len(jeu.dates) else []
    return Comparaison(jeu.nom, len(cibles), grilles_par_tirage, part,
                       d[cibles[0]] if len(cibles) and d else None, d[cibles[-1]] if len(cibles) and d else None, res)


def conclusion(cmp: Comparaison) -> str:
    r, h = cmp.groupes["Grilles rares"], cmp.groupes["Grilles au hasard"]
    sig = cmp.ecart_significatif() or cmp.ecart_gagnantes_significatif()
    sens = "plus" if r.retour > h.retour else "moins"
    if not sig:
        return (f"Sur {cmp.nb_tirages} tirages, les grilles rares ont rendu {r.retour:.0%} de la mise contre "
                f"{h.retour:.0%} pour des grilles au hasard. L'écart reste dans ce que la chance seule produit : "
                "choisir des grilles rares ne gagne ni plus ni moins souvent. Chaque grille a la même chance de "
                "sortir ; ce qui compte pour limiter les pertes, c'est la mise et le rythme de jeu.")
    return (f"Sur {cmp.nb_tirages} tirages, les grilles rares ont rendu {sens} que les grilles au hasard "
            f"({r.retour:.0%} contre {h.retour:.0%}), un écart plus grand que ce que la chance seule produit "
            "d'habitude. Prudence : un seul gros lot suffit à faire basculer ce chiffre ; relancez avec une autre "
            "période ou une autre graine avant d'en tirer une règle.")
