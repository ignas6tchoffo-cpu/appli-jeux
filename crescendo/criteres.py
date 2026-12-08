"""Critères du Crescendo : mesures d'une grille, zones des vrais tirages, choix de l'utilisateur.

Trois familles de mesures, calculées pour un tirage visé (indice t = nombre de tirages connus avant lui) :
  - la forme de la grille (pairs, petits numéros, somme, numéros qui se suivent, multiples de 5, finales...) ;
  - la comparaison avec les tirages passés (bons numéros qu'elle aurait eus, meilleur score, limites par mois,
    nombre de tirages depuis sa dernière fois à 9, 8, 7 ou 6 bons, délais de retour de ses groupes de 3, 4, 5) ;
  - des « motifs » (9 ou 8 numéros d'un tirage passé, suites de 4/5/6, 2 paires ou 2 triplets qui se suivent,
    4 multiples de 5...) avec le choix Indifférent / Éliminer / Imposer / Garder avec délai.
Chaque vrai tirage est mesuré exactement comme une grille jouée à sa date : les zones (moyenne, 80 %, plus court
et plus long, tranche la plus chargée) en sortent. Aucune valeur n'est écrite en dur.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import asdict, dataclass, field
from math import comb
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config as CF
from .moteur import Historique, masques, popcount

FENETRE_MOIS = 31          # environ 1 mois = 4 à 5 samedis de 7 tirages
RECENTS = 100              # zones des mesures qui dépendent de la longueur de l'historique : 100 derniers tirages
MIN_TIRAGES = 40           # en dessous, pas assez de tirages pour mesurer un vrai tirage


@dataclass(frozen=True)
class Mesure:
    cle: str
    libelle: str
    famille: str            # forme, consecutifs, cinq, passe, delais, mois
    entier: bool = True
    unite: str = ""
    aide: str = ""
    recents: bool = False   # zone calculée sur les 100 derniers vrais tirages


MESURES: List[Mesure] = [
    Mesure("pairs", "Numéros pairs", "forme", aide="Combien de numéros pairs sur 10."),
    Mesure("bas", "Petits numéros (1 à 12)", "forme", aide="Combien de numéros entre 1 et 12."),
    Mesure("somme", "Somme des 10 numéros", "forme", aide="Total des 10 numéros (de 55 à 205)."),
    Mesure("diz", "Maximum dans une dizaine", "forme",
           aide="Le plus grand nombre de numéros dans une même dizaine (1-9, 10-19, 20-25)."),
    Mesure("consec", "Paires de numéros qui se suivent", "consecutifs",
           aide="Exemple : 4-5-6 compte pour 2 paires (4-5 et 5-6)."),
    Mesure("suite", "Plus longue suite", "consecutifs", aide="La plus longue série de numéros qui se suivent."),
    Mesure("blocs2", "Paires isolées qui se suivent", "consecutifs",
           aide="Nombre de séries d'exactement 2 numéros qui se suivent (ex. 7-8 seul)."),
    Mesure("blocs3", "Suites de 3 ou plus", "consecutifs", aide="Nombre de séries d'au moins 3 numéros qui se suivent."),
    Mesure("mult5", "Multiples de 5", "cinq", aide="Combien de numéros parmi 5, 10, 15, 20, 25."),
    Mesure("fin3", "Finales présentes 3 fois", "cinq",
           aide="Nombre de finales répétées 3 fois (ex. 3, 13 et 23). Seules les finales 1 à 5 le peuvent."),
    Mesure("finrep", "Finales en double ou plus", "cinq", aide="Nombre de finales présentes au moins 2 fois."),
    Mesure("n5", "Tirages passés à 5 bons (pour 100 tirages)", "passe", entier=False,
           aide="Sur 100 tirages passés, combien auraient donné 5 bons à cette grille."),
    Mesure("n6", "Tirages passés à 6 bons (pour 100 tirages)", "passe", entier=False),
    Mesure("n7", "Tirages passés à 7 bons (pour 100 tirages)", "passe", entier=False),
    Mesure("n8", "Tirages passés à 8 bons (pour 100 tirages)", "passe", entier=False),
    Mesure("pai", "Paires déjà sorties ensemble (moyenne par tirage)", "passe", entier=False,
           aide="Combien de paires de la grille sortent ensemble à chaque tirage, en moyenne. Haut = grille « fréquente », "
                "bas = grille « rare »."),
    Mesure("max", "Meilleur score sur les tirages passés", "passe", recents=True,
           aide="Le plus grand nombre de bons numéros que la grille aurait eu sur un tirage passé."),
    Mesure("m6", "Tirages à 6 bons ou plus sur le dernier mois", "mois", recents=True,
           aide="Sur les 31 derniers tirages (environ 1 mois)."),
    Mesure("m7", "Tirages à 7 bons ou plus sur le dernier mois", "mois", recents=True),
    Mesure("d9", "Tirages depuis sa dernière fois à 9 bons", "delais", unite="tirages", recents=True,
           aide="Combien de tirages depuis le dernier tirage où la grille aurait eu 9 bons ou plus (vide si jamais)."),
    Mesure("d8", "Tirages depuis sa dernière fois à 8 bons", "delais", unite="tirages", recents=True),
    Mesure("d7", "Tirages depuis sa dernière fois à 7 bons", "delais", unite="tirages", recents=True),
    Mesure("d6", "Tirages depuis sa dernière fois à 6 bons", "delais", unite="tirages", recents=True),
    Mesure("g3", "Délai moyen des groupes de 3", "delais", entier=False, unite="tirages", recents=True,
           aide="Pour chaque groupe de 3 numéros de la grille : tirages depuis sa dernière sortie ensemble. Moyenne."),
    Mesure("g4", "Délai moyen des groupes de 4", "delais", entier=False, unite="tirages", recents=True),
    Mesure("g5", "Délai moyen des groupes de 5 déjà sortis", "delais", entier=False, unite="tirages", recents=True,
           aide="Seuls les groupes de 5 déjà sortis comptent (environ 85 % le sont)."),
]
PAR_CLE = {m.cle: m for m in MESURES}
FAMILLES = {
    "forme": "Forme de la grille",
    "consecutifs": "Numéros qui se suivent",
    "cinq": "Multiples de 5 et finales",
    "passe": "Comparaison avec les tirages passés",
    "mois": "Limites par mois",
    "delais": "Délais (9, 8, 7, 6 bons et groupes de 3, 4, 5)",
}
HISTORIQUES = {"n5", "n6", "n7", "n8", "pai", "max", "m6", "m7", "d9", "d8", "d7", "d6", "g3", "g4", "g5"}


@dataclass(frozen=True)
class Motif:
    cle: str
    libelle: str
    aide: str
    test: Callable


MOTIFS: List[Motif] = [
    Motif("rep9", "9 numéros d'un même tirage passé (ou 10)", "La grille aurait déjà eu 9 bons ou plus sur un tirage.",
          lambda F: F["max"] >= 9),
    Motif("rep8", "8 numéros d'un même tirage passé (au mieux)", "Son meilleur score passé est exactement 8.",
          lambda F: F["max"] == 8),
    Motif("suite4", "Une suite de 4 ou plus", "", lambda F: F["suite"] >= 4),
    Motif("suite5", "Une suite de 5 ou plus", "", lambda F: F["suite"] >= 5),
    Motif("suite6", "Une suite de 6 ou plus", "", lambda F: F["suite"] >= 6),
    Motif("p2", "2 paires isolées qui se suivent", "Ex. 3-4 et 17-18.", lambda F: F["blocs2"] >= 2),
    Motif("t3", "Un triplet qui se suit (3 ou plus)", "Ex. 11-12-13.", lambda F: F["blocs3"] >= 1),
    Motif("t33", "2 suites de 3 ou plus", "Ex. 2-3-4 et 20-21-22.", lambda F: F["blocs3"] >= 2),
    Motif("m54", "4 multiples de 5 ou plus", "", lambda F: F["mult5"] >= 4),
    Motif("m50", "Aucun multiple de 5", "", lambda F: F["mult5"] == 0),
    Motif("fin3", "3 numéros avec la même finale", "Ex. 4, 14, 24.", lambda F: F["fin3"] >= 1),
    Motif("diz7", "7 numéros ou plus dans une même dizaine", "", lambda F: F["diz"] >= 7),
]
MOTIF_PAR_CLE = {m.cle: m for m in MOTIFS}


# --- mesures -------------------------------------------------------------------------------------------------

def formes(nums: np.ndarray) -> Dict[str, np.ndarray]:
    nums = np.asarray(nums, dtype=np.int64)
    n = len(nums)
    F: Dict[str, np.ndarray] = {}
    F["pairs"] = (nums % 2 == 0).sum(1)
    F["bas"] = (nums <= 12).sum(1)
    F["somme"] = nums.sum(1)
    F["diz"] = np.stack([(nums <= 9).sum(1), ((nums >= 10) & (nums <= 19)).sum(1), (nums >= 20).sum(1)], 1).max(1)
    dif = np.diff(nums, axis=1) == 1
    F["consec"] = dif.sum(1)
    run = np.ones(n, dtype=np.int64)
    cur = np.ones(n, dtype=np.int64)
    blocs2 = np.zeros(n, dtype=np.int64)
    blocs3 = np.zeros(n, dtype=np.int64)
    for j in range(9):
        fin_bloc = ~dif[:, j]
        blocs2 += fin_bloc & (cur == 2)
        blocs3 += fin_bloc & (cur >= 3)
        cur = np.where(dif[:, j], cur + 1, 1)
        run = np.maximum(run, cur)
    blocs2 += cur == 2
    blocs3 += cur >= 3
    F["suite"], F["blocs2"], F["blocs3"] = run, blocs2, blocs3
    F["mult5"] = (nums % 5 == 0).sum(1)
    fin = np.stack([(nums % 10 == d).sum(1) for d in range(10)], 1)
    F["fin3"] = (fin >= 3).sum(1)
    F["finrep"] = (fin >= 2).sum(1)
    return F


# tables d'indices des groupes de 3, 4 et 5 numéros
_LUT: Dict[int, np.ndarray] = {}
_SOUS: Dict[int, np.ndarray] = {}


def _lut(k: int) -> np.ndarray:
    if k not in _LUT:
        lut = np.full((26,) * k, -1, dtype=np.int32)
        for i, c in enumerate(itertools.combinations(range(1, 26), k)):
            lut[c] = i
        _LUT[k] = lut
        _SOUS[k] = np.array(list(itertools.combinations(range(10), k)))
    return _LUT[k]


def groupes(nums: np.ndarray, k: int) -> np.ndarray:
    lut = _lut(k)
    sp = _SOUS[k]
    nums = np.asarray(nums, dtype=np.int64)
    return lut[tuple(nums[:, sp[:, j]] for j in range(k))]


def derniers_vus(h: Historique, t: int) -> Dict[int, np.ndarray]:
    """Pour chaque groupe de 3, 4, 5 numéros : indice du dernier tirage (avant t) où il est sorti, -1 si jamais."""
    out = {}
    for k in (3, 4, 5):
        a = np.full(comb(25, k), -1, dtype=np.int64)
        if t:
            ids = groupes(h.nums[:t], k)              # t x C(10,k)
            for i in range(t):
                a[ids[i]] = i
        out[k] = a
    return out


def mesures_passe(nums: np.ndarray, h: Historique, t: int, vus: Optional[Dict[int, np.ndarray]] = None,
                  cles: Optional[set] = None) -> Dict[str, np.ndarray]:
    """Mesures liées aux tirages passés (indices 0..t-1), pour n grilles."""
    nums = np.asarray(nums, dtype=np.int64)
    n = len(nums)
    cles = HISTORIQUES if cles is None else (set(cles) & HISTORIQUES)
    F: Dict[str, np.ndarray] = {}
    if not cles:
        return F
    if t == 0:
        for c in cles:
            F[c] = np.full(n, np.nan) if c[0] in "dg" else np.zeros(n)
        return F
    gm = masques(nums)
    besoin_com = cles & {"n5", "n6", "n7", "n8", "pai", "max", "m6", "m7", "d9", "d8", "d7", "d6"}
    if besoin_com:
        acc = {c: np.zeros(n) for c in besoin_com}
        dern = {k: np.full(n, -1, dtype=np.int64) for k in (6, 7, 8, 9)}
        mx = np.zeros(n, dtype=np.int64)
        pas = max(1, 4_000_000 // max(n, 1))
        for s in range(0, t, pas):
            e = min(t, s + pas)
            com = popcount(gm[:, None] & h.masques[None, s:e]).astype(np.int64)     # n x (e-s)
            for k in (5, 6, 7, 8):
                if f"n{k}" in acc:
                    acc[f"n{k}"] += (com == k).sum(1)
            if "pai" in acc:
                acc["pai"] += (com * (com - 1) // 2).sum(1)
            mx = np.maximum(mx, com.max(1))
            for k in (6, 7, 8, 9):
                ok = com >= k
                a = ok.any(1)
                last = (e - s - 1) - np.argmax(ok[:, ::-1], axis=1) + s
                dern[k] = np.where(a, last, dern[k])
        for k in (5, 6, 7, 8):
            if f"n{k}" in cles:
                F[f"n{k}"] = acc[f"n{k}"] / t * 100
        if "pai" in cles:
            F["pai"] = acc["pai"] / t
        if "max" in cles:
            F["max"] = mx
        for k in (6, 7, 8, 9):
            if f"d{k}" in cles:
                F[f"d{k}"] = np.where(dern[k] >= 0, t - dern[k], np.nan)
        if cles & {"m6", "m7"}:
            d0 = max(0, t - FENETRE_MOIS)
            com = popcount(gm[:, None] & h.masques[None, d0:t]).astype(np.int64)
            F["m6"] = (com >= 6).sum(1)
            F["m7"] = (com >= 7).sum(1)
    gk = [k for k in (3, 4, 5) if f"g{k}" in cles]
    if gk:
        vus = vus or derniers_vus(h, t)
        for k in gk:
            ls = vus[k][groupes(nums, k)]
            vu = ls >= 0
            nb = vu.sum(1)
            F[f"g{k}"] = np.where(nb > 0, np.where(vu, t - ls, 0).sum(1) / np.maximum(nb, 1), np.nan)
    return {c: v for c, v in F.items() if c in cles}


def mesurer(nums: np.ndarray, h: Historique, t: int, cles: Optional[set] = None,
            vus: Optional[Dict[int, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    F = formes(nums)
    F.update(mesures_passe(nums, h, t, vus, cles))
    return F


# --- valeurs des vrais tirages -------------------------------------------------------------------------------

@dataclass
class ValeursReelles:
    t: int                                  # tirages pris en compte (0..t-1)
    valeurs: Dict[str, List[float]]         # mesure -> valeurs des vrais tirages (indices debut..t-1)
    debut: int
    motifs_idx: Dict[str, List[int]]        # motif -> indices des vrais tirages qui l'ont


def valeurs_reelles(h: Historique, t: Optional[int] = None) -> ValeursReelles:
    """Chaque vrai tirage j est mesuré par rapport aux tirages d'avant lui (0..j-1), comme une grille jouée à sa date."""
    t = len(h) if t is None else t
    vals: Dict[str, List[float]] = {m.cle: [] for m in MESURES}
    motifs_idx: Dict[str, List[int]] = {m.cle: [] for m in MOTIFS}
    vus = {k: np.full(comb(25, k), -1, dtype=np.int64) for k in (3, 4, 5)}
    ids = {k: groupes(h.nums[:t], k) for k in (3, 4, 5)} if t else {}
    Fall = formes(h.nums[:t]) if t else {}
    for j in range(t):
        if j >= MIN_TIRAGES:
            F = {c: v[j:j + 1] for c, v in Fall.items()}
            F.update(mesures_passe(h.nums[j:j + 1], h, j, vus))
            for m in MESURES:
                vals[m.cle].append(float(F[m.cle][0]))
            for mo in MOTIFS:
                if bool(mo.test(F)[0]):
                    motifs_idx[mo.cle].append(j)
        else:
            F = {c: v[j:j + 1] for c, v in Fall.items()}
            F["max"] = np.array([0])
            for mo in MOTIFS:
                if mo.cle not in ("rep9", "rep8") and bool(mo.test(F)[0]):
                    motifs_idx[mo.cle].append(j)
        for k in (3, 4, 5):
            vus[k][ids[k][j]] = j
    return ValeursReelles(t=t, valeurs=vals, debut=min(MIN_TIRAGES, t), motifs_idx=motifs_idx)


# --- zones -----------------------------------------------------------------------------------------------------

@dataclass
class Zone:
    nb: int
    moyenne: float
    mini: float
    maxi: float
    p10: float
    p90: float
    entier: bool = True

    def texte(self, unite: str = "") -> str:
        u = f" {unite}" if unite else ""
        return (f"moyenne {fmt(self.moyenne)}{u} · 80 % entre {fmt(self.p10, self.entier)} et "
                f"{fmt(self.p90, self.entier)} · plus court {fmt(self.mini, self.entier)}, plus long "
                f"{fmt(self.maxi, self.entier)} ({self.nb} vrais tirages)")


def fmt(x: float, entier: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if entier or float(x).is_integer():
        return str(int(round(x)))
    return f"{x:.1f}".replace(".", ",")


def _arrondir(lo: float, hi: float, entier: bool) -> Tuple[float, float]:
    if entier:
        return float(math.floor(lo + 1e-9)), float(math.ceil(hi - 1e-9))
    return round(lo, 2), round(hi, 2)


def autour_moyenne(v: np.ndarray, pct: float, entier: bool) -> Tuple[float, float]:
    """Intervalle central qui contient pct % des vrais tirages (autour de la moyenne)."""
    a = (100 - pct) / 2
    return _arrondir(np.percentile(v, a), np.percentile(v, 100 - a), entier)


def tranche_chargee(v: np.ndarray, pct: float, entier: bool) -> Tuple[float, float]:
    """Plus courte plage de valeurs qui contient au moins pct % des vrais tirages."""
    s = np.sort(v)
    n = len(s)
    if n == 0:
        return (float("nan"), float("nan"))
    k = max(1, int(math.ceil(n * pct / 100)))
    largeurs = s[k - 1:] - s[:n - k + 1]
    i = int(np.argmin(largeurs))
    return _arrondir(s[i], s[i + k - 1], entier)


def _serie(vr: ValeursReelles, cle: str) -> np.ndarray:
    v = np.array(vr.valeurs.get(cle, []), dtype=float)
    if PAR_CLE[cle].recents:
        v = v[-RECENTS:]
    return v[~np.isnan(v)]


def zone(vr: ValeursReelles, cle: str) -> Optional[Zone]:
    v = _serie(vr, cle)
    if not len(v):
        return None
    e = PAR_CLE[cle].entier
    lo, hi = autour_moyenne(v, 80, e)
    return Zone(len(v), float(v.mean()), float(v.min()), float(v.max()), lo, hi, e)


def ecarts_motif(vr: ValeursReelles, cle: str) -> List[int]:
    idx = vr.motifs_idx.get(cle, [])
    return [b - a for a, b in zip(idx, idx[1:])]


def attente_motif(vr: ValeursReelles, cle: str) -> Optional[int]:
    """Tirages écoulés depuis le dernier vrai tirage qui avait le motif, au moment du tirage visé (t)."""
    idx = vr.motifs_idx.get(cle, [])
    return (vr.t - idx[-1]) if idx else None


# --- choix de l'utilisateur ------------------------------------------------------------------------------------

MODES = {
    "indifferent": "Indifférent",
    "valeurs": "Valeurs choisies (ex. 1, 2 ou 3)",
    "plage": "Entre deux valeurs (à toi de choisir)",
    "extremes": "Entre le plus court et le plus long des vrais tirages",
    "moyenne": "Autour de la moyenne (intervalle réglable)",
    "tranche": "Tranche la plus chargée",
}
AIDES_MODES = {
    "indifferent": "Ce critère n'élimine aucune grille.",
    "valeurs": "Seules les valeurs cochées sont gardées.",
    "plage": "Tu fixes toi-même le minimum et le maximum.",
    "extremes": "Garde tout ce que les vrais tirages ont déjà fait, du plus petit au plus grand.",
    "moyenne": "Garde la partie centrale : le pourcentage choisi des vrais tirages (80 % par défaut).",
    "tranche": "La plus petite plage qui contient le pourcentage choisi des vrais tirages (50 % par défaut).",
}
CHOIX_MOTIF = {
    "indifferent": "Indifférent",
    "eliminer": "Éliminer",
    "imposer": "Imposer (la grille doit l'avoir)",
    "delai": "Garder avec délai",
}


@dataclass
class Choix:
    mode: str = "indifferent"
    lo: Optional[float] = None
    hi: Optional[float] = None
    valeurs: List[int] = field(default_factory=list)
    pct: float = 80.0
    vide_ok: bool = True          # mesure vide (jamais à 9 bons, aucun groupe de 5 sorti...) : acceptée

    def actif(self) -> bool:
        return self.mode != "indifferent"


@dataclass
class ChoixMotif:
    choix: str = "indifferent"
    delai: Choix = field(default_factory=lambda: Choix("tranche", pct=50.0))


def plage(c: Choix, vr: ValeursReelles, cle: str, ecarts: Optional[np.ndarray] = None) -> Optional[Tuple[float, float]]:
    """(min, max) correspondant au choix, d'après les vrais tirages d'avant le tirage visé. None = tout accepter."""
    if c.mode == "indifferent":
        return None
    if c.mode == "plage":
        return (c.lo if c.lo is not None else -1e18, c.hi if c.hi is not None else 1e18)
    v = ecarts if ecarts is not None else _serie(vr, cle)
    e = True if ecarts is not None else PAR_CLE[cle].entier
    if not len(v):
        return None
    if c.mode == "extremes":
        return (float(np.min(v)), float(np.max(v)))
    if c.mode == "moyenne":
        return autour_moyenne(v, c.pct or 80, e)
    if c.mode == "tranche":
        return tranche_chargee(v, c.pct or 50, e)
    return None


def accepte(c: Choix, valeurs: np.ndarray, vr: ValeursReelles, cle: str,
            ecarts: Optional[np.ndarray] = None) -> np.ndarray:
    valeurs = np.asarray(valeurs, dtype=float)
    vide = np.isnan(valeurs)
    if c.mode == "indifferent":
        return np.ones(len(valeurs), bool)
    if c.mode == "valeurs":
        ok = np.isin(np.round(np.nan_to_num(valeurs, nan=-999)), c.valeurs)
    else:
        p = plage(c, vr, cle, ecarts)
        if p is None:
            return np.ones(len(valeurs), bool)
        ok = (valeurs >= p[0] - 1e-9) & (valeurs <= p[1] + 1e-9)
    return np.where(vide, c.vide_ok, ok)


def texte_choix(c: Choix, vr: ValeursReelles, cle: str, ecarts: Optional[np.ndarray] = None) -> str:
    if c.mode == "indifferent":
        return "Indifférent"
    if c.mode == "valeurs":
        return "valeurs " + ", ".join(str(v) for v in sorted(c.valeurs)) if c.valeurs else "aucune valeur cochée"
    p = plage(c, vr, cle, ecarts)
    if p is None:
        return "pas assez de vrais tirages : tout est accepté"
    e = True if ecarts is not None else PAR_CLE[cle].entier
    hi = "plus" if p[1] >= 1e17 else fmt(p[1], e)
    lo = "0" if p[0] <= -1e17 else fmt(p[0], e)
    return f"entre {lo} et {hi}"


@dataclass
class Reglages:
    """Tous les choix d'un réglage (générateur, analyse, rétro-test)."""
    nom: str = "Personnalisé"
    mesures: Dict[str, Choix] = field(default_factory=dict)
    motifs: Dict[str, ChoixMotif] = field(default_factory=dict)
    imposes: List[int] = field(default_factory=list)
    exclus: List[int] = field(default_factory=list)

    def choix(self, cle: str) -> Choix:
        return self.mesures.get(cle) or Choix()

    def motif(self, cle: str) -> ChoixMotif:
        return self.motifs.get(cle) or ChoixMotif()

    def cles_utiles(self) -> set:
        s = {c for c, ch in self.mesures.items() if ch.actif()}
        if any(cm.choix != "indifferent" for k, cm in self.motifs.items() if k in ("rep9", "rep8")):
            s.add("max")
        return s

    def actifs(self) -> List[str]:
        out = [PAR_CLE[c].libelle for c, ch in self.mesures.items() if ch.actif()]
        out += [MOTIF_PAR_CLE[c].libelle + " : " + CHOIX_MOTIF[cm.choix].lower()
                for c, cm in self.motifs.items() if cm.choix != "indifferent"]
        return out

    def vers_json(self) -> str:
        return json.dumps({"nom": self.nom, "mesures": {k: asdict(v) for k, v in self.mesures.items()},
                           "motifs": {k: {"choix": v.choix, "delai": asdict(v.delai)} for k, v in self.motifs.items()},
                           "imposes": self.imposes, "exclus": self.exclus})

    @staticmethod
    def depuis_json(txt: str) -> "Reglages":
        d = json.loads(txt)
        return Reglages(d.get("nom", "Personnalisé"), {k: Choix(**v) for k, v in d.get("mesures", {}).items()},
                        {k: ChoixMotif(v["choix"], Choix(**v["delai"])) for k, v in d.get("motifs", {}).items()},
                        d.get("imposes", []), d.get("exclus", []))


def filtrer(nums: np.ndarray, F: Dict[str, np.ndarray], reg: Reglages, vr: ValeursReelles,
            detail: bool = False):
    """Masque booléen des grilles acceptées par le réglage (et, si detail, le masque de chaque critère)."""
    n = len(nums)
    ok = np.ones(n, bool)
    det: Dict[str, np.ndarray] = {}
    if reg.imposes:
        m = np.isin(nums, reg.imposes).sum(1) == len(set(reg.imposes))
        det["Numéros imposés"] = m
        ok &= m
    if reg.exclus:
        m = ~np.isin(nums, reg.exclus).any(1)
        det["Numéros exclus"] = m
        ok &= m
    for cle, ch in reg.mesures.items():
        if not ch.actif() or cle not in F:
            continue
        m = accepte(ch, F[cle], vr, cle)
        det[PAR_CLE[cle].libelle] = m
        ok &= m
    for cle, cm in reg.motifs.items():
        if cm.choix == "indifferent":
            continue
        mo = MOTIF_PAR_CLE[cle]
        a = np.asarray(mo.test(F), bool)
        if cm.choix == "eliminer":
            m = ~a
        elif cm.choix == "imposer":
            m = a
        else:
            att = attente_motif(vr, cle)
            ec = np.array(ecarts_motif(vr, cle), dtype=float)
            if att is None or not len(ec):
                m = np.ones(n, bool)
            else:
                dans = bool(accepte(cm.delai, np.array([att], float), vr, cle, ecarts=ec)[0])
                m = ~a | dans
        det[mo.libelle] = m
        ok &= m
    return (ok, det) if detail else ok


# --- préréglages ----------------------------------------------------------------------------------------------

FORMES_MOYENNE = ["pairs", "bas", "somme", "diz", "consec", "suite", "mult5", "finrep"]
PASSE_MOYENNE = ["n5", "n6", "n7", "n8", "pai"]
GROUPES = ["g3", "g4", "g5"]


def tout_indifferent() -> Reglages:
    return Reglages("Tout sur Indifférent")


def moyenne_des_tirages(avec_delais: bool = True) -> Reglages:
    r = Reglages("Moyenne des tirages")
    for c in FORMES_MOYENNE + PASSE_MOYENNE:
        r.mesures[c] = Choix("moyenne", pct=80.0)
    if avec_delais:
        for c in GROUPES:
            r.mesures[c] = Choix("moyenne", pct=80.0)
    return r


def ma_methode() -> Reglages:
    """Comme dans les autres jeux : grille déjà sortie à 9 ou 10 rejetée, niveaux de bons numéros passés comparés à
    la zone des vrais tirages (80 %)."""
    r = Reglages("Ma méthode")
    for c in PASSE_MOYENNE:
        r.mesures[c] = Choix("moyenne", pct=80.0)
    r.motifs["rep9"] = ChoixMotif("eliminer")
    return r


def methode_optimum(base: str = "moyenne") -> Reglages:
    """Base (Moyenne des tirages ou Indifférent) + rejet 9 et plus + délais des groupes 3/4/5 sur la tranche la plus
    chargée + limites par mois + formes extrêmes éliminées (suite de 6 et plus, 7 dans une dizaine)."""
    r = moyenne_des_tirages(avec_delais=False) if base == "moyenne" else Reglages()
    r.nom = "Méthode optimum (base " + ("Moyenne des tirages" if base == "moyenne" else "Indifférent") + ")"
    r.motifs["rep9"] = ChoixMotif("eliminer")
    r.motifs["suite6"] = ChoixMotif("eliminer")
    r.motifs["diz7"] = ChoixMotif("eliminer")
    for c in GROUPES:
        r.mesures[c] = Choix("tranche", pct=50.0)
    for c in ("m6", "m7"):
        r.mesures[c] = Choix("extremes")
    r.mesures["d8"] = Choix("moyenne", pct=80.0)
    return r


def grilles_rares() -> Reglages:
    r = Reglages("Grilles rares (paires peu sorties)")
    r.mesures["pai"] = Choix("plage", lo=None, hi=None)
    return r


PRESETS = {
    "Ma méthode": ma_methode,
    "Moyenne des tirages": moyenne_des_tirages,
    "Méthode optimum (base Moyenne)": lambda: methode_optimum("moyenne"),
    "Méthode optimum (base Indifférent)": lambda: methode_optimum("indifferent"),
    "Tout sur Indifférent": tout_indifferent,
}
