"""Moteur de calcul EuroMillions.

Une grille compte 7 éléments : 5 numéros et 2 étoiles. Les éléments communs entre une grille et un tirage
= numéros en commun (0 à 5) + étoiles en commun (0 à 2), total 0 à 7.

Chaque tirage est codé par une ligne de 51 cases pour les numéros et 13 cases pour les étoiles
(case n = 1 si le numéro n est sorti). Les numéros communs de milliers de grilles contre tous les
tirages s'obtiennent par un seul produit de matrices : les calculs sont instantanés.
Chaque couple (numéros communs k, étoiles communes s) est codé 3 × k + s (0 à 17).
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from math import comb
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import COMBOS, ReglesEM, Seuils, nom_combo
from .db import COLONNES_GAINS

PAIRES_IDX = list(combinations(range(5), 2))      # les 10 paires d'une grille de 5
TRIPLETS_IDX = list(combinations(range(5), 3))    # les 10 triplets
NB_CODES = 18


# --- historique ------------------------------------------------------------------------

@dataclass
class HistoriqueEM:
    """Tous les tirages, du plus ancien au plus récent."""
    dates: list
    nums: np.ndarray            # (N, 5) numéros triés
    etoiles: np.ndarray         # (N, 2) étoiles triées
    nb_et: np.ndarray = None    # (N,) étoiles en jeu à la date (9, 11 ou 12)
    gains: Dict[str, np.ndarray] = field(default_factory=dict)   # r52..., e51_r..., nan si inconnu

    def __post_init__(self):
        n = len(self.dates)
        self.nums = np.asarray(self.nums, dtype=np.int16).reshape(-1, 5)
        self.etoiles = np.asarray(self.etoiles, dtype=np.int16).reshape(-1, 2)
        self.nb_et = np.full(n, 12, dtype=np.int16) if self.nb_et is None else \
            np.asarray(self.nb_et, dtype=np.int16).reshape(-1)
        self.onehot = np.zeros((n, 51), dtype=np.int16)
        self.onehot_e = np.zeros((n, 13), dtype=np.int16)
        if n:
            self.onehot[np.arange(n)[:, None], self.nums] = 1
            self.onehot_e[np.arange(n)[:, None], self.etoiles] = 1
        self.onehot_f = self.onehot.astype(np.float32)      # produits de matrices rapides (BLAS)
        self.onehot_ef = self.onehot_e.astype(np.float32)
        self.jours = np.array([d.toordinal() for d in self.dates], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.dates)

    def numeros(self, i: int) -> List[int]:
        return [int(x) for x in self.nums[i]]

    def etoiles_de(self, i: int) -> List[int]:
        return [int(x) for x in self.etoiles[i]]

    def indice(self, jour: date) -> int:
        return self.dates.index(jour)

    def avant(self, jour: date) -> int:
        """Nombre de tirages strictement antérieurs à ce jour."""
        return int(np.searchsorted(self.jours, jour.toordinal(), side="left"))

    def tranche(self, debut: int, fin: int) -> "HistoriqueEM":
        return HistoriqueEM(self.dates[debut:fin], self.nums[debut:fin], self.etoiles[debut:fin],
                            self.nb_et[debut:fin], {k: v[debut:fin] for k, v in self.gains.items()})

    def gain(self, cle: str, i: int) -> Optional[float]:
        v = self.gains.get(cle)
        if v is None or np.isnan(v[i]):
            return None
        return float(v[i])


def charger_historique(cnx: sqlite3.Connection) -> HistoriqueEM:
    lignes = cnx.execute("SELECT * FROM em_tirages ORDER BY date_tirage").fetchall()
    dates = [date.fromisoformat(r["date_tirage"]) for r in lignes]
    nums = [[int(x) for x in r["numeros"].split(",")] for r in lignes]
    ets = [[int(x) for x in r["etoiles"].split(",")] for r in lignes]
    nb = [int(r["nb_etoiles"]) for r in lignes]
    gains = {c: np.array([np.nan if r[c] is None else float(r[c]) for r in lignes], dtype=float)
             for c in COLONNES_GAINS}
    return HistoriqueEM(dates, np.array(nums, dtype=np.int16).reshape(-1, 5),
                        np.array(ets, dtype=np.int16).reshape(-1, 2), np.array(nb), gains)


def historique_depuis_lignes(lignes) -> HistoriqueEM:
    """lignes : [(date, [5 numéros], [2 étoiles]), ...] (tests et études)."""
    lignes = sorted(lignes, key=lambda x: x[0])
    return HistoriqueEM([l[0] for l in lignes], np.array([sorted(l[1]) for l in lignes]).reshape(-1, 5),
                        np.array([sorted(l[2]) for l in lignes]).reshape(-1, 2))


# --- outils de base ---------------------------------------------------------------------

def valider_grille(numeros, etoiles, regles: ReglesEM) -> Tuple[List[int], List[int]]:
    nums = sorted(int(n) for n in numeros)
    ets = sorted(int(e) for e in etoiles)
    if len(nums) != regles.numeros_tires or len(set(nums)) != regles.numeros_tires:
        raise ValueError(f"Une grille contient {regles.numeros_tires} numéros différents")
    if any(not 1 <= n <= regles.numeros_total for n in nums):
        raise ValueError(f"Les numéros vont de 1 à {regles.numeros_total}")
    if len(ets) != regles.etoiles_tirees or len(set(ets)) != regles.etoiles_tirees:
        raise ValueError(f"Une grille contient {regles.etoiles_tirees} étoiles différentes")
    if any(not 1 <= e <= regles.etoiles_max for e in ets):
        raise ValueError(f"Les étoiles vont de 1 à {regles.etoiles_max}")
    return nums, ets


def onehot(grilles: np.ndarray, taille: int = 51) -> np.ndarray:
    g = np.asarray(grilles, dtype=np.int64).reshape(len(grilles), -1)
    o = np.zeros((len(g), taille), dtype=np.int16)
    if len(g):
        o[np.arange(len(g))[:, None], g] = 1
    return o


def numeros_communs(h: HistoriqueEM, grilles: np.ndarray) -> np.ndarray:
    """Matrice (grilles × tirages) du nombre de numéros en commun."""
    if not len(h):
        return np.zeros((len(grilles), 0), dtype=np.int16)
    return np.rint(onehot(grilles).astype(np.float32) @ h.onehot_f.T).astype(np.int16)


def etoiles_communes(h: HistoriqueEM, etoiles: np.ndarray) -> np.ndarray:
    if not len(h):
        return np.zeros((len(etoiles), 0), dtype=np.int16)
    return np.rint(onehot(etoiles, 13).astype(np.float32) @ h.onehot_ef.T).astype(np.int16)


def codes_communs(h: HistoriqueEM, grilles: np.ndarray, etoiles: np.ndarray) -> np.ndarray:
    """Matrice (grilles × tirages) : 3 × numéros communs + étoiles communes (0 à 17)."""
    return 3 * numeros_communs(h, grilles) + etoiles_communes(h, etoiles)


def elements_depuis_codes(codes: np.ndarray) -> np.ndarray:
    return codes // 3 + codes % 3


def ages(h: HistoriqueEM, reference: date) -> np.ndarray:
    return reference.toordinal() - h.jours


# --- règles de rareté -----------------------------------------------------------------------
#
# Une règle par « case » (numéros communs k, étoiles communes s). Valeur d'une case : None (indifférent),
# "rejeter", "T4" ou "T5" (le tirage doit avoir au moins T4 ou T5 jours), ou un nombre de jours.
# Par défaut : aucune règle (tout sur « Indifférent ») ; les méthodes ne s'appliquent que si on les choisit.

CASES = list(COMBOS)
NIVEAUX = {7: [(5, 2)], 6: [(5, 1), (4, 2)], 5: [(5, 0), (4, 1), (3, 2)], 4: [(4, 0), (3, 1), (2, 2)]}


def ma_methode() -> dict:
    """« Ma méthode du 1er décembre 2026 » : 7, 6 et 5 éléments rejetés, 4 éléments seulement après T4 jours."""
    out = {c: "rejeter" for k in (7, 6, 5) for c in NIVEAUX[k]}
    out.update({c: "T4" for c in NIVEAUX[4]})
    return out


def methode_novembre() -> dict:
    """« Ma méthode de novembre 2026 » : 7 et 6 éléments rejetés, 5 éléments seulement après T5 jours,
    4 éléments seulement après T4 jours."""
    out = {c: "rejeter" for k in (7, 6) for c in NIVEAUX[k]}
    out.update({c: "T5" for c in NIVEAUX[5]})
    out.update({c: "T4" for c in NIVEAUX[4]})
    return out


def nom_case(k: int, s: int) -> str:
    if k == 5 and s == 2:
        return "5 numéros + 2 étoiles (grille déjà sortie)"
    return nom_combo(k, s)


METHODE_MOYENNE = "Ma méthode (moyenne des vrais tirages)"
NIVEAUX_MOYENNE = (4, 3, 2, 1, 0)
REJETS_MOYENNE = (7, 6, 5)
CENTILES_MOYENNE = (10, 90)                 # zone habituelle : 80 % des vrais tirages
MIN_TIRAGES_MOYENNE = 30


def ma_methode_moyenne(rejets=REJETS_MOYENNE) -> dict:
    """« Ma méthode » (2 décembre 2026) : rejet direct aux niveaux `rejets` ; les autres niveaux sont comparés à la
    moyenne des vrais tirages (champ `niveaux` des règles)."""
    return {c: "rejeter" for k in rejets for c in NIVEAUX[k]} if rejets else {}


def niveaux_moyenne(rejets=REJETS_MOYENNE) -> Tuple[int, ...]:
    """Niveaux comparés à la moyenne : tous ceux qui ne sont pas en rejet direct (sauf 7, toujours rejeté)."""
    rejets = set(rejets or ()) | {7}
    return tuple(k for k in range(6, -1, -1) if k not in rejets)


def nom_niveau_em(n: int) -> str:
    return f"{n} élément{'s' if n > 1 else ''} commun{'s' if n > 1 else ''}"


@dataclass
class ZonesNiveaux:
    """Pour chaque nombre de tirages connus `fin` : zone habituelle (10e-90e centile) et moyenne, sur les vrais
    tirages d'avant, du nombre d'AUTRES tirages ayant exactement n éléments communs avec eux (n = 0 à 7)."""
    bas: np.ndarray            # (8, len(h) + 1)
    haut: np.ndarray
    moyenne: np.ndarray

    def zone(self, fin: int, n: int) -> Tuple[int, int, float]:
        return int(self.bas[n, fin]), int(self.haut[n, fin]), float(self.moyenne[n, fin])

    def hors(self, el: np.ndarray, fin: int, niveaux) -> np.ndarray:
        """el : (grilles, fin) éléments communs. Vrai si un niveau est hors de la zone."""
        out = np.zeros(len(el), dtype=bool)
        for n in niveaux:
            c = (el == n).sum(axis=1)
            out |= (c < self.bas[n, fin]) | (c > self.haut[n, fin])
        return out


_CACHE_ZONES: Dict[tuple, ZonesNiveaux] = {}
SANS_LIMITE = np.iinfo(np.int32).max


def zones_niveaux(h: "HistoriqueEM") -> ZonesNiveaux:
    """Calcul incrémental (un passage) ; mis en cache pour cet historique."""
    cle = (id(h), len(h), h.dates[-1] if len(h) else None)
    if cle in _CACHE_ZONES:
        return _CACHE_ZONES[cle]
    n = len(h)
    bas = np.zeros((8, n + 1), dtype=np.int64)
    haut = np.full((8, n + 1), SANS_LIMITE, dtype=np.int64)
    moy = np.zeros((8, n + 1))
    if n:
        k = elements_depuis_codes(codes_communs(h, h.nums, h.etoiles)).astype(np.int64)
        cnt = np.zeros((n, 8), dtype=np.int64)
        for fin in range(1, n + 1):
            j = fin - 1
            if j:
                cnt[np.arange(j), k[:j, j]] += 1
                cnt[j] = np.bincount(k[j, :j], minlength=8)
            if fin >= MIN_TIRAGES_MOYENNE:
                sel = cnt[:fin]
                q = np.percentile(sel, CENTILES_MOYENNE, axis=0)
                bas[:, fin] = np.floor(q[0]).astype(np.int64)
                haut[:, fin] = np.ceil(q[1]).astype(np.int64)
                moy[:, fin] = sel.mean(axis=0)
    z = ZonesNiveaux(bas, haut, moy)
    if len(_CACHE_ZONES) > 8:
        _CACHE_ZONES.clear()
    _CACHE_ZONES[cle] = z
    return z


@dataclass
class VerdictNiveau:
    niveau: int
    nombre: int
    bas: int
    haut: int
    moyenne: float

    @property
    def ok(self) -> bool:
        return self.bas <= self.nombre <= self.haut

    @property
    def texte(self) -> str:
        if self.haut >= SANS_LIMITE:
            return f"{self.nombre} tirage(s) : pas assez de tirages pour une moyenne, accepté"
        moy = f"{self.moyenne:.1f}".replace(".", ",")
        return (f"{self.nombre} tirage(s) ; normale de {self.bas} à {self.haut} (moyenne {moy}) : "
                + ("dans la normale" if self.ok else "hors de la normale, rejet"))


@dataclass
class ReglesRarete:
    """Règles de rareté case par case ; les seuils T4 et T5 sont en jours. `niveaux` (facultatif) : nombres
    d'éléments communs dont le nombre de tirages doit rester dans la normale des vrais tirages."""
    seuils: Seuils
    cases: Optional[dict] = None
    niveaux: Tuple[int, ...] = ()

    def __post_init__(self):
        self.cases = {tuple(k): v for k, v in (self.cases or {}).items() if v not in (None, "", "indifferent")}

    def jours(self, regle) -> Optional[int]:
        if regle == "T4":
            return int(self.seuils.t4)
        if regle == "T5":
            return int(self.seuils.t5)
        if isinstance(regle, (int, np.integer)):
            return int(regle)
        return None

    def limites(self) -> Tuple[np.ndarray, np.ndarray]:
        """(rejet toujours, jours minimum) pour chaque code 0..17."""
        rejet = np.zeros(NB_CODES, dtype=bool)
        mini = np.zeros(NB_CODES, dtype=np.int64)
        for (k, s), v in self.cases.items():
            code = 3 * k + s
            if v == "rejeter":
                rejet[code] = True
            else:
                mini[code] = self.jours(v) or 0
        return rejet, mini

    @property
    def actives(self) -> bool:
        return bool(self.cases) or bool(self.niveaux)

    def texte_case(self, k: int, s: int) -> str:
        v = self.cases.get((k, s))
        if v is None:
            return "indifférent"
        if v == "rejeter":
            return "rejeter"
        return f"seulement avec un tirage d'au moins {self.jours(v)} jours" + (f" ({v})" if v in ("T4", "T5") else "")

    def resume(self) -> List[str]:
        rej = [k for k in range(7, -1, -1) if NIVEAUX.get(k) and all(self.cases.get(c) == "rejeter" for c in NIVEAUX[k])]
        autres = [(k, s) for k, s in CASES if (k, s) in self.cases and k + s not in rej]
        r = []
        if rej:
            r.append(" ; ".join(f"{n} éléments communs" for n in rej) + " : rejet")
        r += [f"{nom_case(k, s)} : {self.texte_case(k, s)}" for k, s in autres]
        if self.niveaux:
            n = [str(x) for x in self.niveaux]
            r.append((", ".join(n[:-1]) + " et " + n[-1] if len(n) > 1 else n[0])
                     + " éléments communs : nombre de tirages dans la normale des vrais tirages (80 %)")
        return r or ["aucune règle de rareté (tout sur « Indifférent »)"]


def bloquants(codes: np.ndarray, age: np.ndarray, rr: ReglesRarete) -> np.ndarray:
    """Tableau booléen : le tirage fait-il rejeter la grille ? (même forme que `codes`)."""
    rejet, mini = rr.limites()
    return rejet[codes] | (age < mini[codes])


# --- seuils tirés de l'historique (préréglages) ----------------------------------------------

@dataclass
class EcartsHistoriques:
    """Durées en jours entre deux tirages qui ont eu 4 éléments communs (T4) ou 5 et plus (T5)."""
    t4: np.ndarray
    t5: np.ndarray

    @staticmethod
    def _stats(v: np.ndarray) -> dict:
        if not len(v):
            return {"n": 0}
        mi, ma = int(v.min()), int(v.max())
        return {"n": int(len(v)), "min": mi, "max": ma, "milieu": (mi + ma) / 2,
                "milieu_bas": (mi + ma) // 2, "milieu_haut": (mi + ma + 1) // 2,
                "q10": int(np.percentile(v, 10)), "q25": int(np.percentile(v, 25)),
                "mediane": int(np.median(v)), "moyenne": float(v.mean())}

    @property
    def stats4(self) -> dict:
        return self._stats(self.t4)

    @property
    def stats5(self) -> dict:
        return self._stats(self.t5)


def ecarts_historiques(h: HistoriqueEM) -> EcartsHistoriques:
    if len(h) < 2:
        return EcartsHistoriques(np.zeros(0, dtype=int), np.zeros(0, dtype=int))
    el = elements_depuis_codes(codes_communs(h, h.nums, h.etoiles))
    i, j = np.triu_indices(len(h), k=1)
    e = el[i, j]
    d = h.jours[j] - h.jours[i]
    return EcartsHistoriques(d[e == 4], d[e >= 5])


def prereglages(h: HistoriqueEM, regles: ReglesEM) -> Dict[str, dict]:
    """Préréglages proposés (aucun n'est appliqué d'office). Chacun : T4, T5 en jours, règles par case, explication.
    Les seuils « tirés de l'historique » sont recalculés à chaque mise à jour."""
    e = ecarts_historiques(h)
    s4, s5 = e.stats4, e.stats5
    t4n, t5n = regles.novembre
    out = {
        METHODE_MOYENNE: {
            "t4": int(regles.brut["rarete"]["t4"]), "t5": int(regles.brut["rarete"]["t5"]),
            "cases": ma_methode_moyenne(), "niveaux": niveaux_moyenne(),
            "aide": "7, 6 et 5 éléments communs : rejet. 4, 3, 2, 1 et 0 éléments : la grille doit avoir, à chaque "
                    "niveau, un nombre de tirages passés proche de celui des vrais tirages (zone où sont 80 % "
                    "d'entre eux)."},
        "Indifférent (aucune règle)": {"t4": int(regles.brut["rarete"]["t4"]), "t5": int(regles.brut["rarete"]["t5"]),
                                       "cases": {}, "aide": "Aucune règle de rareté : toutes les grilles passent."},
        "Ma méthode du 1er décembre 2026": {
            "t4": int(regles.brut["rarete"]["t4"]), "t5": int(regles.brut["rarete"]["t5"]), "cases": ma_methode(),
            "aide": "7, 6 et 5 éléments communs : rejet. 4 éléments : accepté seulement si le tirage a au moins "
                    "T4 jours (365 jours par défaut)."},
        "Ma méthode de novembre 2026": {
            "t4": t4n, "t5": t5n, "cases": methode_novembre(),
            "aide": "7 et 6 éléments : rejet. 5 éléments : seulement si le tirage a au moins 18 ans (6 574 jours). "
                    "4 éléments : seulement s'il a au moins 10 ans (3 652 jours)."},
    }
    if s4.get("n") and s5.get("n"):
        base = methode_novembre()
        def ajoute(nom, t4, t5, aide):
            out[nom] = {"t4": int(t4), "t5": int(t5), "cases": dict(base), "aide": aide}
        ajoute("Plus petit écart observé (souple)", s4["min"], s5["min"],
               f"T4 = plus court écart jamais vu entre deux tirages à 4 éléments communs ({s4['min']} j) ; "
               f"T5 = même chose pour 5 éléments ou plus ({s5['min']} j).")
        ajoute("Moyen (90 % des écarts sont plus longs)", s4["q10"], s5["q10"],
               "Seuils sous lesquels on ne trouve que 10 % des écarts observés.")
        ajoute("Strict (75 % des écarts sont plus longs)", s4["q25"], s5["q25"],
               "Seuils sous lesquels on ne trouve que 25 % des écarts observés.")
        ajoute("Milieu de l'intervalle, arrondi en bas", s4["milieu_bas"], s5["milieu_bas"],
               f"(plus petit + plus grand) ÷ 2 : T4 = ({s4['min']} + {s4['max']}) ÷ 2 = {s4['milieu']:g}, "
               f"arrondi à {s4['milieu_bas']} ; T5 = {s5['milieu']:g}, arrondi à {s5['milieu_bas']}.")
        ajoute("Milieu de l'intervalle, arrondi en haut", s4["milieu_haut"], s5["milieu_haut"],
               f"T4 = {s4['milieu']:g}, arrondi à {s4['milieu_haut']} ; T5 = {s5['milieu']:g}, "
               f"arrondi à {s5['milieu_haut']}.")
        ajoute("Plus grand écart observé (très strict)", s4["max"], s5["max"],
               f"T4 = plus long écart jamais vu entre deux tirages à 4 éléments communs ({s4['max']} j) ; "
               f"T5 = {s5['max']} j. Très peu de grilles passent.")
    return out


# --- rareté : triplets et paires déjà sortis ---------------------------------------------------

@dataclass
class TablesRarete:
    paires: np.ndarray        # (51, 51) nombre de tirages où chaque paire est sortie
    triplets: np.ndarray      # (51, 51, 51)
    paires_e: np.ndarray      # (13, 13) nombre de tirages où chaque paire d'étoiles est sortie

    @classmethod
    def depuis(cls, h: HistoriqueEM) -> "TablesRarete":
        p = np.zeros((51, 51), dtype=np.int32)
        t = np.zeros((51, 51, 51), dtype=np.int32)
        pe = np.zeros((13, 13), dtype=np.int32)
        if len(h):
            o = h.onehot.astype(np.int32)
            p = o.T @ o
            for i, j, k in TRIPLETS_IDX:
                np.add.at(t, (h.nums[:, i], h.nums[:, j], h.nums[:, k]), 1)
            np.add.at(pe, (h.etoiles[:, 0], h.etoiles[:, 1]), 1)
        return cls(p, t, pe)

    def mesure(self, grilles: np.ndarray, etoiles: Optional[np.ndarray] = None):
        """(triplets déjà sortis ensemble, cumul des paires, paire d'étoiles déjà sortie) pour des grilles."""
        g = np.sort(np.asarray(grilles, dtype=np.int64).reshape(-1, 5), axis=1)
        tri = np.zeros(len(g), dtype=np.int32)
        for i, j, k in TRIPLETS_IDX:
            tri += self.triplets[g[:, i], g[:, j], g[:, k]] > 0
        pai = np.zeros(len(g), dtype=np.int32)
        for i, j in PAIRES_IDX:
            pai += self.paires[g[:, i], g[:, j]]
        if etoiles is None:
            return tri, pai, np.zeros(len(g), dtype=np.int32)
        e = np.sort(np.asarray(etoiles, dtype=np.int64).reshape(-1, 2), axis=1)
        return tri, pai, self.paires_e[e[:, 0], e[:, 1]]


# --- gains ---------------------------------------------------------------------------------------

def montant(h: HistoriqueEM, i: int, k: int, s: int, regles: ReglesEM) -> Tuple[float, bool]:
    """Gain EuroMillions d'une grille simple avec k bons numéros et s bonnes étoiles au tirage i :
    (montant en €, vrai si c'est le gain réellement versé ce jour-là)."""
    if regles.rang(k, s, h.dates[i]) is None:
        return 0.0, True
    reel = h.gain(f"r{k}{s}", i)
    if reel is not None and reel > 0:
        return reel, True
    return regles.gain_indicatif(k, s), False


def montant_etoile_plus(h: HistoriqueEM, i: int, k: int, s: int, regles: ReglesEM) -> Tuple[float, bool]:
    """Gain Étoile+ (option à 1 €, depuis le 27/09/2016). 0 avant cette date ou hors rang Étoile+."""
    if h.dates[i] < regles.debut_etoile_plus or regles.rang_etoile_plus(k, s) is None:
        return 0.0, True
    reel = h.gain(f"e{k}{s}_r", i)
    if reel is not None and reel > 0:
        return reel, True
    return 0.0, reel is not None


def repartition(nb_numeros: int, nb_etoiles: int, bons_n: int, bons_e: int) -> Dict[Tuple[int, int], int]:
    """Nombre de grilles simples, dans une grille (simple ou multiple), qui ont exactement a bons numéros
    et b bonnes étoiles, quand la grille contient `bons_n` numéros et `bons_e` étoiles du tirage."""
    out = {}
    for a in range(0, 6):
        na = comb(bons_n, a) * comb(nb_numeros - bons_n, 5 - a)
        if not na:
            continue
        for b in range(0, 3):
            nb = comb(bons_e, b) * comb(nb_etoiles - bons_e, 2 - b)
            if nb:
                out[(a, b)] = na * nb
    return out


@dataclass
class LigneGain:
    date_tirage: date
    combos: Dict[Tuple[int, int], int]      # (bons numéros, bonnes étoiles) gagnants → nombre de grilles simples
    gain: float                              # EuroMillions
    gain_ep: float                           # Étoile+
    reel: bool


@dataclass
class BilanGains:
    nb_tirages: int
    prix: float
    lignes: List[LigneGain]
    etoile_plus: bool = False

    @property
    def investi(self) -> float:
        return self.nb_tirages * self.prix

    @property
    def gagne(self) -> float:
        return sum(l.gain + l.gain_ep for l in self.lignes)

    @property
    def gagne_em(self) -> float:
        return sum(l.gain for l in self.lignes)

    @property
    def gagne_ep(self) -> float:
        return sum(l.gain_ep for l in self.lignes)

    @property
    def solde(self) -> float:
        return self.gagne - self.investi

    def par_combo(self) -> Dict[Tuple[int, int], dict]:
        out: Dict[Tuple[int, int], dict] = {}
        for l in self.lignes:
            for c, n in l.combos.items():
                d = out.setdefault(c, {"fois": 0, "tirages": 0})
                d["fois"] += n
                d["tirages"] += 1
        return out


def gains_historiques(h: HistoriqueEM, numeros, etoiles, regles: ReglesEM, etoile_plus: bool = False,
                      indices: Optional[List[int]] = None) -> BilanGains:
    """Gains qu'une grille (simple ou multiple) aurait obtenus sur les tirages choisis (tous par défaut),
    au prix d'aujourd'hui (2,50 € la grille simple, + 1 € avec Étoile+)."""
    nums = sorted(int(n) for n in numeros)
    ets = sorted({int(e) for e in etoiles})
    regles.verifier_multiple(len(nums), len(ets))
    idx = list(range(len(h))) if indices is None else list(indices)
    o = np.zeros(51, dtype=np.int16)
    o[nums] = 1
    oe = np.zeros(13, dtype=np.int16)
    oe[ets] = 1
    bons = (h.onehot @ o) if len(h) else np.zeros(0)
    bons_e = (h.onehot_e @ oe) if len(h) else np.zeros(0)
    lignes = []
    for i in idx:
        rep = repartition(len(nums), len(ets), int(bons[i]), int(bons_e[i]))
        gagnants = {c: n for c, n in rep.items()
                    if regles.rang(c[0], c[1], h.dates[i]) is not None or
                    (etoile_plus and h.dates[i] >= regles.debut_etoile_plus and regles.rang_etoile_plus(*c))}
        if not gagnants:
            continue
        total, total_ep, reel = 0.0, 0.0, True
        for (k, s), n in gagnants.items():
            m, r = montant(h, i, k, s, regles)
            total += n * m
            reel = reel and r
            if etoile_plus:
                m2, r2 = montant_etoile_plus(h, i, k, s, regles)
                total_ep += n * m2
        lignes.append(LigneGain(h.dates[i], gagnants, total, total_ep, reel))
    return BilanGains(len(idx), regles.prix(len(nums), len(ets), etoile_plus), lignes, etoile_plus)


# --- analyse d'une grille ---------------------------------------------------------------------

@dataclass
class Correspondance:
    date_tirage: date
    age: int
    communs: List[int]
    etoiles_communes: List[int]
    elements: int
    bloquant: bool

    @property
    def combo(self) -> Tuple[int, int]:
        return len(self.communs), len(self.etoiles_communes)


@dataclass
class AnalyseEM:
    numeros: List[int]
    etoiles: List[int]
    reference: date
    regles_rarete: ReglesRarete
    nb_tirages: int
    premier: Optional[date]
    dernier: Optional[date]
    comptes: List[int]                               # nombre de tirages à 0..7 éléments communs
    par_niveau: Dict[int, List[Correspondance]]      # 7..0, du plus récent au plus ancien
    bilan: BilanGains
    triplets: int
    paires: int
    paire_etoiles: int
    niveaux: List[VerdictNiveau] = field(default_factory=list)

    @property
    def bloquantes(self) -> List[Correspondance]:
        return [c for k in sorted(self.par_niveau, reverse=True) for c in self.par_niveau[k] if c.bloquant]

    @property
    def valide(self) -> bool:
        return not self.bloquantes and all(v.ok for v in self.niveaux)

    @property
    def max_communs(self) -> int:
        return max([k for k in range(8) if self.comptes[k]], default=0)

    @property
    def plus_recent_3(self) -> Optional[Correspondance]:
        tous = [c for k in self.par_niveau if k >= 3 for c in self.par_niveau[k]]
        return max(tous, key=lambda c: c.date_tirage) if tous else None

    def plus_recent(self, niveau: int) -> Optional[Correspondance]:
        l = self.par_niveau.get(niveau) or []
        return l[0] if l else None

    def raison(self) -> str:
        b = self.bloquantes
        hors = [v for v in self.niveaux if not v.ok]
        if not b and hors:
            v = hors[0]
            t = (f"{v.nombre} tirage(s) à {nom_niveau_em(v.niveau)}, hors de la normale des vrais tirages "
                 f"({v.bas} à {v.haut})")
            if len(hors) > 1:
                t += " ; aussi hors normale : " + ", ".join(f"{nom_niveau_em(x.niveau)} ({x.nombre})" for x in hors[1:])
            return t
        if not b and self.niveaux:
            n = [str(v.niveau) for v in self.niveaux]
            return ("aucun tirage passé ne la fait rejeter, et les tirages à " + ", ".join(n[:-1]) + " et " + n[-1]
                    + " éléments communs sont tous dans la normale des vrais tirages")
        if not b:
            return "aucun tirage passé ne la fait rejeter" if self.regles_rarete.actives else \
                "aucune règle de rareté activée"
        c = b[0]
        k, s = c.combo
        if k == 5 and s == 2:
            return f"identique au tirage du {c.date_tirage:%d/%m/%Y}"
        regle = self.regles_rarete.cases.get((k, s))
        jours = self.regles_rarete.jours(regle)
        txt = (f"{c.elements} éléments communs ({k} numéro{'s' if k > 1 else ''} + {s} étoile{'s' if s > 1 else ''}) "
               f"avec le tirage du {c.date_tirage:%d/%m/%Y} ({c.age} jours")
        txt += f", il en faudrait {jours})" if jours else ")"
        autres = [x for x in b if x is not c]
        if autres:
            txt += f" et {len(autres)} autre(s) tirage(s) bloquant(s)"
        return txt


def reference_par_defaut(h: HistoriqueEM, regles: ReglesEM) -> date:
    return regles.prochain_jour_de_tirage(h.dates[-1], inclus=False) if len(h) else regles.date_debut


def analyser_grille(h: HistoriqueEM, numeros, etoiles, regles: ReglesEM, reference: Optional[date] = None,
                    rr: Optional[ReglesRarete] = None, tables: Optional[TablesRarete] = None,
                    etoile_plus: bool = False) -> AnalyseEM:
    nums, ets = valider_grille(numeros, etoiles, regles)
    reference = reference or reference_par_defaut(h, regles)
    rr = rr or ReglesRarete(regles.seuils(reference))
    if len(h):
        codes = codes_communs(h, np.array([nums]), np.array([ets]))[0]
    else:
        codes = np.zeros(0, dtype=int)
    c = elements_depuis_codes(codes)
    a = ages(h, reference)
    bl = bloquants(codes, a, rr)
    sn, se = set(nums), set(ets)
    par_niveau: Dict[int, List[Correspondance]] = {k: [] for k in range(7, -1, -1)}
    for i in range(len(c) - 1, -1, -1):      # tous les tirages, de 7 à 0 bon élément, du plus récent au plus ancien
        par_niveau[int(c[i])].append(Correspondance(
            h.dates[i], int(a[i]), sorted(sn & set(h.numeros(i))), sorted(se & set(h.etoiles_de(i))),
            int(c[i]), bool(bl[i])))
    tables = tables or TablesRarete.depuis(h)
    tri, pai, pe = tables.mesure(np.array([nums]), np.array([ets]))
    niveaux = []
    if rr.niveaux and len(h):
        zn = zones_niveaux(h)
        for n in rr.niveaux:
            b, ht, m = zn.zone(len(h), n)
            niveaux.append(VerdictNiveau(n, int((c == n).sum()), b, ht, m))
    return AnalyseEM(nums, ets, reference, rr, len(h), h.dates[0] if len(h) else None,
                     h.dates[-1] if len(h) else None, [int((c == k).sum()) for k in range(8)], par_niveau,
                     gains_historiques(h, nums, ets, regles, etoile_plus), int(tri[0]), int(pai[0]), int(pe[0]),
                     niveaux)


def grilles_valides(h: HistoriqueEM, grilles: np.ndarray, etoiles: np.ndarray, rr: ReglesRarete,
                    reference: date, morceau: int = 20000) -> np.ndarray:
    """Booléen par grille : aucune grille bloquée par un tirage de l'historique."""
    ok = np.ones(len(grilles), dtype=bool)
    if not rr.actives or not len(h):
        return ok
    a = ages(h, reference)
    zn = zones_niveaux(h) if rr.niveaux else None
    for d in range(0, len(grilles), morceau):
        c = codes_communs(h, grilles[d:d + morceau], etoiles[d:d + morceau])
        ok[d:d + morceau] = ~rejet(c, a[None, :], rr, zn, len(h))
    return ok


def rejet(codes: np.ndarray, age: np.ndarray, rr: ReglesRarete, zn: Optional[ZonesNiveaux], fin: int) -> np.ndarray:
    """Par grille (codes : grilles × tirages[:fin]) : rejetée par les règles case par case ou, si `rr.niveaux`,
    par la comparaison à la normale des vrais tirages (zones calculées sur les `fin` premiers tirages)."""
    out = bloquants(codes, age, rr).any(axis=1)
    if rr.niveaux and zn is not None:
        out |= zn.hors(elements_depuis_codes(codes), fin, rr.niveaux)
    return out


def variantes_proches(h: HistoriqueEM, numeros, etoiles, regles: ReglesEM, rr: ReglesRarete,
                      reference: date, nombre: int = 3, tables: Optional[TablesRarete] = None) -> List[dict]:
    """Variantes valides les plus proches : un élément changé (numéro ou étoile), sinon deux."""
    nums = sorted(int(n) for n in numeros)
    ets = sorted(int(e) for e in etoiles)
    autres_n = [n for n in range(1, regles.numeros_total + 1) if n not in nums]
    autres_e = [e for e in range(1, regles.etoiles_max + 1) if e not in ets]
    tables = tables or TablesRarete.depuis(h)

    def variantes_numeros(base_n, nb):
        for retires in combinations(base_n, nb):
            gardes = [n for n in base_n if n not in retires]
            for ajoutes in combinations([n for n in range(1, regles.numeros_total + 1) if n not in base_n], nb):
                yield sorted(gardes + list(ajoutes)), list(retires), list(ajoutes)

    def variantes_etoiles(base_e, nb):
        for retires in combinations(base_e, nb):
            gardes = [e for e in base_e if e not in retires]
            for ajoutes in combinations([e for e in range(1, regles.etoiles_max + 1) if e not in base_e], nb):
                yield sorted(gardes + list(ajoutes)), list(retires), list(ajoutes)

    for nb_changes in (1, 2):
        cands, etl, desc = [], [], []
        # nb_changes numéros
        for g, r, a in variantes_numeros(nums, nb_changes):
            cands.append(g); etl.append(ets); desc.append((r, a, [], []))
        # nb_changes étoiles
        for e, r, a in variantes_etoiles(ets, nb_changes):
            cands.append(nums); etl.append(e); desc.append(([], [], r, a))
        if nb_changes == 2:      # un numéro et une étoile
            for g, rn, an in variantes_numeros(nums, 1):
                for e, re_, ae in variantes_etoiles(ets, 1):
                    cands.append(g); etl.append(e); desc.append((rn, an, re_, ae))
        g, et = np.array(cands), np.array(etl)
        ok = grilles_valides(h, g, et, rr, reference)
        if ok.any():
            tri, pai, pe = tables.mesure(g, et)
            idx = [i for i in np.lexsort((pe, pai, tri)) if ok[i]][:nombre]
            return [{"numeros": [int(x) for x in g[i]], "etoiles": [int(x) for x in et[i]],
                     "retires": desc[i][0], "ajoutes": desc[i][1], "etoiles_retirees": desc[i][2],
                     "etoiles_ajoutees": desc[i][3], "triplets": int(tri[i]), "paires": int(pai[i]),
                     "paire_etoiles": int(pe[i])} for i in idx]
    return []


# --- rétro-test ------------------------------------------------------------------------------

@dataclass
class LigneRetro:
    date_tirage: date
    numeros: List[int]
    etoiles: List[int]
    nb_avant: int
    seuils: Seuils
    valide: bool
    max_communs: int
    bloquants: List[Tuple[date, int, int]]     # (date, éléments communs, âge en jours)
    nb_3: int


def retro_test(h: HistoriqueEM, regles: ReglesEM, debut: date, fin: date,
               options: Optional[dict] = None) -> List[LigneRetro]:
    """Applique la méthode à chaque tirage réel de la période, avec uniquement les tirages qui le précèdent.
    `options` : {"seuils": {"t4": .., "t5": ..}, "cases": règles par case (par défaut ma méthode du 1er décembre)}."""
    options = dict(options or {})
    params = dict(options.get("seuils") or {})
    cases = options.get("cases")
    cases = ma_methode() if cases is None else dict(cases)
    niveaux = tuple(options.get("niveaux") or ())
    zn = zones_niveaux(h) if niveaux else None
    lignes = []
    for i, d in enumerate(h.dates):
        if not debut <= d <= fin:
            continue
        s = regles.seuils(d, params.get("t4"), params.get("t5"))
        rr = ReglesRarete(s, cases, niveaux)
        if i == 0:
            lignes.append(LigneRetro(d, h.numeros(i), h.etoiles_de(i), 0, s, True, 0, [], 0))
            continue
        prev = h.tranche(0, i)
        codes = codes_communs(prev, h.nums[i:i + 1], h.etoiles[i:i + 1])[0]
        c = elements_depuis_codes(codes)
        a = ages(prev, d)
        bl = bloquants(codes, a, rr)
        liste = [(prev.dates[j], int(c[j]), int(a[j])) for j in np.nonzero(bl)[0][::-1]]
        hors = bool(zn.hors(c[None, :], i, niveaux)[0]) if zn is not None else False
        lignes.append(LigneRetro(d, h.numeros(i), h.etoiles_de(i), i, s, not liste and not hors, int(c.max()), liste,
                                 int((c == 3).sum())))
    return lignes


def max_communs_precedents(h: HistoriqueEM) -> np.ndarray:
    """Pour chaque tirage, plus grand nombre d'éléments communs avec un tirage antérieur (-1 pour le premier)."""
    el = elements_depuis_codes(codes_communs(h, h.nums, h.etoiles)).astype(int)
    out = np.full(len(h), -1, dtype=int)
    for i in range(1, len(h)):
        out[i] = el[i, :i].max()
    return out
