"""Moteur de calcul EuroDreams.

Une grille compte 7 éléments : 6 numéros et 1 N°Dream. Les éléments communs entre une grille
et un tirage = numéros en commun (0 à 6) + 1 si le N°Dream est le même (total 0 à 7).

Chaque tirage est codé par une ligne de 41 cases (case n = 1 si le numéro n est sorti).
Les numéros communs de milliers de grilles contre tous les tirages s'obtiennent alors
par un seul produit de matrices, ce qui rend les calculs instantanés.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from math import comb

import numpy as np

from .config import ReglesED, Seuils

PAIRES_IDX = list(combinations(range(6), 2))      # les 15 paires d'une grille de 6
TRIPLETS_IDX = list(combinations(range(6), 3))    # les 20 triplets


# --- historique ------------------------------------------------------------------------

@dataclass
class HistoriqueED:
    """Tous les tirages, du plus ancien au plus récent."""
    dates: list[date]
    nums: np.ndarray            # (N, 6) numéros triés
    dreams: np.ndarray          # (N,)
    gains: dict[str, np.ndarray] = field(default_factory=dict)   # r1..r6, g1_eu..., nan si inconnu

    def __post_init__(self):
        self.nums = np.asarray(self.nums, dtype=np.int16).reshape(-1, 6)
        self.dreams = np.asarray(self.dreams, dtype=np.int16).reshape(-1)
        self.onehot = np.zeros((len(self.dates), 41), dtype=np.int16)
        if len(self.dates):
            self.onehot[np.arange(len(self.dates))[:, None], self.nums] = 1
        self.jours = np.array([d.toordinal() for d in self.dates], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.dates)

    def numeros(self, i: int) -> list[int]:
        return [int(x) for x in self.nums[i]]

    def indice(self, jour: date) -> int:
        return self.dates.index(jour)

    def avant(self, jour: date) -> int:
        """Nombre de tirages strictement antérieurs à ce jour."""
        return int(np.searchsorted(self.jours, jour.toordinal(), side="left"))

    def tranche(self, debut: int, fin: int) -> "HistoriqueED":
        return HistoriqueED(self.dates[debut:fin], self.nums[debut:fin], self.dreams[debut:fin],
                            {k: v[debut:fin] for k, v in self.gains.items()})

    def gain(self, cle: str, i: int) -> float | None:
        v = self.gains.get(cle)
        if v is None or np.isnan(v[i]):
            return None
        return float(v[i])


def charger_historique(cnx: sqlite3.Connection) -> HistoriqueED:
    lignes = cnx.execute("SELECT * FROM ed_tirages ORDER BY date_tirage").fetchall()
    dates = [date.fromisoformat(r["date_tirage"]) for r in lignes]
    nums = [[int(x) for x in r["numeros"].split(",")] for r in lignes]
    dreams = [int(r["dream"]) for r in lignes]
    gains = {}
    for c in [f"{p}{r}" for r in range(1, 7) for p in ("r",)] + \
             [f"g{r}_{z}" for r in range(1, 7) for z in ("fr", "eu")] + ["codes_gagnants", "rapport_codes"]:
        gains[c] = np.array([np.nan if r[c] is None else float(r[c]) for r in lignes], dtype=float)
    return HistoriqueED(dates, np.array(nums).reshape(-1, 6), np.array(dreams), gains)


# --- outils de base ---------------------------------------------------------------------

def valider_grille(numeros, dream: int, regles: ReglesED) -> tuple[list[int], int]:
    nums = sorted(int(n) for n in numeros)
    if len(nums) != regles.numeros_tires or len(set(nums)) != regles.numeros_tires:
        raise ValueError(f"Une grille contient {regles.numeros_tires} numéros différents")
    if any(not 1 <= n <= regles.numeros_total for n in nums):
        raise ValueError(f"Les numéros vont de 1 à {regles.numeros_total}")
    if not 1 <= int(dream) <= regles.dreams_total:
        raise ValueError(f"Le N°Dream va de 1 à {regles.dreams_total}")
    return nums, int(dream)


def onehot(grilles: np.ndarray) -> np.ndarray:
    g = np.asarray(grilles, dtype=np.int64).reshape(len(grilles), -1)
    o = np.zeros((len(g), 41), dtype=np.int16)
    o[np.arange(len(g))[:, None], g] = 1
    return o


def numeros_communs(h: HistoriqueED, grilles: np.ndarray) -> np.ndarray:
    """Matrice (grilles × tirages) du nombre de numéros en commun."""
    if not len(h):
        return np.zeros((len(grilles), 0), dtype=np.int16)
    # produit en virgule flottante (rapide, et exact pour ces petits entiers)
    return (onehot(grilles).astype(np.float32) @ h.onehot.T.astype(np.float32)).astype(np.int16)


def elements_communs(h: HistoriqueED, grilles: np.ndarray, dreams: np.ndarray) -> np.ndarray:
    """Matrice (grilles × tirages) des éléments communs (0 à 7)."""
    n = numeros_communs(h, grilles)
    return n + (np.asarray(dreams).reshape(-1, 1) == h.dreams.reshape(1, -1))


def ages(h: HistoriqueED, reference: date) -> np.ndarray:
    return reference.toordinal() - h.jours


# --- règles de rareté -----------------------------------------------------------------------
#
# Une règle par « case » : nombre de numéros communs (0 à 6) et N°Dream identique ou non.
# Valeur d'une case : None (indifférent), "rejeter", "T4" ou "T5" (le tirage doit avoir au moins
# T4 ou T5 jours), ou un nombre de jours. Chaque case est codée 2 × numéros communs + (même N°Dream).

CASES = [(k, d) for k in range(6, -1, -1) for d in (True, False)]


def ma_methode() -> dict:
    """Méthode d'origine du cahier des charges : 7 et 6 éléments rejetés, 5 éléments seulement après T5 jours,
    4 éléments seulement après T4 jours (éléments = numéros communs + 1 si même N°Dream)."""
    return {(6, True): "rejeter", (6, False): "rejeter", (5, True): "rejeter",
            (5, False): "T5", (4, True): "T5", (4, False): "T4", (3, True): "T4"}


# niveaux d'éléments communs (numéros + 1 si même N°Dream) et leurs cases
NIVEAUX = {7: [(6, True)], 6: [(6, False), (5, True)], 5: [(5, False), (4, True)], 4: [(4, False), (3, True)]}
METHODE_MOYENNE = "Ma méthode (moyenne des vrais tirages)"
REJETS_MOYENNE = (7, 6, 5)
CENTILES_MOYENNE = (10, 90)                 # zone habituelle : 80 % des vrais tirages
MIN_TIRAGES_MOYENNE = 30
SANS_LIMITE = np.iinfo(np.int32).max


def ma_methode_moyenne(rejets=REJETS_MOYENNE) -> dict:
    """« Ma méthode » (2 décembre 2026) : rejet direct aux niveaux `rejets` ; les autres niveaux sont comparés à la
    moyenne des vrais tirages (champ `niveaux` des règles)."""
    return {c: "rejeter" for k in rejets for c in NIVEAUX[k]}


def niveaux_moyenne(rejets=REJETS_MOYENNE) -> tuple:
    """Niveaux comparés à la moyenne : tous ceux qui ne sont pas en rejet direct (7 est toujours rejeté)."""
    rejets = set(rejets or ()) | {7}
    return tuple(k for k in range(6, -1, -1) if k not in rejets)


def nom_niveau_ed(n: int) -> str:
    return f"{n} élément{'s' if n > 1 else ''} commun{'s' if n > 1 else ''}"


@dataclass
class ZonesNiveaux:
    """Pour chaque nombre de tirages connus `fin` : zone habituelle (10e-90e centile) et moyenne, sur les vrais
    tirages d'avant, du nombre d'AUTRES tirages ayant exactement n éléments communs avec eux (n = 0 à 7)."""
    bas: np.ndarray            # (8, len(h) + 1)
    haut: np.ndarray
    moyenne: np.ndarray

    def zone(self, fin: int, n: int) -> tuple:
        return int(self.bas[n, fin]), int(self.haut[n, fin]), float(self.moyenne[n, fin])

    def hors(self, el: np.ndarray, fin: int, niveaux) -> np.ndarray:
        """el : (grilles, fin) éléments communs. Vrai si un niveau est hors de la zone."""
        out = np.zeros(len(el), dtype=bool)
        for n in niveaux:
            c = (el == n).sum(axis=1)
            out |= (c < self.bas[n, fin]) | (c > self.haut[n, fin])
        return out


_CACHE_ZONES: dict = {}


def zones_niveaux(h: "HistoriqueED") -> ZonesNiveaux:
    """Calcul incrémental (un passage) ; mis en cache pour cet historique."""
    cle = (id(h), len(h), h.dates[-1] if len(h) else None)
    if cle in _CACHE_ZONES:
        return _CACHE_ZONES[cle]
    n = len(h)
    bas = np.zeros((8, n + 1), dtype=np.int64)
    haut = np.full((8, n + 1), SANS_LIMITE, dtype=np.int64)
    moy = np.zeros((8, n + 1))
    if n:
        k = elements_depuis_codes(codes_communs(h, h.nums, h.dreams)).astype(np.int64)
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


def _liste_niveaux(n) -> str:
    n = [str(x) for x in n]
    return ", ".join(n[:-1]) + " et " + n[-1] if len(n) > 1 else (n[0] if n else "aucun")


def nom_case(k: int, d: bool) -> str:
    if k == 6 and d:
        return "6 numéros + même N°Dream (grille déjà sortie)"
    return f"{k} bon{'s' if k > 1 else ''} numéro{'s' if k > 1 else ''}" + (" + même N°Dream" if d else
                                                                                  " sans le N°Dream")


@dataclass
class ReglesRarete:
    """Règles de rareté case par case ; les seuils T4 et T5 sont en jours. `niveaux` (facultatif) : nombres
    d'éléments communs dont le nombre de tirages doit rester dans la normale des vrais tirages."""
    seuils: Seuils
    cases: dict | None = None
    niveaux: tuple = ()

    def __post_init__(self):
        if self.cases is None:
            self.cases = ma_methode()
        self.cases = {k: v for k, v in self.cases.items() if v not in (None, "", "indifferent")}

    def jours(self, regle) -> int | None:
        if regle == "T4":
            return int(self.seuils.t4)
        if regle == "T5":
            return int(self.seuils.t5)
        if isinstance(regle, (int, np.integer)):
            return int(regle)
        return None

    def limites(self) -> tuple[np.ndarray, np.ndarray]:
        """(rejet toujours, jours minimum) pour chaque code 0..13."""
        rejet = np.zeros(14, dtype=bool)
        mini = np.zeros(14, dtype=np.int64)
        for (k, d), v in self.cases.items():
            code = 2 * k + int(d)
            if v == "rejeter":
                rejet[code] = True
            else:
                mini[code] = self.jours(v) or 0
        return rejet, mini

    @property
    def actives(self) -> bool:
        return bool(self.cases) or bool(self.niveaux)

    def texte_case(self, k: int, d: bool) -> str:
        v = self.cases.get((k, d))
        if v is None:
            return "indifférent"
        if v == "rejeter":
            return "rejeter"
        return f"seulement avec un tirage d'au moins {self.jours(v)} jours" + (f" ({v})" if v in ("T4", "T5") else "")

    def resume(self) -> list[str]:
        rej = [k for k in range(7, 3, -1) if all(self.cases.get(c) == "rejeter" for c in NIVEAUX[k])]
        dans_rej = {c for k in rej for c in NIVEAUX[k]}
        r = [" ; ".join(f"{n} éléments communs" for n in rej) + " : rejet"] if rej else []
        r += [f"{nom_case(k, d)} : {self.texte_case(k, d)}" for k, d in CASES
              if (k, d) in self.cases and (k, d) not in dans_rej]
        if self.niveaux:
            r.append(_liste_niveaux(self.niveaux)
                     + " éléments communs : nombre de tirages dans la normale des vrais tirages (80 %)")
        return r or ["aucune règle de rareté"]


def codes_communs(h: HistoriqueED, grilles: np.ndarray, dreams: np.ndarray) -> np.ndarray:
    """Matrice (grilles × tirages) : 2 × numéros communs + 1 si même N°Dream (0 à 13)."""
    n = numeros_communs(h, grilles)
    return 2 * n + (np.asarray(dreams).reshape(-1, 1) == h.dreams.reshape(1, -1))


def elements_depuis_codes(codes: np.ndarray) -> np.ndarray:
    return codes // 2 + codes % 2


def bloquants(codes: np.ndarray, age: np.ndarray, rr: ReglesRarete) -> np.ndarray:
    """Tableau booléen : le tirage fait-il rejeter la grille ? (même forme que `codes`)."""
    rejet, mini = rr.limites()
    return rejet[codes] | (age < mini[codes])


def rejet(codes: np.ndarray, age: np.ndarray, rr: ReglesRarete, zn: ZonesNiveaux | None, fin: int) -> np.ndarray:
    """Par grille (codes : grilles × tirages[:fin]) : rejetée par les règles case par case ou, si `rr.niveaux`,
    par la comparaison à la normale des vrais tirages (zones calculées sur les `fin` premiers tirages)."""
    out = bloquants(codes, age, rr).any(axis=1)
    if rr.niveaux and zn is not None:
        out |= zn.hors(elements_depuis_codes(codes), fin, rr.niveaux)
    return out


def regles_par_defaut(regles: ReglesED, reference: date) -> ReglesRarete:
    return ReglesRarete(regles.seuils(reference))


# --- rareté : triplets et paires déjà sortis ---------------------------------------------------

@dataclass
class TablesRarete:
    paires: np.ndarray      # (41, 41) nombre de tirages où chaque paire est sortie
    triplets: np.ndarray    # (41, 41, 41) nombre de tirages où chaque triplet est sorti

    @classmethod
    def depuis(cls, h: HistoriqueED) -> "TablesRarete":
        p = np.zeros((41, 41), dtype=np.int32)
        t = np.zeros((41, 41, 41), dtype=np.int32)
        if len(h):
            o = h.onehot.astype(np.int32)
            p = o.T @ o
            for i, j, k in TRIPLETS_IDX:
                np.add.at(t, (h.nums[:, i], h.nums[:, j], h.nums[:, k]), 1)
        return cls(p, t)

    def mesure(self, grilles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(triplets déjà sortis ensemble, cumul des paires) pour des grilles triées (M × 6)."""
        g = np.sort(np.asarray(grilles, dtype=np.int64).reshape(-1, 6), axis=1)
        tri = np.zeros(len(g), dtype=np.int32)
        for i, j, k in TRIPLETS_IDX:
            tri += self.triplets[g[:, i], g[:, j], g[:, k]] > 0
        pai = np.zeros(len(g), dtype=np.int32)
        for i, j in PAIRES_IDX:
            pai += self.paires[g[:, i], g[:, j]]
        return tri, pai


# --- gains ---------------------------------------------------------------------------------------

def montant(h: HistoriqueED, i: int, rang: int, regles: ReglesED) -> tuple[float, bool]:
    """Gain d'une grille simple au rang donné pour le tirage i : (montant en €, réel ou barème).
    Rangs 1 et 2 : capital équivalent de la rente (mensualité × 12 × années)."""
    jour = h.dates[i]
    reel = h.gain(f"r{rang}", i)
    if reel and reel > 0:
        rente = regles.rente(rang, jour)
        if rente and reel < 1_000_000:   # rapport FDJ = mensualité de la rente
            return reel * 12 * float(rente["annees"]), True
        return reel, True
    return regles.gain_bareme(rang, jour), False


def mensualite(h: HistoriqueED, i: int, rang: int, regles: ReglesED) -> tuple[float, int]:
    rente = regles.rente(rang, h.dates[i])
    reel = h.gain(f"r{rang}", i)
    m = reel if reel and 0 < reel < 1_000_000 else float(rente["mensualite"])
    return m, int(rente["annees"])


def repartition_rangs(nb_numeros: int, nb_dreams: int, bons: int, dream_ok: bool) -> dict[int, int]:
    """Nombre de grilles simples gagnantes à chaque rang, pour une grille (simple ou multiple)
    qui a `bons` numéros parmi les siens et contient ou non le N°Dream tiré."""
    out: dict[int, int] = {}
    for k in range(2, 7):
        n = comb(bons, k) * comb(nb_numeros - bons, 6 - k)
        if not n:
            continue
        if k == 6:
            if dream_ok:
                out[1] = n
            if nb_dreams - int(dream_ok):
                out[2] = n * (nb_dreams - int(dream_ok))
        else:
            out[{5: 3, 4: 4, 3: 5, 2: 6}[k]] = n * nb_dreams
    return out


@dataclass
class LigneGain:
    date_tirage: date
    rangs: dict[int, int]
    gain: float
    reel: bool
    rentes: list[tuple[int, float, int]] = field(default_factory=list)   # (rang, mensualité, années)


@dataclass
class BilanGains:
    nb_tirages: int
    prix: float
    lignes: list[LigneGain]

    @property
    def investi(self) -> float:
        return self.nb_tirages * self.prix

    @property
    def gagne(self) -> float:
        return sum(l.gain for l in self.lignes)

    @property
    def solde(self) -> float:
        return self.gagne - self.investi

    def par_rang(self) -> dict[int, dict]:
        out = {r: {"fois": 0, "tirages": 0, "montant": 0.0} for r in range(1, 7)}
        for l in self.lignes:
            for r, n in l.rangs.items():
                out[r]["fois"] += n
                out[r]["tirages"] += 1
        return out

    def montant_rang(self, h: HistoriqueED, regles: ReglesED) -> dict[int, float]:
        out = {r: 0.0 for r in range(1, 7)}
        for l in self.lignes:
            i = h.indice(l.date_tirage)
            for r, n in l.rangs.items():
                out[r] += n * montant(h, i, r, regles)[0]
        return out

    @property
    def rentes(self) -> list[tuple[date, int, float, int]]:
        return [(l.date_tirage, r, m, a) for l in self.lignes for (r, m, a) in l.rentes]


def gains_historiques(h: HistoriqueED, numeros, dreams, regles: ReglesED,
                      indices: list[int] | None = None) -> BilanGains:
    """Gains qu'une grille (simple ou multiple) aurait obtenus sur les tirages choisis (tous par défaut)."""
    nums = sorted(int(n) for n in numeros)
    drs = sorted({int(d) for d in dreams})
    regles.verifier_multiple(len(nums), len(drs))
    idx = list(range(len(h))) if indices is None else list(indices)
    o = np.zeros(41, dtype=np.int16)
    o[nums] = 1
    bons = (h.onehot @ o) if len(h) else np.zeros(0)
    lignes = []
    for i in idx:
        rep = repartition_rangs(len(nums), len(drs), int(bons[i]), int(h.dreams[i]) in drs)
        if not rep:
            continue
        total, reel, rentes = 0.0, True, []
        for r, n in rep.items():
            m, est_reel = montant(h, i, r, regles)
            total += n * m
            reel = reel and est_reel
            if regles.est_rente(r):
                mens, ans = mensualite(h, i, r, regles)
                rentes += [(r, mens, ans)] * n
        lignes.append(LigneGain(h.dates[i], rep, total, reel, rentes))
    return BilanGains(len(idx), regles.prix(len(nums), len(drs)), lignes)


# --- analyse d'une grille (section 6.2) ---------------------------------------------------------

@dataclass
class Correspondance:
    date_tirage: date
    age: int
    communs: list[int]
    dream_identique: bool
    elements: int
    bloquant: bool


@dataclass
class AnalyseED:
    numeros: list[int]
    dream: int
    reference: date
    regles_rarete: ReglesRarete
    nb_tirages: int
    premier: date | None
    dernier: date | None
    comptes: list[int]                           # nombre de tirages à 0..7 éléments communs
    par_niveau: dict[int, list[Correspondance]]  # 7..3, du plus récent au plus ancien
    bilan: BilanGains
    triplets: int
    paires: int
    niveaux: list = field(default_factory=list)

    @property
    def bloquantes(self) -> list[Correspondance]:
        return [c for k in sorted(self.par_niveau, reverse=True) for c in self.par_niveau[k] if c.bloquant]

    @property
    def valide(self) -> bool:
        return not self.bloquantes and all(v.ok for v in self.niveaux)

    @property
    def max_communs(self) -> int:
        return max([k for k in range(8) if self.comptes[k]], default=0)

    @property
    def plus_recent_3(self) -> Correspondance | None:
        tous = [c for k in self.par_niveau if k >= 3 for c in self.par_niveau[k]]
        return max(tous, key=lambda c: c.date_tirage) if tous else None

    def raison(self) -> str:
        b = self.bloquantes
        hors = [v for v in self.niveaux if not v.ok]
        if not b and hors:
            v = hors[0]
            t = (f"{v.nombre} tirage(s) à {nom_niveau_ed(v.niveau)}, hors de la normale des vrais tirages "
                 f"({v.bas} à {v.haut})")
            if len(hors) > 1:
                t += " ; aussi hors normale : " + ", ".join(f"{nom_niveau_ed(x.niveau)} ({x.nombre})" for x in hors[1:])
            return t
        if not b and self.niveaux:
            return ("aucun tirage passé ne la fait rejeter, et les tirages à "
                    + _liste_niveaux([v.niveau for v in self.niveaux])
                    + " éléments communs sont tous dans la normale des vrais tirages")
        if not b:
            return "aucun tirage passé ne la fait rejeter" if self.regles_rarete.actives else \
                "aucune règle de rareté activée"
        c = b[0]
        k = len(c.communs)
        if k == 6 and c.dream_identique:
            return f"identique au tirage du {c.date_tirage:%d/%m/%Y}"
        regle = self.regles_rarete.cases.get((k, c.dream_identique))
        jours = self.regles_rarete.jours(regle)
        txt = (f"{k} bons numéros{' + même N°Dream' if c.dream_identique else ''} avec le tirage du "
               f"{c.date_tirage:%d/%m/%Y} ({c.age} jours")
        txt += f", il en faudrait {jours})" if jours else ")"
        autres = [x for x in b if x is not c]
        if autres:
            txt += f" et {len(autres)} autre(s) tirage(s) bloquant(s)"
        return txt


def analyser_grille(h: HistoriqueED, numeros, dream: int, regles: ReglesED,
                    reference: date | None = None, rr: ReglesRarete | None = None,
                    tables: TablesRarete | None = None) -> AnalyseED:
    nums, dream = valider_grille(numeros, dream, regles)
    reference = reference or (regles.prochain_jour_de_tirage(h.dates[-1], inclus=False) if len(h)
                              else regles.date_debut)
    rr = rr or regles_par_defaut(regles, reference)
    codes = codes_communs(h, np.array([nums]), np.array([dream]))[0] if len(h) else np.zeros(0, dtype=int)
    c = elements_depuis_codes(codes)
    a = ages(h, reference)
    bl = bloquants(codes, a, rr)
    s = set(nums)
    par_niveau: dict[int, list[Correspondance]] = {k: [] for k in range(7, -1, -1)}
    for i in np.arange(len(c))[::-1]:
        i = int(i)
        par_niveau[int(c[i])].append(Correspondance(
            h.dates[i], int(a[i]), sorted(s & set(h.numeros(i))), int(h.dreams[i]) == dream, int(c[i]), bool(bl[i])))
    tables = tables or TablesRarete.depuis(h)
    tri, pai = tables.mesure(np.array([nums]))
    niveaux = []
    if rr.niveaux and len(h):
        zn = zones_niveaux(h)
        for n in rr.niveaux:
            b, ht, m = zn.zone(len(h), n)
            niveaux.append(VerdictNiveau(n, int((c == n).sum()), b, ht, m))
    return AnalyseED(nums, dream, reference, rr, len(h), h.dates[0] if len(h) else None,
                     h.dates[-1] if len(h) else None, [int((c == k).sum()) for k in range(8)], par_niveau,
                     gains_historiques(h, nums, [dream], regles), int(tri[0]), int(pai[0]), niveaux)


def grilles_valides(h: HistoriqueED, grilles: np.ndarray, dreams: np.ndarray, rr: ReglesRarete,
                    reference: date, morceau: int = 20000) -> np.ndarray:
    """Booléen par grille : aucune grille bloquée par un tirage de l'historique."""
    ok = np.ones(len(grilles), dtype=bool)
    a = ages(h, reference)
    zn = zones_niveaux(h) if rr.niveaux and len(h) else None
    for d in range(0, len(grilles), morceau):
        c = codes_communs(h, grilles[d:d + morceau], dreams[d:d + morceau])
        ok[d:d + morceau] = ~rejet(c, a[None, :], rr, zn, len(h))
    return ok


def variantes_proches(h: HistoriqueED, numeros, dream: int, regles: ReglesED, rr: ReglesRarete,
                      reference: date, nombre: int = 3, tables: TablesRarete | None = None) -> list[dict]:
    """Variantes valides les plus proches : un numéro changé (ou le N°Dream), sinon deux numéros."""
    nums = sorted(int(n) for n in numeros)
    autres = [n for n in range(1, regles.numeros_total + 1) if n not in nums]
    tables = tables or TablesRarete.depuis(h)
    for nb_changes in (1, 2):
        cands, drs, desc = [], [], []
        for retires in combinations(nums, nb_changes):
            gardes = [n for n in nums if n not in retires]
            for ajoutes in combinations(autres, nb_changes):
                cands.append(sorted(gardes + list(ajoutes)))
                drs.append(dream)
                desc.append((list(retires), list(ajoutes), None))
        if nb_changes == 1:
            for d in range(1, regles.dreams_total + 1):
                if d != dream:
                    cands.append(nums)
                    drs.append(d)
                    desc.append(([], [], d))
        g, dr = np.array(cands), np.array(drs)
        ok = grilles_valides(h, g, dr, rr, reference)
        if ok.any():
            tri, pai = tables.mesure(g)
            idx = [i for i in np.lexsort((pai, tri)) if ok[i]][:nombre]
            return [{"numeros": [int(x) for x in g[i]], "dream": int(dr[i]), "retires": desc[i][0],
                     "ajoutes": desc[i][1], "dream_change": desc[i][2] is not None,
                     "triplets": int(tri[i]), "paires": int(pai[i])} for i in idx]
    return []


# --- rétro-test (section 6.3) ------------------------------------------------------------------

@dataclass
class LigneRetro:
    date_tirage: date
    numeros: list[int]
    dream: int
    nb_avant: int
    seuils: Seuils
    valide: bool
    max_communs: int
    bloquants: list[tuple[date, int, int]]     # (date, éléments communs, âge en jours)
    nb_3: int


def retro_test(h: HistoriqueED, regles: ReglesED, debut: date, fin: date,
               options: dict | None = None) -> list[LigneRetro]:
    """Applique la méthode à chaque tirage réel de la période, avec les seuils calculés à sa date
    et uniquement les tirages qui le précèdent. `options` : {"seuils": paramètres de regles.seuils,
    "cases": règles par case (par défaut la méthode d'origine)}."""
    options = dict(options or {})
    params_seuils = dict(options.get("seuils") or {})
    cases = options.get("cases")
    niveaux = tuple(options.get("niveaux") or ())
    zn = zones_niveaux(h) if niveaux else None
    lignes = []
    for i, d in enumerate(h.dates):
        if not debut <= d <= fin:
            continue
        s = regles.seuils(d, **params_seuils)
        rr = ReglesRarete(s, None if cases is None else dict(cases), niveaux)
        if i == 0:
            lignes.append(LigneRetro(d, h.numeros(i), int(h.dreams[i]), 0, s, True, 0, [], 0))
            continue
        prev = h.tranche(0, i)
        codes = codes_communs(prev, h.nums[i:i + 1], h.dreams[i:i + 1])[0]
        c = elements_depuis_codes(codes)
        a = ages(prev, d)
        bl = bloquants(codes, a, rr)
        liste = [(prev.dates[j], int(c[j]), int(a[j])) for j in np.nonzero(bl)[0][::-1]]
        hors = bool(zn.hors(c[None, :], i, niveaux)[0]) if zn is not None else False
        lignes.append(LigneRetro(d, h.numeros(i), int(h.dreams[i]), i, s, not liste and not hors, int(c.max()), liste,
                                 int((c == 3).sum())))
    return lignes
