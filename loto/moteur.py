"""Moteur de calcul du Loto.

Une grille compte 6 éléments : 5 numéros (1 à 49) et 1 Numéro Chance (1 à 10). Les éléments communs entre
une grille et un tirage = numéros en commun (0 à 5) + Chance commune (0 ou 1), total 0 à 6.

Chaque tirage est codé sur 60 cases : case n (1 à 49) pour le numéro n, case 49 + c (50 à 59) pour la Chance c.
Le même codage tient dans un entier de 64 bits (un bit par élément) : l'intersection d'une grille et d'un tirage
s'obtient d'un seul « et » binaire, ce qui permet de regrouper les tirages par sous-ensemble de 4 éléments.

Méthode de rareté (cahier des charges, section 4), pour un tirage visé T (seuls les tirages avant T comptent) :
  - 6 ou 5 éléments communs avec un tirage passé : rejet ;
  - 4 éléments communs : les tirages sont regroupés par sous-ensemble identique de 4 éléments :
      1 sortie : acceptée seulement si elle tombe dans la fenêtre C ;
      2 sorties : acceptées seulement si l'une est dans A et l'autre dans B (dans un ordre ou dans l'autre) ;
      3 sorties ou plus : rejet.
Les fenêtres et la tolérance viennent de config/loto.yaml.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import combinations
from math import comb
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import COMBOS, Fenetre, ReglesLoto, moins, nom_combo
from .db import COLONNES_GAINS, liste

TAILLE = 60                                       # cases 1..49 numéros, 50..59 Chance
PAIRES_IDX = list(combinations(range(6), 2))      # 15 paires d'éléments d'une grille de 6
TRIPLETS_IDX = list(combinations(range(6), 3))    # 20 triplets


def case_chance(c) -> int:
    return 49 + int(c)


def nom_element(e: int) -> str:
    return f"C{e - 49}" if e >= 50 else str(e)


# --- historique ------------------------------------------------------------------------

@dataclass
class HistoriqueLoto:
    """Tirages du format actuel (5/49 + Chance), du plus ancien au plus récent."""
    dates: list
    nums: np.ndarray                 # (N, 5) numéros triés
    chances: np.ndarray              # (N,)
    types: Optional[list] = None     # normal, super, grand
    second: Optional[np.ndarray] = None   # (N, 5), 0 si pas de 2nd tirage
    gains: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.dates)
        self.nums = np.asarray(self.nums, dtype=np.int16).reshape(-1, 5)
        self.chances = np.asarray(self.chances, dtype=np.int16).reshape(-1)
        self.types = list(self.types) if self.types is not None else ["normal"] * n
        self.second = np.zeros((n, 5), dtype=np.int16) if self.second is None else \
            np.asarray(self.second, dtype=np.int16).reshape(-1, 5)
        self.elements = np.concatenate([self.nums, (self.chances + 49)[:, None]], axis=1).astype(np.int64) \
            if n else np.zeros((0, 6), dtype=np.int64)
        self.onehot = np.zeros((n, TAILLE), dtype=np.int16)
        if n:
            self.onehot[np.arange(n)[:, None], self.elements] = 1
        self.onehot_f = self.onehot.astype(np.float32)
        self.bits = masques(self.elements)
        self.jours = np.array([d.toordinal() for d in self.dates], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.dates)

    def numeros(self, i: int) -> List[int]:
        return [int(x) for x in self.nums[i]]

    def chance(self, i: int) -> int:
        return int(self.chances[i])

    def second_de(self, i: int) -> List[int]:
        return [int(x) for x in self.second[i] if x]

    def indice(self, jour: date, typ: str = "normal") -> int:
        for i, d in enumerate(self.dates):
            if d == jour and self.types[i] == typ:
                return i
        return self.dates.index(jour)

    def avant(self, jour: date) -> int:
        """Nombre de tirages strictement antérieurs à ce jour."""
        return int(np.searchsorted(self.jours, jour.toordinal(), side="left"))

    def tranche(self, debut: int, fin: int) -> "HistoriqueLoto":
        return HistoriqueLoto(self.dates[debut:fin], self.nums[debut:fin], self.chances[debut:fin],
                              self.types[debut:fin], self.second[debut:fin],
                              {k: v[debut:fin] for k, v in self.gains.items()})

    def gain(self, cle: str, i: int) -> Optional[float]:
        v = self.gains.get(cle)
        if v is None or np.isnan(v[i]):
            return None
        return float(v[i])

    def normaux(self) -> List[int]:
        return [i for i, t in enumerate(self.types) if t == "normal"]

    def sans_seconds(self) -> "HistoriqueLoto":
        """Retire les lignes « 2nd tirage » ajoutées par avec_seconds (gains, statistiques)."""
        if TYPE_SECOND not in self.types:
            return self
        idx = [i for i, t in enumerate(self.types) if t != TYPE_SECOND]
        return HistoriqueLoto([self.dates[i] for i in idx], self.nums[idx], self.chances[idx],
                              [self.types[i] for i in idx], self.second[idx],
                              {k: v[idx] for k, v in self.gains.items()})


TYPE_SECOND = "2nd tirage"
_CACHE_SECONDS: Dict[tuple, "HistoriqueLoto"] = {}


def avec_seconds(h: HistoriqueLoto) -> HistoriqueLoto:
    """Historique où chaque 2nd tirage (depuis le 04/11/2019) devient une ligne de plus, juste après le tirage
    principal du même jour : 5 numéros et pas de Chance (case 0, qu'aucune grille ne contient). Une grille peut
    donc avoir au plus 5 éléments communs avec un 2nd tirage (ses 5 numéros)."""
    if TYPE_SECOND in h.types or not len(h):
        return h
    cle = (id(h), len(h), h.dates[-1], int(h.second.astype(bool).sum()))
    if cle in _CACHE_SECONDS:
        return _CACHE_SECONDS[cle]
    lignes = []
    for i in range(len(h)):
        lignes.append((h.dates[i], 0, i, None))
        if h.second[i].any():
            lignes.append((h.dates[i], 1, i, np.sort(h.second[i])))
    lignes.sort(key=lambda x: (x[0], x[1], x[2]))
    dates = [l[0] for l in lignes]
    nums = np.array([h.nums[l[2]] if l[3] is None else l[3] for l in lignes], dtype=np.int16).reshape(-1, 5)
    ch = np.array([h.chances[l[2]] if l[3] is None else -49 for l in lignes], dtype=np.int16)
    types = [h.types[l[2]] if l[3] is None else TYPE_SECOND for l in lignes]
    sec = np.array([h.second[l[2]] if l[3] is None else np.zeros(5) for l in lignes], dtype=np.int16).reshape(-1, 5)
    gains = {k: np.array([v[l[2]] if l[3] is None else np.nan for l in lignes], dtype=float) for k, v in h.gains.items()}
    hm = HistoriqueLoto(dates, nums, ch, types, sec, gains)
    if len(_CACHE_SECONDS) > 8:
        _CACHE_SECONDS.clear()
    _CACHE_SECONDS[cle] = hm
    return hm


def hist_methode(h: HistoriqueLoto, rm: Optional["ReglesMethode"]) -> HistoriqueLoto:
    """Historique utilisé par la méthode et les éléments communs : 2nd tirages compris si la case est cochée."""
    return avec_seconds(h) if rm is not None and getattr(rm, "seconds", False) else h


def charger_historique(cnx: sqlite3.Connection, regles: Optional[ReglesLoto] = None,
                       inclure_speciaux: bool = False) -> HistoriqueLoto:
    """Tirages du format actuel. Super Loto et Grand Loto seulement si inclure_speciaux (exclus par défaut)."""
    types = ("normal", "super", "grand") if inclure_speciaux else ("normal",)
    debut = regles.date_debut.isoformat() if regles else "2008-10-06"
    lignes = cnx.execute(
        f"SELECT * FROM loto_tirages WHERE format = '5/49' AND date_tirage >= ? "
        f"AND type IN ({','.join('?' * len(types))}) ORDER BY date_tirage, type", (debut, *types)).fetchall()
    dates = [date.fromisoformat(r["date_tirage"]) for r in lignes]
    nums = [liste(r["numeros"]) for r in lignes]
    ch = [int(r["chance"]) for r in lignes]
    sec = [(liste(r["second"]) + [0] * 5)[:5] for r in lignes]
    gains = {c: np.array([np.nan if r[c] is None else float(r[c]) for r in lignes], dtype=float)
             for c in COLONNES_GAINS}
    return HistoriqueLoto(dates, np.array(nums, dtype=np.int16).reshape(-1, 5), np.array(ch, dtype=np.int16),
                          [r["type"] for r in lignes], np.array(sec, dtype=np.int16).reshape(-1, 5), gains)


def historique_depuis_lignes(lignes) -> HistoriqueLoto:
    """lignes : [(date, [5 numéros], chance), ...] (tests et études)."""
    lignes = sorted(lignes, key=lambda x: x[0])
    return HistoriqueLoto([l[0] for l in lignes], np.array([sorted(l[1]) for l in lignes]).reshape(-1, 5),
                          np.array([int(l[2]) for l in lignes]))


# --- outils de base ---------------------------------------------------------------------

def valider_grille(numeros, chance, regles: ReglesLoto) -> Tuple[List[int], int]:
    nums = sorted(int(n) for n in numeros)
    if len(nums) != regles.numeros_tires or len(set(nums)) != regles.numeros_tires:
        raise ValueError(f"Une grille contient {regles.numeros_tires} numéros différents")
    if any(not 1 <= n <= regles.numeros_total for n in nums):
        raise ValueError(f"Les numéros vont de 1 à {regles.numeros_total}")
    c = int(chance)
    if not 1 <= c <= regles.chance_total:
        raise ValueError(f"Le Numéro Chance va de 1 à {regles.chance_total}")
    return nums, c


def elements_grilles(grilles, chances) -> np.ndarray:
    """(n, 6) : 5 numéros triés + case de la Chance."""
    g = np.sort(np.asarray(grilles, dtype=np.int64).reshape(-1, 5), axis=1)
    c = np.asarray(chances, dtype=np.int64).reshape(-1) + 49
    return np.concatenate([g, c[:, None]], axis=1)


def masques(elements: np.ndarray) -> np.ndarray:
    """Un entier de 64 bits par ligne : bit e allumé pour chaque élément e."""
    e = np.asarray(elements, dtype=np.uint64).reshape(len(elements), -1)
    out = np.zeros(len(e), dtype=np.uint64)
    for j in range(e.shape[1]):
        out |= np.left_shift(np.uint64(1), e[:, j])
    return out


def onehot(elements: np.ndarray) -> np.ndarray:
    e = np.asarray(elements, dtype=np.int64).reshape(len(elements), -1)
    o = np.zeros((len(e), TAILLE), dtype=np.float32)
    if len(e):
        o[np.arange(len(e))[:, None], e] = 1
    return o


def elements_communs(h: HistoriqueLoto, elems: np.ndarray, fin: Optional[int] = None) -> np.ndarray:
    """Matrice (grilles × tirages[:fin]) du nombre d'éléments en commun (0 à 6)."""
    fin = len(h) if fin is None else fin
    if not fin:
        return np.zeros((len(elems), 0), dtype=np.int16)
    return np.rint(onehot(elems) @ h.onehot_f[:fin].T).astype(np.int16)


def codes_communs(h: HistoriqueLoto, elems: np.ndarray, fin: Optional[int] = None) -> np.ndarray:
    """Matrice (grilles × tirages) : 2 × numéros communs + Chance commune (0 à 11)."""
    fin = len(h) if fin is None else fin
    if not fin:
        return np.zeros((len(elems), 0), dtype=np.int16)
    e = np.asarray(elems, dtype=np.int64).reshape(-1, 6)
    k = np.rint(onehot(e[:, :5]) @ h.onehot_f[:fin].T).astype(np.int16)
    c = (e[:, 5][:, None] == h.elements[:fin, 5][None, :]).astype(np.int16)
    return 2 * k + c


def ages(h: HistoriqueLoto, reference: date) -> np.ndarray:
    return reference.toordinal() - h.jours


# --- méthode de rareté --------------------------------------------------------------------

NIVEAUX_MOYENNE = (4, 3, 2, 1, 0)
CENTILES_MOYENNE = (10, 90)                # zone habituelle : 80 % des vrais tirages
MIN_TIRAGES_MOYENNE = 30                   # en dessous, pas assez de tirages : aucune contrainte


def nom_niveau(n: int) -> str:
    return f"{n} élément{'s' if n > 1 else ''} commun{'s' if n > 1 else ''}"


def texte_niveaux(niv) -> str:
    n = [str(x) for x in sorted(niv, reverse=True)]
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " et " + n[-1]


@dataclass
class ZonesNiveaux:
    """Pour chaque nombre de tirages connus `fin` : zone habituelle (10e-90e centile) et moyenne, sur les vrais
    tirages normaux d'avant, du nombre d'AUTRES tirages ayant exactement n éléments communs avec eux."""
    bas: np.ndarray            # (7, len(h) + 1)
    haut: np.ndarray
    moyenne: np.ndarray
    nb: np.ndarray             # (len(h) + 1,) tirages normaux mesurés

    def zone(self, fin: int, n: int) -> Tuple[int, int, float]:
        return int(self.bas[n, fin]), int(self.haut[n, fin]), float(self.moyenne[n, fin])


_CACHE_ZONES: Dict[tuple, ZonesNiveaux] = {}


def zones_niveaux(h: "HistoriqueLoto") -> ZonesNiveaux:
    """Calcul incrémental (un passage sur l'historique) ; mis en cache pour cet historique."""
    cle = (id(h), len(h), h.dates[-1] if len(h) else None, tuple(h.types[-3:]))
    if cle in _CACHE_ZONES:
        return _CACHE_ZONES[cle]
    n = len(h)
    big = np.iinfo(np.int32).max
    bas = np.zeros((7, n + 1), dtype=np.int64)
    haut = np.full((7, n + 1), big, dtype=np.int64)
    moy = np.zeros((7, n + 1))
    nb = np.zeros(n + 1, dtype=np.int64)
    if n:
        k = elements_communs(h, h.elements).astype(np.int64)
        normal = np.array([t == "normal" for t in h.types])
        cnt = np.zeros((n, 7), dtype=np.int64)
        for fin in range(1, n + 1):
            j = fin - 1                                   # nouveau tirage connu
            if j:
                cnt[np.arange(j), k[:j, j]] += 1
                cnt[j] = np.bincount(k[j, :j], minlength=7)
            sel = cnt[:fin][normal[:fin]]
            nb[fin] = len(sel)
            if len(sel) >= MIN_TIRAGES_MOYENNE:
                q = np.percentile(sel, CENTILES_MOYENNE, axis=0)
                bas[:, fin] = np.floor(q[0]).astype(np.int64)
                haut[:, fin] = np.ceil(q[1]).astype(np.int64)
                moy[:, fin] = sel.mean(axis=0)
    z = ZonesNiveaux(bas, haut, moy, nb)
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
        if self.haut >= np.iinfo(np.int32).max:
            return f"{self.nombre} tirage(s) : pas assez de tirages pour une moyenne, accepté"
        moy = f"{self.moyenne:.1f}".replace(".", ",")
        return (f"{self.nombre} tirage(s) ; normale de {self.bas} à {self.haut} (moyenne {moy}) : "
                + ("dans la normale" if self.ok else "hors de la normale, rejet"))

@dataclass
class ReglesMethode:
    """Paramètres de la méthode (fenêtres A, B, C et tolérance en jours)."""
    fenetres: Dict[str, Fenetre]
    tolerance: int = 0
    rejet_k: Tuple[int, ...] = (6, 5)       # () = indifférent
    regle1: str = "fenetre"                 # 1 sortie : fenetre (C), rejet ou indifferent
    regle2: str = "fenetres"                # 2 sorties : fenetres (A et B), rejet ou indifferent
    regle3: str = "rejet"                   # 3 sorties ou plus : rejet ou indifferent
    mode: str = "fenetres"                  # 4 éléments et moins : fenetres (cahier), moyenne, indifferent
    niveaux: Tuple[int, ...] = NIVEAUX_MOYENNE   # mode moyenne : niveaux comparés aux vrais tirages
    seconds: bool = False                   # compter aussi les 2nd tirages (« Ma méthode » : oui)

    @classmethod
    def depuis(cls, regles: ReglesLoto, tolerance: Optional[int] = None, mode: Optional[str] = None,
               seconds: Optional[bool] = None) -> "ReglesMethode":
        """« Ma méthode » telle que décrite dans config/loto.yaml (mode moyenne par défaut depuis le 02/12/2026 ;
        mode="fenetres" donne la règle d'origine du cahier des charges)."""
        r = regles.brut["rarete"]
        rk = tuple(int(x) for x in r.get("rejet_k", [6, 5]))
        k4 = r.get("k4") or {}
        g = lambda cle, defaut: str((k4.get(cle) or {}).get("regle", defaut))
        niv = tuple(int(x) for x in r.get("niveaux_moyenne", NIVEAUX_MOYENNE))
        return cls(regles.fenetres(), regles.tolerance if tolerance is None else int(tolerance), rk,
                   g("une_occurrence", "fenetre"), g("deux_occurrences", "fenetres"), g("trois_ou_plus", "rejet"),
                   str(mode or r.get("mode", "fenetres")), niv,
                   bool(r.get("compter_seconds", True) if seconds is None else seconds))

    @property
    def fenetres_actives(self) -> bool:
        return self.mode == "fenetres" and any(r != "indifferent" for r in (self.regle1, self.regle2, self.regle3))

    @property
    def moyenne_active(self) -> bool:
        return self.mode == "moyenne" and bool(self.niveaux)

    @property
    def actives(self) -> bool:
        return bool(self.rejet_k) or self.fenetres_actives or self.moyenne_active

    def resume(self, T: Optional[date] = None) -> List[str]:
        out = [("Rejet si " + " ou ".join(f"{k}" for k in sorted(self.rejet_k, reverse=True)) +
                " éléments communs avec un tirage passé") if self.rejet_k else "6 ou 5 éléments communs : indifférent"]
        if self.seconds:
            out.append("2nd tirages comptés comme des tirages de plus (5 numéros, sans Chance)")
        if self.mode == "indifferent":
            return out + ["4 éléments et moins : indifférent"]
        if self.mode == "moyenne":
            return out + [f"{texte_niveaux(self.niveaux)} éléments communs : le nombre de tirages passés doit "
                          "être dans la zone où tombent 80 % des vrais tirages"
                          + (f" (calculée sur les tirages d'avant le {T:%d/%m/%Y})" if T else "")]
        t = self.textes(T)
        out.append("4 éléments, 1 sortie : " + {"fenetre": f"acceptée seulement dans la fenêtre C ({t['C']})",
                                                 "rejet": "rejet", "indifferent": "indifférent"}[self.regle1])
        out.append("4 éléments, 2 sorties : " + {"fenetres": f"acceptées seulement si une dans A ({t['A']}) "
                                                             f"et une dans B ({t['B']})",
                                                 "rejet": "rejet", "indifferent": "indifférent"}[self.regle2])
        out.append("4 éléments, 3 sorties ou plus : " + {"rejet": "rejet", "indifferent": "indifférent"}[self.regle3])
        if self.tolerance:
            out.append(f"Tolérance des fenêtres : {self.tolerance} jours de chaque côté")
        return out

    def bornes(self, T: date) -> Dict[str, Tuple[date, date]]:
        return {n: f.bornes(T, self.tolerance) for n, f in self.fenetres.items()}

    def dans(self, T: date, jours: np.ndarray) -> Dict[str, np.ndarray]:
        """Pour des jours (ordinaux), appartenance aux fenêtres A, B, C (bornes incluses)."""
        out = {}
        for n, (a, b) in self.bornes(T).items():
            out[n] = (jours >= a.toordinal()) & (jours <= b.toordinal())
        return out

    def textes(self, T: Optional[date] = None) -> Dict[str, str]:
        out = {}
        for n, f in self.fenetres.items():
            t = f.texte()
            if T is not None:
                a, b = f.bornes(T, self.tolerance)
                t += f" : du {a:%d/%m/%Y} au {b:%d/%m/%Y}"
            out[n] = t
        return out

    def tronquee(self, T: date, premier: Optional[date]) -> bool:
        """Vrai si la fenêtre la plus ancienne commence avant le premier tirage disponible."""
        if not self.fenetres_actives:
            return False
        if premier is None:
            return True
        plus_ancienne = min(a for a, _ in self.bornes(T).values())
        return plus_ancienne < premier


def _regle(regle: str, condition):
    if regle == "indifferent":
        return np.ones_like(condition, dtype=bool)
    if regle == "rejet":
        return np.zeros_like(condition, dtype=bool)
    return condition


def _verdict_groupes(n: np.ndarray, inA1, inB1, inC1, inA2, inB2, rm: "ReglesMethode") -> np.ndarray:
    """Verdict de chaque sous-ensemble de 4 éléments selon son nombre de sorties."""
    deux = (inA1 & inB2) | (inA2 & inB1)
    v1 = _regle(rm.regle1, inC1)
    v2 = _regle(rm.regle2, deux)
    v3 = _regle(rm.regle3, np.zeros_like(inC1, dtype=bool))
    return np.where(n == 1, v1, np.where(n == 2, v2, v3))


def evaluer(h: HistoriqueLoto, elems: np.ndarray, T: date, rm: ReglesMethode,
            morceau: int = 20000) -> np.ndarray:
    """Booléen par grille : acceptée par la méthode de rareté pour le tirage visé T (tirages avant T seulement).
    Calcul vectorisé : produit de matrices pour compter les éléments communs, « et » binaire pour regrouper
    les tirages à 4 éléments par sous-ensemble identique."""
    elems = np.asarray(elems, dtype=np.int64).reshape(-1, 6)
    h = hist_methode(h, rm)
    fin = h.avant(T)
    ok = np.ones(len(elems), dtype=bool)
    if not fin or not len(elems) or not rm.actives:
        return ok
    fen = rm.dans(T, h.jours[:fin])
    rejet_k = list(rm.rejet_k)
    zn = zones_niveaux(h) if rm.moyenne_active else None
    for d in range(0, len(elems), morceau):
        e = elems[d:d + morceau]
        k = elements_communs(h, e, fin)
        loc = ~np.isin(k, rejet_k).any(axis=1) if rejet_k else np.ones(len(e), dtype=bool)
        if zn is not None:
            for niv in rm.niveaux:
                c = (k == niv).sum(axis=1)
                loc &= (c >= zn.bas[niv, fin]) & (c <= zn.haut[niv, fin])
        gi, ti = np.nonzero(k == 4) if rm.fenetres_actives else ((), ())
        if len(gi):
            inter = masques(e)[gi] & h.bits[ti]
            ordre = np.lexsort((ti, inter, gi))
            gi, ti, inter = gi[ordre], ti[ordre], inter[ordre]
            nouveau = np.ones(len(gi), dtype=bool)
            nouveau[1:] = (gi[1:] != gi[:-1]) | (inter[1:] != inter[:-1])
            debuts = np.nonzero(nouveau)[0]
            n = np.diff(np.append(debuts, len(gi)))
            t1 = ti[debuts]
            t2 = ti[np.minimum(debuts + 1, len(gi) - 1)]
            v = _verdict_groupes(n, fen["A"][t1], fen["B"][t1], fen["C"][t1], fen["A"][t2], fen["B"][t2], rm)
            mauvais = np.unique(gi[debuts[~v]])
            loc[mauvais] = False
        ok[d:d + morceau] = loc
    return ok


def evaluer_reference(h: HistoriqueLoto, numeros, chance, T: date, rm: ReglesMethode) -> bool:
    """Version simple, tirage par tirage (sert de contrôle à la version vectorisée)."""
    g = set(int(n) for n in numeros) | {case_chance(chance)}
    h = hist_methode(h, rm)
    fen = rm.bornes(T)
    groupes: Dict[frozenset, list] = {}
    for i in range(len(h)):
        if h.dates[i] >= T:
            break
        s = g & set(int(x) for x in h.elements[i])
        if len(s) in rm.rejet_k:
            return False
        if len(s) == 4:
            groupes.setdefault(frozenset(s), []).append(h.dates[i])
    for ds in groupes.values():
        if not _explication(ds, [_fen_de(T, rm, d) for d in ds], rm)[0]:
            return False
    return True


# --- repères des 3 éléments communs ----------------------------------------------------------

def mesures_trois(h: HistoriqueLoto, elems: np.ndarray, T: date, morceau: int = 20000) -> Tuple[np.ndarray, np.ndarray]:
    """(nombre de tirages avant T ayant EXACTEMENT 3 éléments communs, âge en jours du plus récent ;
    -1 s'il n'y en a aucun)."""
    elems = np.asarray(elems, dtype=np.int64).reshape(-1, 6)
    fin = h.avant(T)
    nb = np.zeros(len(elems), dtype=np.int32)
    age = np.full(len(elems), -1, dtype=np.int64)
    if not fin:
        return nb, age
    a = ages(h, T)[:fin]
    for d in range(0, len(elems), morceau):
        k = elements_communs(h, elems[d:d + morceau], fin) == 3
        nb[d:d + morceau] = k.sum(axis=1)
        plus_recent = np.where(k.any(axis=1), fin - 1 - np.argmax(k[:, ::-1], axis=1), -1)
        age[d:d + morceau] = np.where(plus_recent >= 0, a[np.maximum(plus_recent, 0)], -1)
    return nb, age


def grilles_hasard(n: int, graine: int = 12345, regles: Optional[ReglesLoto] = None) -> np.ndarray:
    """n grilles tirées au hasard (éléments, forme (n, 6))."""
    total = regles.numeros_total if regles else 49
    nc = regles.chance_total if regles else 10
    rng = np.random.default_rng(graine)
    g = np.argsort(rng.random((n, total)), axis=1)[:, :5] + 1
    c = rng.integers(1, nc + 1, size=n)
    return elements_grilles(g, c)


def calculer_reperes(h: HistoriqueLoto, regles: ReglesLoto, T: Optional[date] = None,
                     n: Optional[int] = None, graine: Optional[int] = None) -> dict:
    """Repères des filtres « 3 éléments communs », calculés sur des grilles au hasard (jamais écrits en dur)."""
    T = T or reference_par_defaut(h, regles)
    n = int(n or regles.brut["etude"]["grilles_reperes"])
    graine = int(graine if graine is not None else regles.brut["etude"]["graine"])
    bande = float(regles.brut["trois_elements"]["bande_ecarts_types"])
    mois = int(regles.brut["trois_elements"]["anciennete_mois"])
    g = grilles_hasard(n, graine, regles)
    nb, age = mesures_trois(h, g, T)
    moy, et = float(nb.mean()), float(nb.std())
    bas, haut = int(np.ceil(moy - bande * et)), int(np.floor(moy + bande * et))
    seuil_j = T.toordinal() - moins(T, 0, mois).toordinal()
    return {"reference": T.isoformat(), "nb_grilles": n, "nb_tirages": int(h.avant(T)),
            "moyenne": round(moy, 2), "ecart_type": round(et, 2), "bande": bande,
            "min_bande": bas, "max_bande": haut,
            "part_bande": round(float(((nb >= bas) & (nb <= haut)).mean()) * 100, 1),
            "anciennete_mois": mois, "anciennete_jours": int(seuil_j),
            "part_anciennete": round(float(((age < 0) | (age >= seuil_j)).mean()) * 100, 1),
            "q10": int(np.percentile(nb, 10)), "q90": int(np.percentile(nb, 90)),
            "min": int(nb.min()), "max": int(nb.max())}


# --- rareté des triplets et paires d'éléments --------------------------------------------------

@dataclass
class TablesRarete:
    paires: np.ndarray        # (60, 60) nombre de tirages où chaque paire d'éléments est sortie
    triplets: np.ndarray      # (60, 60, 60)

    @classmethod
    def depuis(cls, h: HistoriqueLoto, fin: Optional[int] = None) -> "TablesRarete":
        fin = len(h) if fin is None else fin
        p = np.zeros((TAILLE, TAILLE), dtype=np.int32)
        t = np.zeros((TAILLE, TAILLE, TAILLE), dtype=np.int32)
        if fin:
            o = h.onehot[:fin].astype(np.int32)
            p = o.T @ o
            e = h.elements[:fin]
            for i, j, k in TRIPLETS_IDX:
                np.add.at(t, (e[:, i], e[:, j], e[:, k]), 1)
        return cls(p, t)

    def mesure(self, elems: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(triplets d'éléments déjà sortis ensemble, cumul des sorties des paires) pour des grilles."""
        e = np.sort(np.asarray(elems, dtype=np.int64).reshape(-1, 6), axis=1)
        tri = np.zeros(len(e), dtype=np.int32)
        for i, j, k in TRIPLETS_IDX:
            tri += self.triplets[e[:, i], e[:, j], e[:, k]] > 0
        pai = np.zeros(len(e), dtype=np.int32)
        for i, j in PAIRES_IDX:
            pai += self.paires[e[:, i], e[:, j]]
        return tri, pai


# --- gains ---------------------------------------------------------------------------------------

def repartition(nb_numeros: int, nb_chances: int, bons_n: int, chance_trouvee: bool) -> Dict[Tuple[int, int], int]:
    """Nombre de grilles simples, dans une grille (simple ou multiple), qui ont exactement a bons numéros
    et la Chance (c = 1) ou non (c = 0)."""
    out = {}
    for a in range(0, 6):
        na = comb(bons_n, a) * comb(nb_numeros - bons_n, 5 - a)
        if not na:
            continue
        avec = 1 if chance_trouvee else 0
        sans = nb_chances - avec
        if avec:
            out[(a, 1)] = na * avec
        if sans:
            out[(a, 0)] = na * sans
    return out


def montant(h: HistoriqueLoto, i: int, k: int, c: int, regles: ReglesLoto) -> Tuple[float, bool]:
    """Gain d'une grille simple au tirage i : (montant en €, vrai si c'est le gain réellement versé)."""
    r = regles.rang(k, c, h.dates[i])
    if r is None:
        return 0.0, True
    reel = h.gain(f"r{r}", i)
    if reel is not None and reel > 0:
        return reel, True
    return regles.gain_indicatif(k, c, h.dates[i]), False


def montant_second(h: HistoriqueLoto, i: int, k: int, regles: ReglesLoto) -> Tuple[float, bool]:
    """Gain du 2nd tirage (option à 0,80 €, depuis le 04/11/2019) pour k bons numéros."""
    if h.dates[i] < regles.debut_second or not h.second[i].any():
        return 0.0, True
    r = regles.rang_second(k)
    if r is None:
        return 0.0, True
    reel = h.gain(f"s{r}_r", i)
    if reel is not None and reel > 0:
        return reel, True
    return regles.gain_indicatif_second(k), False


@dataclass
class LigneGain:
    date_tirage: date
    combos: Dict[Tuple[int, int], int]      # (bons numéros, Chance) gagnants → nombre de grilles simples
    gain: float                              # tirage principal
    gain_second: float                       # 2nd tirage
    combos_second: Dict[int, int]            # bons numéros au 2nd tirage → nombre de grilles simples
    reel: bool


@dataclass
class BilanGains:
    nb_tirages: int
    prix: float
    lignes: List[LigneGain]
    second: bool = False

    @property
    def investi(self) -> float:
        return self.nb_tirages * self.prix

    @property
    def gagne(self) -> float:
        return sum(l.gain + l.gain_second for l in self.lignes)

    @property
    def gagne_principal(self) -> float:
        return sum(l.gain for l in self.lignes)

    @property
    def gagne_second(self) -> float:
        return sum(l.gain_second for l in self.lignes)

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


def gains_historiques(h: HistoriqueLoto, numeros, chances, regles: ReglesLoto, second: bool = False,
                      indices: Optional[List[int]] = None) -> BilanGains:
    """Gains qu'une grille (simple ou multiple) aurait obtenus sur les tirages normaux choisis (tous par défaut),
    au prix d'aujourd'hui. Les tirages spéciaux (Super, Grand Loto) ont leurs propres gains : non comptés ici."""
    nums = sorted(int(n) for n in numeros)
    chs = sorted({int(c) for c in (chances if isinstance(chances, (list, tuple, set)) else [chances])})
    regles.verifier_multiple(len(nums), len(chs))
    idx = h.normaux() if indices is None else [i for i in indices if h.types[i] == "normal"]
    o = np.zeros(TAILLE, dtype=np.int16)
    o[nums] = 1
    bons = (h.onehot[:, :50] @ o[:50]) if len(h) else np.zeros(0)
    os2 = np.zeros(50, dtype=np.int16)
    os2[nums] = 1
    lignes = []
    for i in idx:
        rep = repartition(len(nums), len(chs), int(bons[i]), int(h.chances[i]) in chs)
        gagnants = {c: n for c, n in rep.items() if regles.rang(c[0], c[1], h.dates[i]) is not None}
        total, reel = 0.0, True
        for (k, c), n in gagnants.items():
            m, r = montant(h, i, k, c, regles)
            total += n * m
            reel = reel and r
        total2, combos2 = 0.0, {}
        if second and h.dates[i] >= regles.debut_second and h.second[i].any():
            b2 = int(os2[[x for x in h.second_de(i)]].sum())
            for a in range(0, 6):
                na = comb(b2, a) * comb(len(nums) - b2, 5 - a) * len(chs)
                if na and regles.rang_second(a) is not None:
                    combos2[a] = na
                    m, r = montant_second(h, i, a, regles)
                    total2 += na * m
                    reel = reel and r
        if gagnants or combos2:
            lignes.append(LigneGain(h.dates[i], gagnants, total, total2, combos2, reel))
    return BilanGains(len(idx), regles.prix(len(nums), len(chs), second), lignes, second)


# --- analyse d'une grille ---------------------------------------------------------------------

@dataclass
class Correspondance:
    date_tirage: date
    type: str
    age: int
    communs: List[int]
    chance_commune: bool
    elements: int
    fenetres: List[str]          # fenêtres A, B, C où tombe ce tirage

    @property
    def combo(self) -> Tuple[int, int]:
        return len(self.communs), int(self.chance_commune)


@dataclass
class SousEnsemble:
    """Un sous-ensemble de 4 éléments de la grille, sorti dans un ou plusieurs tirages."""
    elements: List[int]
    dates: List[date]
    fenetres: List[List[str]]
    accepte: bool
    explication: str

    @property
    def texte(self) -> str:
        return " · ".join(nom_element(e) for e in self.elements)


@dataclass
class AnalyseLoto:
    numeros: List[int]
    chance: int
    reference: date
    methode: ReglesMethode
    nb_tirages: int
    premier: Optional[date]
    dernier: Optional[date]
    comptes: List[int]                               # tirages à 0..6 éléments communs
    par_niveau: Dict[int, List[Correspondance]]      # 6..0, du plus récent au plus ancien
    sous_ensembles: List[SousEnsemble]
    bilan: BilanGains
    triplets: int
    paires: int
    nb_trois: int
    age_trois: int                                   # jours, -1 si aucun
    niveaux: List[VerdictNiveau] = field(default_factory=list)   # mode moyenne

    @property
    def rejets_directs(self) -> List[Correspondance]:
        return [c for k in self.methode.rejet_k for c in self.par_niveau.get(k, [])]

    @property
    def valide(self) -> bool:
        return (not self.rejets_directs and all(s.accepte for s in self.sous_ensembles)
                and all(v.ok for v in self.niveaux))

    @property
    def tronquee(self) -> bool:
        return self.methode.tronquee(self.reference, self.premier)

    @property
    def max_communs(self) -> int:
        return max([k for k in range(7) if self.comptes[k]], default=0)

    def plus_recent(self, niveau: int) -> Optional[Correspondance]:
        l = self.par_niveau.get(niveau) or []
        return l[0] if l else None

    def raison(self) -> str:
        d = self.rejets_directs
        if d:
            c = d[0]
            if c.elements == 6:
                return f"identique au tirage du {c.date_tirage:%d/%m/%Y}"
            quel = "le 2nd tirage" if c.type == TYPE_SECOND else "le tirage"
            return f"{c.elements} éléments communs avec {quel} du {c.date_tirage:%d/%m/%Y} (rejet direct)"
        hors = [v for v in self.niveaux if not v.ok]
        if hors:
            v = hors[0]
            t = (f"{v.nombre} tirage(s) à {nom_niveau(v.niveau)}, hors de la normale des vrais tirages "
                 f"({v.bas} à {v.haut})")
            if len(hors) > 1:
                t += " ; aussi hors normale : " + ", ".join(f"{nom_niveau(x.niveau)} ({x.nombre})" for x in hors[1:])
            return t
        if self.niveaux:
            return (f"les tirages à {texte_niveaux([v.niveau for v in self.niveaux])} éléments communs sont tous "
                    "dans la normale des vrais tirages")
        if self.methode.mode != "fenetres":
            return "aucun tirage passé n'a 6 ou 5 éléments en commun"
        mauvais = [s for s in self.sous_ensembles if not s.accepte]
        if mauvais:
            s = mauvais[0]
            t = f"sous-ensemble {s.texte} : {s.explication}"
            if len(mauvais) > 1:
                t += f" (et {len(mauvais) - 1} autre(s) sous-ensemble(s) refusé(s))"
            return t
        if not self.sous_ensembles:
            return "aucun tirage passé n'a 4 éléments ou plus en commun"
        return "chaque sous-ensemble de 4 éléments respecte les fenêtres"


def reference_par_defaut(h: HistoriqueLoto, regles: ReglesLoto) -> date:
    return regles.prochain_jour_de_tirage(h.dates[-1], inclus=False) if len(h) else regles.date_debut


def date_si_tirage_passe(h: HistoriqueLoto, numeros, chance) -> Optional[date]:
    """Si la grille est exactement un tirage passé, sa date (proposée comme tirage visé)."""
    g = sorted(int(n) for n in numeros)
    for i in range(len(h) - 1, -1, -1):
        if h.numeros(i) == g and h.chance(i) == int(chance):
            return h.dates[i]
    return None


def _fen_de(T: date, rm: ReglesMethode, d: date) -> List[str]:
    return [n for n, (a, b) in rm.bornes(T).items() if a <= d <= b]


def _explication(ds: List[date], fen: List[List[str]], rm: "ReglesMethode") -> Tuple[bool, str]:
    n = len(ds)
    if not rm.fenetres_actives:
        return True, f"{n} sortie{'s' if n > 1 else ''} : pour information (les fenêtres ne sont pas utilisées)"
    regle = rm.regle1 if n == 1 else rm.regle2 if n == 2 else rm.regle3
    sorties = f"{n} sortie{'s' if n > 1 else ''}"
    if regle == "indifferent":
        return True, f"{sorties} : règle sur « Indifférent »"
    if regle == "rejet":
        return False, f"{sorties} : rejet" + (" (3 sorties ou plus)" if n >= 3 else "")
    if n == 1:
        ok = "C" in fen[0]
        return ok, ("1 sortie, dans la fenêtre C : accepté" if ok else
                    f"1 sortie ({ds[0]:%d/%m/%Y}) hors de la fenêtre C : rejet")
    ok = ("A" in fen[0] and "B" in fen[1]) or ("A" in fen[1] and "B" in fen[0])
    return ok, ("2 sorties, une dans A et une dans B : accepté" if ok else
                f"2 sorties ({ds[0]:%d/%m/%Y} et {ds[1]:%d/%m/%Y}), pas une dans A et l'autre dans B : rejet")


def analyser_grille(h: HistoriqueLoto, numeros, chance, regles: ReglesLoto, reference: Optional[date] = None,
                    methode: Optional[ReglesMethode] = None, tables: Optional[TablesRarete] = None,
                    second: bool = False) -> AnalyseLoto:
    """Analyse complète d'une grille pour le tirage visé `reference` : seuls les tirages avant cette date comptent."""
    nums, ch = valider_grille(numeros, chance, regles)
    reference = reference or reference_par_defaut(h, regles)
    rm = methode or ReglesMethode.depuis(regles)
    h_principal = h
    h = hist_methode(h, rm)
    fin = h.avant(reference)
    e = elements_grilles([nums], [ch])
    k = elements_communs(h, e, fin)[0] if fin else np.zeros(0, dtype=int)
    a = ages(h, reference)
    sn = set(nums)
    par_niveau: Dict[int, List[Correspondance]] = {j: [] for j in range(6, -1, -1)}
    groupes: Dict[frozenset, List[int]] = {}
    for i in range(fin - 1, -1, -1):
        communs = sorted(sn & set(h.numeros(i)))
        cc = h.chance(i) == ch
        par_niveau[int(k[i])].append(Correspondance(h.dates[i], h.types[i], int(a[i]), communs, cc, int(k[i]),
                                                    _fen_de(reference, rm, h.dates[i])))
        if int(k[i]) == 4:
            s = frozenset(communs + ([case_chance(ch)] if cc else []))
            groupes.setdefault(s, []).append(i)
    sous = []
    for s, idx in groupes.items():
        idx = sorted(idx)
        ds = [h.dates[i] for i in idx]
        fen = [_fen_de(reference, rm, d) for d in ds]
        ok, txt = _explication(ds, fen, rm)
        sous.append(SousEnsemble(sorted(s), ds, fen, ok, txt))
    sous.sort(key=lambda s: (s.accepte, -len(s.dates), s.dates[-1]))
    tables = tables or TablesRarete.depuis(h_principal, h_principal.avant(reference))
    tri, pai = tables.mesure(e)
    nb3, age3 = mesures_trois(h, e, reference)
    hist = h_principal.tranche(0, h_principal.avant(reference))
    niveaux = []
    if rm.moyenne_active:
        zn = zones_niveaux(h)
        for niv in sorted(rm.niveaux, reverse=True):
            b, ht, m = zn.zone(fin, niv)
            niveaux.append(VerdictNiveau(niv, int((k == niv).sum()), b, ht, m))
    return AnalyseLoto(nums, ch, reference, rm, fin, h.dates[0] if len(h) else None,
                       h.dates[fin - 1] if fin else None, [int((k == j).sum()) for j in range(7)], par_niveau,
                       sous, gains_historiques(hist, nums, [ch], regles, second), int(tri[0]), int(pai[0]),
                       int(nb3[0]), int(age3[0]), niveaux)


def variantes_proches(h: HistoriqueLoto, numeros, chance, regles: ReglesLoto, rm: ReglesMethode,
                      reference: date, nombre: int = 3, tables: Optional[TablesRarete] = None) -> List[dict]:
    """Variantes acceptées les plus proches : un élément changé (numéro ou Chance), sinon deux."""
    nums = sorted(int(n) for n in numeros)
    ch = int(chance)
    tables = tables or TablesRarete.depuis(h, h.avant(reference))
    tous = range(1, regles.numeros_total + 1)
    for nb in (1, 2):
        cands, chs, desc = [], [], []
        for retires in combinations(nums, nb):
            gardes = [n for n in nums if n not in retires]
            for ajoutes in combinations([n for n in tous if n not in nums], nb):
                cands.append(sorted(gardes + list(ajoutes))); chs.append(ch)
                desc.append((list(retires), list(ajoutes), None))
        nb_n = nb - 1
        for c2 in range(1, regles.chance_total + 1):
            if c2 == ch:
                continue
            if nb_n == 0:
                cands.append(nums); chs.append(c2); desc.append(([], [], c2))
            else:
                for r in nums:
                    for a in tous:
                        if a in nums:
                            continue
                        cands.append(sorted([n for n in nums if n != r] + [a])); chs.append(c2)
                        desc.append(([r], [a], c2))
        e = elements_grilles(np.array(cands), np.array(chs))
        ok = evaluer(h, e, reference, rm)
        if ok.any():
            tri, pai = tables.mesure(e)
            idx = [i for i in np.lexsort((pai, tri)) if ok[i]][:nombre]
            return [{"numeros": [int(x) for x in e[i, :5]], "chance": int(e[i, 5] - 49),
                     "retires": desc[i][0], "ajoutes": desc[i][1], "nouvelle_chance": desc[i][2],
                     "triplets": int(tri[i]), "paires": int(pai[i])} for i in idx]
    return []


# --- rétro-test ------------------------------------------------------------------------------

@dataclass
class LigneRetro:
    date_tirage: date
    numeros: List[int]
    chance: int
    nb_avant: int
    valide: bool
    max_communs: int
    raison: str
    tronquee: bool
    nb_trois: int


def retro_test(h: HistoriqueLoto, regles: ReglesLoto, debut: date, fin: date,
               methode: Optional[ReglesMethode] = None) -> List[LigneRetro]:
    """Applique la méthode à chaque tirage réel (normal) de la période, avec uniquement les tirages qui le précèdent."""
    rm = methode or ReglesMethode.depuis(regles)
    lignes = []
    for i, d in enumerate(h.dates):
        if not debut <= d <= fin or h.types[i] != "normal":
            continue
        e = h.elements[i:i + 1]
        hm = hist_methode(h, rm)
        n_av = hm.avant(d)
        ok = bool(evaluer(h, e, d, rm)[0])
        k = elements_communs(hm, e, n_av)[0] if n_av else np.zeros(0, dtype=int)
        raison = "accepté"
        if not ok:
            a = analyser_grille(h, h.numeros(i), h.chance(i), regles, d, rm, tables=_TABLE_VIDE)
            raison = a.raison()
        lignes.append(LigneRetro(d, h.numeros(i), h.chance(i), n_av, ok, int(k.max()) if len(k) else 0, raison,
                                 rm.tronquee(d, h.dates[0] if len(h) else None), int((k == 3).sum())))
    return lignes


class _TableVide(TablesRarete):
    def __init__(self):
        pass

    def mesure(self, elems):
        n = len(np.asarray(elems).reshape(-1, 6))
        return np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)


_TABLE_VIDE = _TableVide()


def max_communs_precedents(h: HistoriqueLoto) -> np.ndarray:
    """Pour chaque tirage, plus grand nombre d'éléments communs avec un tirage antérieur (-1 pour le premier)."""
    el = elements_communs(h, h.elements).astype(int)
    out = np.full(len(h), -1, dtype=int)
    for i in range(1, len(h)):
        out[i] = el[i, :i].max()
    return out


def paires_quasi(h: HistoriqueLoto, niveau: int = 5) -> List[Tuple[int, int, int]]:
    """Couples de tirages (i < j) ayant au moins `niveau` éléments communs : (i, j, éléments)."""
    if len(h) < 2:
        return []
    el = elements_communs(h, h.elements)
    i, j = np.triu_indices(len(h), k=1)
    v = el[i, j]
    m = v >= niveau
    return [(int(a), int(b), int(c)) for a, b, c in zip(i[m], j[m], v[m])]


def distribution_paires(h: HistoriqueLoto) -> Dict[int, int]:
    """Nombre de couples de tirages par nombre d'éléments communs (0 à 6)."""
    if len(h) < 2:
        return {k: 0 for k in range(7)}
    el = elements_communs(h, h.elements)
    i, j = np.triu_indices(len(h), k=1)
    v = el[i, j]
    return {k: int((v == k).sum()) for k in range(7)}
