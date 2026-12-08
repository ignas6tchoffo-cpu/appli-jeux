"""Étude des comportements (EuroMillions) : chaque régularité est comparée à un grand échantillon
de grilles tirées au hasard, pour dire si l'écart est réel ou s'explique par la chance.
Les étoiles des grilles au hasard sont tirées dans le nombre d'étoiles en vigueur à la date (9, 11 ou 12)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import comb, erfc, sqrt
from typing import Dict, List, Optional, Tuple

import numpy as np

from .analyses import CLASSES_POPULARITE, PetiteEtoile, petite_etoile, popularite, structures, structures_etoiles
from .config import ReglesEM
from .moteur import (HistoriqueEM, ReglesRarete, ages, rejet, zones_niveaux, codes_communs, elements_depuis_codes,
                     ma_methode)

NOMS_STRUCTURE = {"pairs": "Numéros pairs", "bas": "Numéros bas (1 à 25)", "dizaines": "Dizaines couvertes",
                  "consecutifs": "Paires de numéros qui se suivent", "somme": "Somme des 5 numéros",
                  "ecart": "Écart entre le plus petit et le plus grand"}
NOMS_ETOILES = {"paires_pairs": "Étoiles paires", "basses": "Étoiles basses (1 à 6)", "somme": "Somme des 2 étoiles",
                "consecutives": "Étoiles qui se suivent"}


def tirer_etoiles(rng, nb_etoiles) -> np.ndarray:
    """2 étoiles distinctes par grille, chacune dans 1..nb_etoiles (nombre ou tableau, une valeur par grille)."""
    nb = np.asarray(nb_etoiles, dtype=np.int64).reshape(-1)
    n = len(nb)
    a = (rng.random(n) * nb).astype(np.int64) + 1
    b = (rng.random(n) * (nb - 1)).astype(np.int64) + 1
    b = np.where(b >= a, b + 1, b)
    return np.sort(np.stack([a, b], axis=1), axis=1).astype(np.int16)


def grilles_au_hasard(n: int, graine: Optional[int] = 12345, nb_etoiles=12, total: int = 50):
    """n grilles au hasard (numéros triés, étoiles triées). nb_etoiles : un nombre ou une valeur par grille."""
    rng = np.random.default_rng(graine)
    g = np.sort(np.argsort(rng.random((n, total)), axis=1)[:, :5] + 1, axis=1).astype(np.int16)
    nb = np.broadcast_to(np.asarray(nb_etoiles), (n,)) if np.ndim(nb_etoiles) == 0 else np.asarray(nb_etoiles)
    return g, tirer_etoiles(rng, nb)


def p_valeur_proportions(x1: int, n1: int, x2: int, n2: int) -> float:
    """Test de comparaison de deux proportions (bilatéral)."""
    if not n1 or not n2:
        return 1.0
    p = (x1 + x2) / (n1 + n2)
    if p in (0, 1):
        return 1.0
    z = (x1 / n1 - x2 / n2) / sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return erfc(abs(z) / sqrt(2))


def p_valeur_attendu(x: int, n: int, p0: float) -> tuple:
    """Écart entre x succès sur n et la probabilité p0 attendue au hasard : (z, p-valeur bilatérale)."""
    if not n or p0 in (0, 1):
        return 0.0, 1.0
    z = (x - n * p0) / sqrt(n * p0 * (1 - p0))
    return z, erfc(abs(z) / sqrt(2))


def conclusion(p: float) -> str:
    return ("écart explicable par le hasard" if p >= 0.05 else
            "écart plus grand que ce que le hasard donne d'habitude (à confirmer sur les prochains tirages)")


def proba_elements(k: int, regles: ReglesEM, nb_etoiles: int = 12) -> float:
    """Probabilité qu'une grille au hasard ait exactement k éléments communs avec un tirage."""
    return sum(regles.probabilite(a, k - a, nb_etoiles) for a in range(0, 6) if 0 <= k - a <= 2)


def attendus_par_niveau(h: HistoriqueEM, regles: ReglesEM) -> List[float]:
    """Nombre moyen de tirages à 0..7 éléments communs pour une grille au hasard, en tenant compte du nombre
    d'étoiles en vigueur à chaque date (pour une grille dont les étoiles existaient à toutes les dates)."""
    if not len(h):
        return [0.0] * 8
    nb, n = np.unique(h.nb_et, return_counts=True)
    return [float(sum(c * proba_elements(k, regles, int(e)) for e, c in zip(nb, n))) for k in range(8)]


COMBOS_PAR_NIVEAU = {n: [(k, n - k) for k in range(5, -1, -1) if 0 <= n - k <= 2] for n in range(7, -1, -1)}


def attendus_par_combo(h: HistoriqueEM, regles: ReglesEM) -> Dict[Tuple[int, int], float]:
    """Nombre moyen de tirages pour chaque combinaison (bons numéros, bonnes étoiles), grille au hasard."""
    res = {(k, s): 0.0 for l in COMBOS_PAR_NIVEAU.values() for k, s in l}
    if not len(h):
        return res
    nb, n = np.unique(h.nb_et, return_counts=True)
    for c in res:
        res[c] = float(sum(int(m) * regles.probabilite(c[0], c[1], int(e)) for e, m in zip(nb, n)))
    return res


# --- comportement des tirages réels face au filtre de rareté -------------------------------

@dataclass
class EtudeRarete:
    dates: list
    max_reels: np.ndarray
    valides_reels: np.ndarray
    max_hasard: np.ndarray
    valides_hasard: np.ndarray

    def repartition(self) -> List[dict]:
        out = []
        for k in range(8):
            out.append({"max": k, "reels": int((self.max_reels == k).sum()),
                        "part_reels": float((self.max_reels == k).mean()) if len(self.max_reels) else 0.0,
                        "part_hasard": float((self.max_hasard == k).mean()) if len(self.max_hasard) else 0.0})
        return out

    def comparaison(self) -> dict:
        x1, n1 = int(self.valides_reels.sum()), len(self.valides_reels)
        x2, n2 = int(self.valides_hasard.sum()), len(self.valides_hasard)
        p = p_valeur_proportions(x1, n1, x2, n2)
        return {"valides_reels": x1, "nb_reels": n1, "part_reels": x1 / n1 if n1 else 0.0,
                "valides_hasard": x2, "nb_hasard": n2, "part_hasard": x2 / n2 if n2 else 0.0,
                "p_valeur": p, "conclusion": conclusion(p)}


def etude_rarete(h: HistoriqueEM, regles: ReglesEM, debut: Optional[date] = None, fin: Optional[date] = None,
                 options: Optional[dict] = None, n_hasard: Optional[int] = None,
                 graine: Optional[int] = 12345) -> EtudeRarete:
    """Pour chaque tirage réel de la période (sauf le tout premier) : ses éléments communs avec les tirages
    précédents et son verdict. Même chose pour des grilles au hasard, chacune placée à la date d'un tirage de
    la période tiré au sort (étoiles tirées dans le nombre en vigueur à cette date)."""
    options = dict(options or {})
    params = dict(options.get("seuils") or {})
    cases = options.get("cases")
    cases = ma_methode() if cases is None else dict(cases)
    niveaux = tuple(options.get("niveaux") or ())
    zn = zones_niveaux(h) if niveaux else None
    n_hasard = n_hasard or int(regles.brut["etude"]["grilles_hasard"])
    idx = [i for i, d in enumerate(h.dates) if i > 0 and (not debut or d >= debut) and (not fin or d <= fin)]
    if not idx:
        vide = np.zeros(0, dtype=int)
        return EtudeRarete([], vide, vide.astype(bool), vide, vide.astype(bool))
    c_reels = codes_communs(h, h.nums[idx], h.etoiles[idx])
    max_r, val_r = np.zeros(len(idx), dtype=int), np.zeros(len(idx), dtype=bool)
    for a, i in enumerate(idx):
        rr = ReglesRarete(regles.seuils(h.dates[i], params.get("t4"), params.get("t5")), cases, niveaux)
        c = c_reels[a, :i]
        max_r[a] = int(elements_depuis_codes(c).max())
        val_r[a] = not rejet(c[None, :], ages(h, h.dates[i])[None, :i], rr, zn, i)[0]
    rng = np.random.default_rng(None if graine is None else graine + 1)
    place = np.array(idx)[rng.integers(0, len(idx), n_hasard)]
    g, et = grilles_au_hasard(n_hasard, graine, h.nb_et[place])
    max_h, val_h = np.zeros(n_hasard, dtype=int), np.zeros(n_hasard, dtype=bool)
    for i in idx:
        sel = np.nonzero(place == i)[0]
        if not len(sel):
            continue
        rr = ReglesRarete(regles.seuils(h.dates[i], params.get("t4"), params.get("t5")), cases, niveaux)
        c = codes_communs(h, g[sel], et[sel])[:, :i]
        max_h[sel] = elements_depuis_codes(c).max(axis=1)
        val_h[sel] = ~rejet(c, ages(h, h.dates[i])[None, :i], rr, zn, i)
    return EtudeRarete([h.dates[i] for i in idx], max_r, val_r, max_h, val_h)


def hasard_aux_dates(h: HistoriqueEM, regles: ReglesEM, indices: List[int], options: Optional[dict] = None,
                     par_date: int = 20000, graine: Optional[int] = 12345) -> Dict[int, float]:
    """Part de grilles au hasard valides à la date de chaque tirage (rétro-test), avec les mêmes règles et
    uniquement les tirages qui précèdent. {indice du tirage: part valide}."""
    options = dict(options or {})
    params = dict(options.get("seuils") or {})
    cases = options.get("cases")
    cases = ma_methode() if cases is None else dict(cases)
    niveaux = tuple(options.get("niveaux") or ())
    zn = zones_niveaux(h) if niveaux else None
    out = {}
    for i in indices:
        if i == 0:
            out[i] = 1.0
            continue
        g, et = grilles_au_hasard(par_date, graine, int(h.nb_et[i]))
        rr = ReglesRarete(regles.seuils(h.dates[i], params.get("t4"), params.get("t5")), cases, niveaux)
        a = ages(h, h.dates[i])[None, :i]
        ok = np.ones(par_date, dtype=bool)
        for d in range(0, par_date, 5000):
            c = codes_communs(h, g[d:d + 5000], et[d:d + 5000])[:, :i]
            ok[d:d + 5000] = ~rejet(c, a, rr, zn, i)
        out[i] = float(ok.mean())
    return out


# --- structure des tirages -----------------------------------------------------------------

def _comparer(reel: Dict[str, np.ndarray], hasard: Dict[str, np.ndarray], noms: dict, n: int,
              bornes_somme: list) -> List[dict]:
    out = []
    for cle in noms:
        moy_h, et_h = float(hasard[cle].mean()), float(hasard[cle].std())
        marge = 1.96 * et_h / sqrt(n)
        moy = float(reel[cle].mean())
        z = (moy - moy_h) / (et_h / sqrt(n)) if et_h else 0.0
        p = erfc(abs(z) / sqrt(2))
        if cle in ("somme", "ecart") and bornes_somme:
            b = bornes_somme if cle == "somme" else list(range(0, 51, 5))
            rep = [{"valeur": f"{a + 1}-{c}", "observe": float(((reel[cle] > a) & (reel[cle] <= c)).mean()),
                    "hasard": float(((hasard[cle] > a) & (hasard[cle] <= c)).mean())} for a, c in zip(b, b[1:])]
        else:
            valeurs = sorted(set(reel[cle].tolist()) | set(hasard[cle].tolist()))
            rep = [{"valeur": str(v), "observe": float((reel[cle] == v).mean()),
                    "hasard": float((hasard[cle] == v).mean())} for v in valeurs]
        out.append({"caracteristique": cle, "nom": noms[cle], "moyenne_observee": moy, "moyenne_hasard": moy_h,
                    "plage_hasard_95": (moy_h - marge, moy_h + marge), "p_valeur": p,
                    "conclusion": conclusion(p), "repartition": rep})
    return out


def comparer_structure(h: HistoriqueEM, n_hasard: int = 20000, graine: Optional[int] = 12345) -> List[dict]:
    if not len(h):
        return []
    g, _ = grilles_au_hasard(n_hasard, graine)
    return _comparer(structures(h.nums), structures(g), NOMS_STRUCTURE, len(h), list(range(0, 251, 25)))


def comparer_etoiles(h: HistoriqueEM, n_hasard: int = 20000, graine: Optional[int] = 12345,
                     simulations: int = 20000) -> dict:
    """Étoiles : répartition par étoile (rapportée aux tirages où elle existait, test du khi-deux par simulation),
    et forme de la paire d'étoiles comparée au hasard (étoiles tirées dans le nombre en vigueur à chaque date)."""
    if not len(h):
        return {}
    rng = np.random.default_rng(graine)
    obs = np.array([h.onehot_e[:, e].sum() for e in range(1, 13)], dtype=float)
    att = np.array([float((2.0 / h.nb_et[h.nb_et >= e]).sum()) for e in range(1, 13)])
    stat = float(((obs - att) ** 2 / np.where(att > 0, att, 1)).sum())
    # simulation : mêmes dates, mêmes nombres d'étoiles
    stats = np.zeros(simulations)
    lots = 200
    for d in range(0, simulations, lots):
        k = min(lots, simulations - d)
        nb = np.tile(h.nb_et, k)
        et = tirer_etoiles(rng, nb).reshape(k, len(h), 2)
        cpt = np.zeros((k, 13))
        for j in range(2):
            np.add.at(cpt, (np.repeat(np.arange(k), len(h)), et[:, :, j].reshape(-1)), 1)
        stats[d:d + k] = ((cpt[:, 1:] - att) ** 2 / np.where(att > 0, att, 1)).sum(axis=1)
    p = float((stats >= stat - 1e-9).mean())
    _, et_h = grilles_au_hasard(n_hasard, graine, h.nb_et[rng.integers(0, len(h), n_hasard)])
    forme = _comparer(structures_etoiles(h.etoiles), structures_etoiles(et_h), NOMS_ETOILES, len(h),
                      list(range(0, 25, 3)))
    return {"par_etoile": [{"etoile": e, "sorties": int(obs[e - 1]), "attendu": float(att[e - 1]),
                            "tirages": int((h.nb_et >= e).sum())} for e in range(1, 13)],
            "p_valeur": p, "conclusion": conclusion(p), "forme": forme}


# --- popularité des tirages réels -----------------------------------------------------------

def popularite_vs_hasard(h: HistoriqueEM, n_hasard: int = 20000, graine: Optional[int] = 12345) -> dict:
    if not len(h):
        return {}
    reel = popularite(h.nums, etoiles=h.etoiles)
    g, et = grilles_au_hasard(n_hasard, graine)
    hasard = popularite(g, etoiles=et)
    classes = []
    for a, b, nom in CLASSES_POPULARITE:
        classes.append({"classe": nom, "reels": float(((reel >= a) & (reel < b)).mean()),
                        "hasard": float(((hasard >= a) & (hasard < b)).mean())})
    # lien avec les gagnants réels : gagnants à 3 numéros + 1 étoile pour 1 000 gagnants à 2 numéros + 1 étoile
    lien = []
    g31, g21 = h.gains.get("g31_eu"), h.gains.get("g21_eu")
    if g31 is not None and g21 is not None:
        ok = ~np.isnan(g31) & ~np.isnan(g21) & (g21 > 0)
        ratio = np.where(ok, g31 / np.where(g21 > 0, g21, 1), np.nan)
        for a, b, nom in CLASSES_POPULARITE:
            m = ok & (reel >= a) & (reel < b)
            if m.any():
                lien.append({"classe": nom, "tirages": int(m.sum()),
                             "gagnants_31_pour_1000_a_21": float(1000 * np.nanmean(ratio[m]))})
    x = int((reel >= 45).sum())
    y = int((hasard >= 45).sum())
    p = p_valeur_proportions(x, len(reel), y, len(hasard))
    return {"moyenne_reels": float(reel.mean()), "moyenne_hasard": float(hasard.mean()), "classes": classes,
            "lien_gagnants": lien, "p_valeur": p, "conclusion": conclusion(p), "scores": reel}


# --- calibrage des seuils T4 / T5 ------------------------------------------------------------

T4_CALIBRAGE = (0, 90, 180, 330, 365, 730, 945, 1500, 2177, 3652, 4147, 6574)
T5_CALIBRAGE = (None, 365, 730, 1957, 3652, 6574)


def calibrage(h: HistoriqueEM, regles: ReglesEM, t4s=T4_CALIBRAGE, t5s=T5_CALIBRAGE, par_tirage: int = 300,
              graine: Optional[int] = 12345, premiers_ignores: int = 100) -> List[dict]:
    """Pour chaque couple de seuils (T4, T5) : part des tirages réels qui auraient passé la méthode (avec seulement
    les tirages précédents) et part de grilles au hasard placées aux mêmes dates. 6 et 7 éléments toujours rejetés ;
    T5 = None : 5 éléments rejetés quelle que soit la date (méthode du 1er décembre). La p-valeur corrigée tient
    compte du nombre de réglages essayés (correction de Bonferroni)."""
    rng = np.random.default_rng(graine)
    idx = [i for i in range(max(premiers_ignores, 1), len(h))]
    if not idx:
        return []

    def mesures(grilles, etoiles, i):
        c = elements_depuis_codes(codes_communs(h, grilles, etoiles))[:, :i]
        age = (h.jours[i] - h.jours[:i])[None, :]
        a4 = np.where(c == 4, age, 10 ** 7).min(axis=1)
        a5 = np.where(c == 5, age, 10 ** 7).min(axis=1)
        return a4, a5, c.max(axis=1)

    r4, r5, rmax, h4, h5, hmax = [], [], [], [], [], []
    for i in idx:
        a4, a5, m = mesures(h.nums[i:i + 1], h.etoiles[i:i + 1], i)
        r4.append(a4[0]); r5.append(a5[0]); rmax.append(m[0])
        g = np.sort(np.argsort(rng.random((par_tirage, 50)), axis=1)[:, :5] + 1, axis=1)
        e = tirer_etoiles(rng, np.full(par_tirage, int(h.nb_et[i])))
        a4, a5, m = mesures(g, e, i)
        h4.append(a4); h5.append(a5); hmax.append(m)
    r4, r5, rmax = np.array(r4), np.array(r5), np.array(rmax)
    h4, h5, hmax = np.concatenate(h4), np.concatenate(h5), np.concatenate(hmax)
    out = []
    nb_tests = len(t4s) * len(t5s)
    for t4 in t4s:
        for t5 in t5s:
            if t5 is None:
                ok_r = (r4 >= t4) & (rmax < 5)
                ok_h = (h4 >= t4) & (hmax < 5)
            else:
                ok_r = (r4 >= t4) & (r5 >= t5) & (rmax < 6)
                ok_h = (h4 >= t4) & (h5 >= t5) & (hmax < 6)
            x, n, y, m = int(ok_r.sum()), len(ok_r), int(ok_h.sum()), len(ok_h)
            p = p_valeur_proportions(x, n, y, m)
            out.append({"t4": int(t4), "t5": "rejet" if t5 is None else int(t5), "part_reels": x / n,
                        "part_hasard": y / m, "ecart": x / n - y / m, "p_valeur": p,
                        "p_corrigee": min(1.0, p * nb_tests), "nb_reels": n, "debut": h.dates[idx[0]]})
    return out


# --- plus petite étoile du tirage précédent -------------------------------------------------

@dataclass
class EtudePetiteEtoile:
    lignes: List[PetiteEtoile]
    debut_suivi: date

    def bilan(self, lignes: Optional[List[PetiteEtoile]] = None) -> dict:
        l = self.lignes if lignes is None else lignes
        n = len(l)
        x = sum(1 for e in l if e.revient_petite)
        y = sum(1 for e in l if e.revient_grande)
        att = sum(e.proba for e in l)
        p0 = att / n if n else 0.0
        z, p = p_valeur_attendu(x, n, p0)
        return {"tirages": n, "petite": x, "part_petite": x / n if n else 0.0, "grande": y,
                "part_grande": y / n if n else 0.0, "attendu": att, "part_attendue": p0, "z": z, "p_valeur": p,
                "conclusion": conclusion(p)}

    def par_periode(self, regles: ReglesEM) -> List[dict]:
        out = []
        periodes = sorted(regles.brut["etoiles"], key=lambda p: str(p["debut"]))
        for k, per in enumerate(periodes):
            d0 = date.fromisoformat(str(per["debut"]))
            d1 = date.fromisoformat(str(periodes[k + 1]["debut"])) if k + 1 < len(periodes) else date.max
            l = [e for e in self.lignes if d0 <= e.date_tirage < d1]
            b = self.bilan(l)
            b["periode"] = f"{per['total']} étoiles (depuis le {d0:%d/%m/%Y})"
            out.append(b)
        return out

    def par_annee(self) -> List[dict]:
        out = []
        for a in sorted({e.date_tirage.year for e in self.lignes}):
            b = self.bilan([e for e in self.lignes if e.date_tirage.year == a])
            b["annee"] = a
            out.append(b)
        return out

    def fenetre(self, taille: int = 50) -> List[dict]:
        """Part glissante sur les `taille` derniers tirages, et la plus forte jamais vue."""
        out = []
        for i in range(taille, len(self.lignes) + 1):
            l = self.lignes[i - taille:i]
            out.append({"date": l[-1].date_tirage, "part": sum(e.revient_petite for e in l) / taille,
                        "attendu": sum(e.proba for e in l) / taille})
        return out

    @property
    def suivi(self) -> List[PetiteEtoile]:
        return [e for e in self.lignes if e.date_tirage >= self.debut_suivi]


def etude_petite_etoile(h: HistoriqueEM, regles: ReglesEM) -> EtudePetiteEtoile:
    return EtudePetiteEtoile(petite_etoile(h), regles.debut_suivi_petite_etoile)


def jeu_rares(h, regles):
    """L'EuroMillions vu par le rétro-test « grilles rares contre hasard » (keno/rares.py) : tirages à 12 étoiles."""
    from keno.rares import Jeu
    from .moteur import montant

    def table(i: int) -> np.ndarray:
        t = np.zeros((6, 3))
        for k in range(6):
            for s in range(3):
                t[k, s] = montant(h, i, k, s, regles)[0]
        return t
    return Jeu("EuroMillions", h.nums, h.etoiles, regles.numeros_total, 12, regles.prix(5, 2),
               np.ones(len(h), dtype=bool), np.nonzero(h.nb_et == 12)[0], table, h.dates)
