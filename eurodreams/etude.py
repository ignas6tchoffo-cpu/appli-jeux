"""Étude des comportements (section 6.4) : chaque régularité est comparée à un grand échantillon
de grilles tirées au hasard, pour dire si l'écart est réel ou s'explique par la chance."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import comb, erfc, sqrt

import numpy as np

from .analyses import CLASSES_POPULARITE, popularite, structures
from .config import ReglesED
from .moteur import (HistoriqueED, ReglesRarete, ages, codes_communs, elements_communs, elements_depuis_codes, rejet,
                     zones_niveaux)

NOMS_STRUCTURE = {"pairs": "Numéros pairs", "bas": "Numéros bas (1 à 20)", "dizaines": "Dizaines couvertes",
                  "consecutifs": "Paires de numéros qui se suivent", "somme": "Somme des 6 numéros"}


def grilles_au_hasard(n: int, graine: int | None = 12345, total: int = 40, dreams: int = 5):
    rng = np.random.default_rng(graine)
    g = np.sort(np.argsort(rng.random((n, total)), axis=1)[:, :6] + 1, axis=1)
    return g.astype(np.int16), rng.integers(1, dreams + 1, n).astype(np.int16)


def p_valeur_proportions(x1: int, n1: int, x2: int, n2: int) -> float:
    """Test de comparaison de deux proportions (bilatéral)."""
    if not n1 or not n2:
        return 1.0
    p = (x1 + x2) / (n1 + n2)
    if p in (0, 1):
        return 1.0
    z = (x1 / n1 - x2 / n2) / sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return erfc(abs(z) / sqrt(2))


def conclusion(p: float) -> str:
    return ("écart explicable par le hasard" if p >= 0.05 else
            "écart plus grand que ce que le hasard donne d'habitude (à confirmer sur les prochains tirages)")


def proba_elements(k: int, regles: ReglesED) -> float:
    """Probabilité qu'une grille au hasard ait exactement k éléments communs avec un tirage."""
    n, t, d = regles.numeros_total, regles.numeros_tires, regles.dreams_total

    def p_num(j):
        return comb(t, j) * comb(n - t, t - j) / comb(n, t) if 0 <= j <= t else 0.0
    return p_num(k) * (d - 1) / d + p_num(k - 1) / d


def attendus_par_niveau(nb_tirages: int, regles: ReglesED) -> list[float]:
    """Nombre moyen de tirages à 0..7 éléments communs pour une grille au hasard."""
    return [nb_tirages * proba_elements(k, regles) for k in range(8)]


# --- comportement des tirages réels face au filtre de rareté -------------------------------

@dataclass
class EtudeRarete:
    dates: list[date]                 # tirages étudiés
    max_reels: np.ndarray             # maximum d'éléments communs avec les tirages précédents
    valides_reels: np.ndarray         # auraient passé le filtre
    max_hasard: np.ndarray
    valides_hasard: np.ndarray

    def repartition(self) -> list[dict]:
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


def etude_rarete(h: HistoriqueED, regles: ReglesED, debut: date | None = None, fin: date | None = None,
                 options: dict | None = None, n_hasard: int | None = None, graine: int | None = 12345) -> EtudeRarete:
    """Pour chaque tirage réel de la période (sauf le tout premier) : ses éléments communs avec les tirages
    précédents et son verdict, seuils recalculés à sa date. Même chose pour des grilles au hasard,
    chacune placée à la date d'un tirage de la période tiré au sort."""
    options = dict(options or {})
    params_seuils = dict(options.get("seuils") or {})
    cases = options.get("cases")
    niveaux = tuple(options.get("niveaux") or ())
    zn = zones_niveaux(h) if niveaux else None
    n_hasard = n_hasard or int(regles.brut["etude"]["grilles_hasard"])
    idx = [i for i, d in enumerate(h.dates) if i > 0 and (not debut or d >= debut) and (not fin or d <= fin)]
    if not idx:
        vide = np.zeros(0, dtype=int)
        return EtudeRarete([], vide, vide.astype(bool), vide, vide.astype(bool))
    # matrice des âges entre tirages et seuils à chaque date
    seuils = {i: regles.seuils(h.dates[i], **params_seuils) for i in idx}
    c_reels = codes_communs(h, h.nums[idx], h.dreams[idx])          # (len(idx), N)
    max_r, val_r = np.zeros(len(idx), dtype=int), np.zeros(len(idx), dtype=bool)
    for a, i in enumerate(idx):
        c = c_reels[a, :i]
        rr = ReglesRarete(seuils[i], None if cases is None else dict(cases), niveaux)
        max_r[a] = int(elements_depuis_codes(c).max())
        val_r[a] = not rejet(c[None, :], ages(h.tranche(0, i), h.dates[i])[None, :], rr, zn, i)[0]
    g, dr = grilles_au_hasard(n_hasard, graine, regles.numeros_total, regles.dreams_total)
    rng = np.random.default_rng(None if graine is None else graine + 1)
    place = np.array(idx)[rng.integers(0, len(idx), n_hasard)]
    max_h, val_h = np.zeros(n_hasard, dtype=int), np.zeros(n_hasard, dtype=bool)
    for i in idx:
        sel = np.nonzero(place == i)[0]
        if not len(sel):
            continue
        prev = h.tranche(0, i)
        c = codes_communs(prev, g[sel], dr[sel])
        rr = ReglesRarete(seuils[i], None if cases is None else dict(cases), niveaux)
        max_h[sel] = elements_depuis_codes(c).max(axis=1)
        val_h[sel] = ~rejet(c, ages(prev, h.dates[i])[None, :], rr, zn, i)
    return EtudeRarete([h.dates[i] for i in idx], max_r, val_r, max_h, val_h)


# --- structure des tirages -----------------------------------------------------------------

def comparer_structure(h: HistoriqueED, n_hasard: int = 20000, graine: int | None = 12345) -> list[dict]:
    """Pour chaque caractéristique : moyenne observée, moyenne au hasard, plage normale (95 %) pour
    une moyenne calculée sur autant de tirages, répartition observée et au hasard."""
    if not len(h):
        return []
    s_reel = structures(h.nums)
    g, _ = grilles_au_hasard(n_hasard, graine)
    s_h = structures(g)
    n = len(h)
    out = []
    for cle in NOMS_STRUCTURE:
        moy_h, et_h = float(s_h[cle].mean()), float(s_h[cle].std())
        marge = 1.96 * et_h / sqrt(n)
        moy = float(s_reel[cle].mean())
        z = (moy - moy_h) / (et_h / sqrt(n)) if et_h else 0.0
        p = erfc(abs(z) / sqrt(2))
        valeurs = sorted(set(s_reel[cle].tolist()) | set(s_h[cle].tolist()))
        if cle == "somme":
            bornes = list(range(20, 241, 20))
            rep = [{"valeur": f"{a + 1}-{b}", "observe": float(((s_reel[cle] > a) & (s_reel[cle] <= b)).mean()),
                    "hasard": float(((s_h[cle] > a) & (s_h[cle] <= b)).mean())} for a, b in zip(bornes, bornes[1:])]
        else:
            rep = [{"valeur": str(v), "observe": float((s_reel[cle] == v).mean()),
                    "hasard": float((s_h[cle] == v).mean())} for v in valeurs]
        out.append({"caracteristique": cle, "moyenne_observee": moy, "moyenne_hasard": moy_h,
                    "plage_hasard_95": (moy_h - marge, moy_h + marge), "p_valeur": p,
                    "conclusion": conclusion(p), "repartition": rep})
    return out


def comparer_dreams(h: HistoriqueED, total: int = 5, simulations: int = 20000,
                    graine: int | None = 12345) -> dict:
    """Répartition du N°Dream comparée à un tirage équitable (test du khi-deux par simulation)."""
    n = len(h)
    obs = np.array([(h.dreams == d).sum() for d in range(1, total + 1)], dtype=float)
    att = n / total
    stat = float(((obs - att) ** 2 / att).sum()) if n else 0.0
    rng = np.random.default_rng(graine)
    sim = rng.multinomial(n, [1 / total] * total, size=simulations) if n else np.zeros((1, total))
    stats = ((sim - att) ** 2 / att).sum(axis=1) if n else np.zeros(1)
    p = float((stats >= stat - 1e-9).mean()) if n else 1.0
    return {"observe": {d: int(obs[d - 1]) for d in range(1, total + 1)}, "attendu": att,
            "p_valeur": p, "conclusion": conclusion(p)}


# --- popularité des tirages réels (6.10) -----------------------------------------------------

def popularite_vs_hasard(h: HistoriqueED, n_hasard: int = 20000, graine: int | None = 12345) -> dict:
    if not len(h):
        return {}
    reel = popularite(h.nums)
    g, _ = grilles_au_hasard(n_hasard, graine)
    hasard = popularite(g)
    classes = []
    for a, b, nom in CLASSES_POPULARITE:
        classes.append({"classe": nom, "reels": float(((reel >= a) & (reel < b)).mean()),
                        "hasard": float(((hasard >= a) & (hasard < b)).mean())})
    # lien avec les gagnants réels : nombre de gagnants à 4 numéros rapporté aux gagnants à 2 numéros
    lien = []
    g4, g6 = h.gains.get("g4_eu"), h.gains.get("g6_eu")
    if g4 is not None and g6 is not None:
        ok = ~np.isnan(g4) & ~np.isnan(g6) & (g6 > 0)
        ratio = np.where(ok, g4 / np.where(g6 > 0, g6, 1), np.nan)
        for a, b, nom in CLASSES_POPULARITE:
            m = ok & (reel >= a) & (reel < b)
            if m.any():
                lien.append({"classe": nom, "tirages": int(m.sum()),
                             "gagnants_4_pour_1000_a_2": float(1000 * np.nanmean(ratio[m]))})
    x = int((reel >= 45).sum())
    y = int((hasard >= 45).sum())
    p = p_valeur_proportions(x, len(reel), y, len(hasard))
    return {"moyenne_reels": float(reel.mean()), "moyenne_hasard": float(hasard.mean()), "classes": classes,
            "lien_gagnants": lien, "p_valeur": p, "conclusion": conclusion(p), "scores": reel}


# --- calibrage des seuils T4 / T5 ------------------------------------------------------------

def calibrage(h: HistoriqueED, regles: ReglesED, t4s=(0, 90, 180, 270, 365, 490, 600, 730),
              t5s=(0, 365, 600, 882, 1000), par_tirage: int = 2000, graine: int | None = 12345,
              premiers_ignores: int = 40) -> list[dict]:
    """Pour chaque couple de seuils fixes (T4, T5) : part des tirages réels qui auraient passé la méthode
    (avec seulement les tirages précédents) et part de grilles au hasard placées aux mêmes dates.
    Les règles « 6 et 7 éléments » restent appliquées. Les premiers tirages sont ignorés (trop peu d'historique)."""
    rng = np.random.default_rng(graine)
    idx = list(range(min(premiers_ignores, max(len(h) - 1, 0)), len(h)))
    idx = [i for i in idx if i > 0]
    if not idx:
        return []
    jours = np.array([(d - h.dates[0]).days for d in h.dates])

    def mesures(grilles, dreams, i):
        c = elements_communs(h.tranche(0, i), grilles, dreams)
        age = (jours[i] - jours[:i])[None, :]
        a4 = np.where(c >= 4, age, 10 ** 6).min(axis=1)
        a5 = np.where(c >= 5, age, 10 ** 6).min(axis=1)
        return a4, a5, c.max(axis=1)

    r4, r5, rmax, h4, h5, hmax = [], [], [], [], [], []
    for i in idx:
        a4, a5, m = mesures(h.nums[i:i + 1], h.dreams[i:i + 1], i)
        r4.append(a4[0]); r5.append(a5[0]); rmax.append(m[0])
        g = np.sort(np.argsort(rng.random((par_tirage, regles.numeros_total)), axis=1)[:, :6] + 1, axis=1)
        d = rng.integers(1, regles.dreams_total + 1, par_tirage)
        a4, a5, m = mesures(g, d, i)
        h4.append(a4); h5.append(a5); hmax.append(m)
    r4, r5, rmax = np.array(r4), np.array(r5), np.array(rmax)
    h4, h5, hmax = np.concatenate(h4), np.concatenate(h5), np.concatenate(hmax)
    out = []
    for t4 in t4s:
        for t5 in t5s:
            ok_r = (r4 >= t4) & (r5 >= t5) & (rmax < 6)
            ok_h = (h4 >= t4) & (h5 >= t5) & (hmax < 6)
            x, n, y, m = int(ok_r.sum()), len(ok_r), int(ok_h.sum()), len(ok_h)
            out.append({"t4": int(t4), "t5": int(t5), "part_reels": x / n, "part_hasard": y / m,
                        "ecart": x / n - y / m, "p_valeur": p_valeur_proportions(x, n, y, m),
                        "nb_reels": n, "debut": h.dates[idx[0]]})
    return out


def jeu_rares(h, regles):
    """L'EuroDreams vu par le rétro-test « grilles rares contre hasard » (keno/rares.py)."""
    from keno.rares import Jeu
    from .moteur import montant

    def table(i: int) -> np.ndarray:
        t = np.zeros((7, 2))
        for k in range(7):
            for d in range(2):
                r = regles.rang(k, bool(d))
                t[k, d] = montant(h, i, r, regles)[0] if r else 0.0
        return t
    return Jeu("EuroDreams", h.nums, h.dreams.reshape(-1, 1), regles.numeros_total, regles.dreams_total,
               regles.prix(6, 1), np.ones(len(h), dtype=bool), np.arange(len(h)), table, h.dates)
