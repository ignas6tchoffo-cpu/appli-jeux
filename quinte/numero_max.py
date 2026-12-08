"""Option Max du Quinté+ : historique des numéros tirés (x2, x10, x20), fréquences, retards et tests de méthodes.

Données : colonne courses.option_max (JSON « infosOptionMax » de l'API PMU), disponible depuis le 04/11/2023.
Le joueur choisit un numéro de 1 à 30 ; si son ticket Quinté+ gagne et que son numéro est tiré, le gain est
multiplié (x2, x10...). Le tirage est indépendant de la course : on vérifie ici qu'aucune méthode ne le prévoit.
"""
from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

N = 30


def coefs(option_max: Optional[str]) -> Dict[int, float]:
    """JSON infosOptionMax -> {numéro: coefficient} (le plus fort si un numéro apparaît deux fois). {} si pas de tirage."""
    if not option_max:
        return {}
    try:
        o = json.loads(option_max) if isinstance(option_max, str) else option_max
    except ValueError:
        return {}
    out: Dict[int, float] = {}
    for t in (o or {}).get("tirage") or []:
        for n in t.get("numeros") or []:
            out[int(n)] = max(out.get(int(n), 1.0), float(t.get("coef") or 1))
    return out


def tirages(cnx: sqlite3.Connection) -> pd.DataFrame:
    """Une ligne par jour avec tirage : date, course_id, coefs (dict), x2 (liste), gros (x10/x20), nb_x2, coef_gros."""
    lignes = []
    for d, cid, o in cnx.execute("SELECT date_course, id, option_max FROM courses WHERE option_max LIKE '%tirage%' "
                                 "ORDER BY date_course, reunion, course"):
        c = coefs(o)
        if not c:
            continue
        x2 = sorted(n for n, v in c.items() if v == 2)
        gros = sorted(n for n, v in c.items() if v >= 10)
        lignes.append({"date_course": d, "course_id": cid, "coefs": c, "x2": x2, "gros": gros, "nb_x2": len(x2),
                       "nb_gros": len(gros), "coef_gros": max([c[n] for n in gros], default=0.0),
                       "bonus_moyen": sum(v - 1 for v in c.values()) / N})
    return pd.DataFrame(lignes)


def periodes(t: pd.DataFrame) -> pd.DataFrame:
    """Périodes où les règles du tirage étaient les mêmes (nombre de x2, de gros numéros, coefficient du gros)."""
    out = []
    for _, r in t.iterrows():
        cle = (r["nb_x2"], r["nb_gros"], r["coef_gros"])
        if out and out[-1]["cle"] == cle:
            out[-1]["fin"] = r["date_course"]
            out[-1]["jours"] += 1
        else:
            out.append({"cle": cle, "debut": r["date_course"], "fin": r["date_course"], "jours": 1})
    return pd.DataFrame([{"Du": o["debut"], "Au": o["fin"], "Jours": o["jours"], "Numéros x2": o["cle"][0],
                          "Gros numéros": f"{o['cle'][1]} × x{o['cle'][2]:g}"} for o in out])


def _series(t: pd.DataFrame, quoi: str) -> List[set]:
    if quoi == "x10":
        return [set(x) for x in t["gros"]]
    if quoi == "x2":
        return [set(x) for x in t["x2"]]
    return [set(c) for c in t["coefs"]]


def chi2_sf(x: float, k: int) -> float:
    """Probabilité qu'un khi-deux à k degrés de liberté dépasse x (sans scipy : série de la gamma incomplète)."""
    a, xx = k / 2.0, x / 2.0
    if xx <= 0:
        return 1.0
    if xx < a + 1:
        s = term = 1.0 / a
        n = 1
        while abs(term) > 1e-12 * abs(s) and n < 1000:
            term *= xx / (a + n)
            s += term
            n += 1
        return max(0.0, 1.0 - s * math.exp(-xx + a * math.log(xx) - math.lgamma(a)))
    # fraction continue (Lentz)
    b, c, d = xx + 1 - a, 1e300, 1 / (xx + 1 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = b + an / c
        c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        if abs(d * c - 1) < 1e-12:
            break
    return min(1.0, math.exp(-xx + a * math.log(xx) - math.lgamma(a)) * h)


def frequences(t: pd.DataFrame, quoi: str = "x10") -> dict:
    """Sorties de chaque numéro, test d'uniformité (khi-deux) et retards actuels."""
    s = _series(t, quoi)
    cnt = Counter(n for x in s for n in x)
    obs = np.array([cnt.get(i, 0) for i in range(1, N + 1)], float)
    att = obs.sum() / N if obs.sum() else 0.0
    x = float(((obs - att) ** 2 / att).sum()) if att else 0.0
    dernier = {}
    for i, x_ in enumerate(s):
        for n in x_:
            dernier[n] = i
    retard = {n: (len(s) - 1 - dernier[n]) if n in dernier else len(s) for n in range(1, N + 1)}
    tab = pd.DataFrame({"Numéro": range(1, N + 1), "Sorties": obs.astype(int),
                        "Attendu": round(att, 1), "Écart à l'attendu": (obs - att).round(1),
                        "Retard actuel (tirages)": [retard[n] for n in range(1, N + 1)]})
    return {"tableau": tab, "khi2": x, "p": chi2_sf(x, N - 1), "attendu": att, "tirages": len(s)}


def ecarts(t: pd.DataFrame, quoi: str = "x10") -> pd.DataFrame:
    """Nombre de tirages entre deux sorties d'un même numéro, comparé à la loi du hasard (loi géométrique)."""
    s = _series(t, quoi)
    p = np.mean([len(x) for x in s]) / N if s else 0.0
    dernier, g = {}, []
    for i, x in enumerate(s):
        for n in x:
            if n in dernier:
                g.append(i - dernier[n])
            dernier[n] = i
    g = np.array(g)
    lignes = []
    for a, b in ((1, 1), (2, 5), (6, 15), (16, 30), (31, 60), (61, 10 ** 6)):
        obs = float(((g >= a) & (g <= b)).mean()) if len(g) else 0.0
        th = (1 - p) ** (a - 1) - (1 - p) ** b if p else 0.0
        lignes.append({"Revient après": f"{a} tirage" if a == b else (f"{a} à {b} tirages" if b < 10 ** 6 else f"plus de {a - 1}"),
                       "Observé": obs, "Pur hasard": th})
    out = pd.DataFrame(lignes)
    out.attrs.update(moyen=float(g.mean()) if len(g) else 0.0, theorie=1 / p if p else 0.0,
                     maximum=int(g.max()) if len(g) else 0)
    return out


METHODES = ["Toujours le même numéro (7)", "Le plus sorti en x10", "Le plus en retard en x10",
            "Rejouer le x10 de la veille", "Le plus sorti (x2 + x10)", "Le plus en retard (x2 + x10)", "Au hasard"]


def tester_methodes(t: pd.DataFrame, depart: int = 30, graine: int = 1) -> pd.DataFrame:
    """Chaque jour, on choisit un numéro avec ce qu'on savait LA VEILLE (pas de triche), puis on regarde le tirage."""
    rng = np.random.default_rng(graine)
    res = {m: [0, 0, 0, 0.0] for m in METHODES}
    cnt_g, cnt_a, der_g, der_a = Counter(), Counter(), {}, {}
    rows = t.to_dict("records")
    for i, r in enumerate(rows):
        if i >= depart:
            choix = {
                METHODES[0]: 7,
                METHODES[1]: max(range(1, N + 1), key=lambda n: (cnt_g[n], -n)),
                METHODES[2]: max(range(1, N + 1), key=lambda n: (i - der_g.get(n, -1), -n)),
                METHODES[3]: (rows[i - 1]["gros"] or [1])[0],
                METHODES[4]: max(range(1, N + 1), key=lambda n: (cnt_a[n], -n)),
                METHODES[5]: max(range(1, N + 1), key=lambda n: (i - der_a.get(n, -1), -n)),
                METHODES[6]: int(rng.integers(1, N + 1)),
            }
            for m, n in choix.items():
                co = r["coefs"].get(n, 1.0)
                x = res[m]
                x[0] += 1
                x[1] += co >= 10
                x[2] += co > 1
                x[3] += co - 1
        for n in r["gros"]:
            cnt_g[n] += 1
            der_g[n] = i
        for n in r["coefs"]:
            cnt_a[n] += 1
            der_a[n] = i
    sub = rows[depart:]
    th_gros = float(np.mean([len(r["gros"]) for r in sub]) / N) if sub else 0.0
    th_mult = float(np.mean([len(r["coefs"]) for r in sub]) / N) if sub else 0.0
    th_bonus = float(np.mean([r["bonus_moyen"] for r in sub])) if sub else 0.0
    lignes = [{"Méthode": "Pur hasard (théorie)", "Jours": len(sub), "x10 trouvé": th_gros,
               "Un multiplicateur (x2 ou x10)": th_mult, "Multiplicateur moyen gagné": th_bonus}]
    for m, (j, g, a, b) in res.items():
        lignes.append({"Méthode": m, "Jours": j, "x10 trouvé": g / j if j else 0.0,
                       "Un multiplicateur (x2 ou x10)": a / j if j else 0.0,
                       "Multiplicateur moyen gagné": b / j if j else 0.0})
    return pd.DataFrame(lignes)


def rendement_option(gains_jour: pd.DataFrame, t: pd.DataFrame, mise: float = 2.0, prix_option: float = 1.0) -> dict:
    """gains_jour : course_id, gain (gain du ticket Quinté+ ce jour-là, sans Max). Espérance de l'option : le
    numéro est choisi au hasard (= moyenne sur les 30 numéros), ce qui vaut pour n'importe quelle méthode de choix."""
    m = gains_jour.merge(t[["course_id", "bonus_moyen"]], on="course_id")
    if not len(m):
        return {}
    gq = float(m["gain"].sum())
    extra = float((m["gain"] * m["bonus_moyen"]).sum())
    n = len(m)
    return {"jours": n, "mise_quinte": n * mise, "gain_quinte": gq, "rendu_quinte": gq / (n * mise),
            "cout_option": n * prix_option, "gain_option": extra, "rendu_option": extra / (n * prix_option),
            "rendu_ticket": (gq + extra) / (n * (mise + prix_option))}
