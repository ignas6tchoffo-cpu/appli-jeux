"""Rétro-test « avec ton budget » des deux méthodes (actuelle et audacieuse), des favoris et du hasard.

Joué sur des courses jamais vues (depuis le début du test, 2024 par défaut) avec les vrais rapports :
- scénario A : un Quinté+ unitaire à 2 € chaque jour ;
- scénario B : le même ticket avec l'option Max (3 €) chaque jour — numéro Max fixe (7) et moyenne des 30 numéros ;
- scénario C : 3 € avec Max, seulement le samedi et le dimanche ;
- en plus : un Quarté+ unitaire (1,50 €) et un Simple gagnant par jour.
Pour chaque ligne (stratégie × canal) : misé, gagné, % rendu, jours gagnants, jours à 50 € / 500 € / 1 000 € /
5 000 € et plus, plus gros gain (avec et sans Max), pire série de jours perdants, pire baisse de la cagnotte.
"""
from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import audacieuse as AU
from . import rupture as RU
from .config import Regles, charger_regles
from .modele import Modele
from .tickets import Ticket, gain_ticket

STRATS = [AU.NOM_ACTUELLE, AU.NOM, RU.NOM, "Favoris (cote)", "Hasard"]
SC_A = "A · Quinté+ 2 € chaque jour"
SC_B = "B · Quinté+ 3 € avec Max chaque jour (numéro 7)"
SC_B30 = "B' · Quinté+ 3 € avec Max chaque jour (moyenne des 30 numéros)"
SC_C = "C · Quinté+ 3 € avec Max, samedi et dimanche"
SC_Q = "Quarté+ unitaire 1,50 € chaque jour"
SC_S = "Simple gagnant chaque jour"
SCENARIOS = [SC_A, SC_B, SC_B30, SC_C, SC_Q, SC_S]
SEUILS = (50, 500, 1000, 5000)
NUM_MAX = 7


def probas(d: pd.DataFrame, m: Modele) -> pd.DataFrame:
    d = d.copy()
    d["force"] = m.force(d)
    e = np.exp(d["force"] - d.groupby("course_id")["force"].transform("max"))
    d["p_gagne"] = e / e.groupby(d["course_id"]).transform("sum")
    return d


def _resume(jours: List[dict]) -> dict:
    """jours : liste de {date, mise, gain, sans_max, libs} -> chiffres du tableau."""
    if not jours:
        return {}
    mise = np.array([j["mise"] for j in jours])
    gain = np.array([j["gain"] for j in jours])
    solde = np.cumsum(gain - mise)
    pic = np.maximum.accumulate(np.concatenate([[0.0], solde]))[1:]
    serie, pire = 0, 0
    for g in gain:
        serie = serie + 1 if g <= 0 else 0
        pire = max(pire, serie)
    i = int(np.argmax(gain))
    out = {"Jours joués": len(jours), "Jours gagnés": int((gain > 0).sum()),
           "Misé (€)": float(mise.sum()), "Gagné (€)": float(gain.sum()),
           "Bilan (€)": float(gain.sum() - mise.sum()),
           "% rendu": 100 * float(gain.sum() / mise.sum()) if mise.sum() else np.nan,
           "% jours gagnants": 100 * float((gain > 0).mean())}
    for s in SEUILS:
        out[f"Jours ≥ {s} €"] = int((gain >= s).sum())
    out.update({"Plus gros gain (€)": float(gain[i]), "Sans Max (€)": float(jours[i]["sans_max"]) if gain[i] > 0 else 0.0,
                "Date du plus gros gain": jours[i]["date"] if gain[i] > 0 else "",
                "Rang payé": "; ".join(jours[i]["libs"]) if gain[i] > 0 else "",
                "Pire série sans gain (jours)": pire, "Pire baisse (€)": float((pic - solde).max())})
    return out


def _moyenne(res: List[dict]) -> dict:
    """Moyenne de plusieurs joueurs au hasard (chiffres) ; textes du joueur médian."""
    if not res:
        return {}
    out = {}
    for k in res[0]:
        v = [r[k] for r in res]
        out[k] = float(np.mean(v)) if isinstance(v[0], (int, float, np.floating, np.integer)) else ""
    med = sorted(res, key=lambda r: r["Plus gros gain (€)"])[len(res) // 2]
    out["Date du plus gros gain"] = med["Date du plus gros gain"]
    out["Rang payé"] = med["Rang payé"]
    return out


def retro_budget(f: pd.DataFrame, m: Modele, rap: Dict[int, List[dict]], np_: Dict[int, List[int]],
                 tirages_max: Dict[int, Dict[int, float]], debut: str, fin: Optional[str] = None,
                 R: Optional[Regles] = None, n_hasard: int = 20) -> dict:
    """tirages_max : {course_id: {numéro: coef}}. Renvoie {'tableau', 'gros_jours', 'detail', 'profil', ...}."""
    R = R or charger_regles()
    rng = np.random.default_rng(int(R.valeur("retro", "graine", defaut=2024)))
    d = f[(f["date_course"] >= debut) & f["cote"].notna() & f["arrivee"].notna()]
    if fin:
        d = d[d["date_course"] <= fin]
    d = probas(d, m)
    # jours[(scénario, stratégie, canal, joueur)] = liste de jours
    jours: Dict[tuple, List[dict]] = {}
    detail, profil = [], []

    def jouer(sc, strat, canal, joueur, t: Ticket, cid, jour, lignes, fav, tirage=None, moyenne_max=False):
        if not any(l["canal"] == canal and l["type_pari"] == t.pari for l in lignes):
            return None
        sans, libs = gain_ticket(t, lignes, np_.get(cid, []), R, favoris=fav)
        g = sans
        if t.avec_max() and sans > 0 and tirage:
            if moyenne_max:
                g = float(np.mean([gain_ticket(Ticket(t.pari, t.formule, t.chevaux, canal=canal, max_num=n), lignes,
                                               np_.get(cid, []), R, favoris=fav, tirage_max=tirage)[0]
                                   for n in range(1, 31)]))
            else:
                g, libs = gain_ticket(t, lignes, np_.get(cid, []), R, favoris=fav, tirage_max=tirage)
        jours.setdefault((sc, strat, canal, joueur), []).append(
            {"date": jour, "mise": t.cout(R), "gain": g, "sans_max": sans, "libs": libs})
        return g

    # dans l'ordre des dates (les numéros de course en base ne sont pas chronologiques) : séries et baisses justes
    for cid, g in d.sort_values(["date_course", "course_id"]).groupby("course_id", sort=False):
        cid = int(cid)
        if len(g) < 8:
            continue
        lignes = rap.get(cid, [])
        if not any(l["type_pari"] == "QUINTE_PLUS" for l in lignes):
            continue
        g = g.reset_index(drop=True)
        jour = str(g["date_course"].iloc[0])
        week_end = date.fromisoformat(jour).weekday() >= 5
        fav = [int(x) for x in g.sort_values("rang_cote")["num"]]
        nums = [int(x) for x in g["num"]]
        actuelle = [int(x) for x in g.sort_values("force", ascending=False)["num"]]
        aud5, info = AU.ticket_course(g, R, 5)
        aud4, _ = AU.ticket_course(g, R, 4)
        sg = AU.simple_sous_joue(g, R)
        rup = RU.classement(g, R)
        tirage = tirages_max.get(cid) or {}
        choix = {AU.NOM_ACTUELLE: [(actuelle[:5], actuelle[:4], actuelle[0])],
                 AU.NOM: [(aud5, aud4, sg)],
                 RU.NOM: [(rup[:5], rup[:4], RU.simple(g, R))],
                 "Favoris (cote)": [(fav[:5], fav[:4], fav[0])],
                 "Hasard": []}
        for _ in range(n_hasard):
            h = [int(x) for x in rng.permutation(nums)]
            choix["Hasard"].append((h[:5], h[:4], h[0]))
        ligne = {"course_id": cid, "date_course": jour}
        for strat, liste in choix.items():
            for joueur, (c5, c4, c1) in enumerate(liste):
                for canal in ("pdv", "internet"):
                    ga = jouer(SC_A, strat, canal, joueur, Ticket("QUINTE_PLUS", "unitaire", c5, canal=canal),
                               cid, jour, lignes, fav)
                    tm = Ticket("QUINTE_PLUS", "unitaire", c5, canal=canal, max_num=NUM_MAX)
                    jouer(SC_B, strat, canal, joueur, tm, cid, jour, lignes, fav, tirage)
                    jouer(SC_B30, strat, canal, joueur, tm, cid, jour, lignes, fav, tirage, moyenne_max=True)
                    if week_end:
                        jouer(SC_C, strat, canal, joueur, tm, cid, jour, lignes, fav, tirage)
                    jouer(SC_Q, strat, canal, joueur, Ticket("QUARTE_PLUS", "unitaire", c4, canal=canal),
                          cid, jour, lignes, fav)
                    if c1 is not None:
                        jouer(SC_S, strat, canal, joueur, Ticket("SIMPLE_GAGNANT", "unitaire", [c1], canal=canal),
                              cid, jour, lignes, fav)
                    if canal == "pdv" and strat != "Hasard" and ga is not None:
                        ligne[strat] = ga
        detail.append(ligne)
        # profil des chevaux choisis (pour l'étude de chaque méthode)
        cote = dict(zip(g["num"].astype(int), g["cote"]))
        place = dict(zip(g["num"].astype(int), g["place"]))
        for strat, c5 in ((AU.NOM_ACTUELLE, actuelle[:5]), (AU.NOM, aud5), (RU.NOM, rup[:5]), ("Favoris (cote)", fav[:5])):
            cs = [cote[n] for n in c5]
            profil.append({"Stratégie": strat, "course_id": cid, "date_course": jour, "cotes": cs,
                           "cote_moyenne": float(np.mean(cs)), "outsiders": sum(1 for x in cs if x > 20),
                           "favoris_dedans": len(set(c5) & set(fav[:5])),
                           "dans_arrivee": sum(1 for n in c5 if place.get(n) and place[n] <= 5),
                           "ouverte": RU.ouverte(g),
                           "p_desordre": info.get("p_desordre") if strat == AU.NOM else None,
                           "q_desordre": info.get("q_desordre") if strat == AU.NOM else None})
    lignes_tab = []
    for sc in SCENARIOS:
        for strat in STRATS:
            for canal in ("pdv", "internet"):
                cles = [k for k in jours if k[:3] == (sc, strat, canal)]
                if not cles:
                    continue
                res = [_resume(jours[k]) for k in sorted(cles)]
                x = _moyenne(res) if strat == "Hasard" else res[0]
                lignes_tab.append({"Scénario": sc, "Stratégie": strat + (" (moyenne de 20 joueurs)" if strat == "Hasard" else ""),
                                   "Canal": "Point de vente" if canal == "pdv" else "Internet", **x})
    gros = []
    for (sc, strat, canal, joueur), js in jours.items():
        if strat == "Hasard" or sc not in (SC_A, SC_B, SC_Q, SC_S):
            continue
        for j in js:
            if j["gain"] >= 50:
                gros.append({"Date": j["date"], "Stratégie": strat, "Jeu": sc, "Canal": "Point de vente" if canal == "pdv"
                             else "Internet", "Gain (€)": j["gain"], "Sans Max (€)": j["sans_max"],
                             "Rang payé": "; ".join(j["libs"])})
    gros_df = pd.DataFrame(gros)
    if len(gros_df):
        gros_df = gros_df.sort_values("Gain (€)", ascending=False).reset_index(drop=True)
    return {"tableau": pd.DataFrame(lignes_tab), "gros_jours": gros_df, "detail": pd.DataFrame(detail),
            "profil": pd.DataFrame(profil), "courses": len(detail), "debut": debut}


def profil_methode(profil: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par stratégie : comment sont les chevaux choisis."""
    out = []
    for s, g in profil.groupby("Stratégie", sort=False):
        cs = np.concatenate([np.array(x, float) for x in g["cotes"]])
        out.append({"Méthode": s, "Courses": len(g), "Cote moyenne d'un cheval": float(np.mean(cs)),
                    "Cote médiane": float(np.median(cs)),
                    "Chevaux à moins de 5/1": 100 * float((cs < 5).mean()),
                    "Chevaux de 5 à 20/1": 100 * float(((cs >= 5) & (cs <= 20)).mean()),
                    "Chevaux à plus de 20/1": 100 * float((cs > 20).mean()),
                    "Tickets avec au moins un outsider (> 20/1)": 100 * float((g["outsiders"] > 0).mean()),
                    "Favoris de la cote dans le ticket (sur 5)": float(g["favoris_dedans"].mean()),
                    "Chevaux du ticket dans l'arrivée (sur 5)": float(g["dans_arrivee"].mean())})
    return pd.DataFrame(out)


def bandes_cotes(profil: pd.DataFrame) -> pd.DataFrame:
    bornes = [0, 3, 5, 8, 12, 20, 40, 10000]
    noms = ["< 3", "3-5", "5-8", "8-12", "12-20", "20-40", "> 40"]
    out = {}
    for s, g in profil.groupby("Stratégie", sort=False):
        cs = np.concatenate([np.array(x, float) for x in g["cotes"]])
        h = np.histogram(cs, bornes)[0]
        out[s] = 100 * h / max(1, h.sum())
    t = pd.DataFrame(out, index=noms)
    t.index.name = "Cote"
    return t.reset_index()


def conclusion(tab: pd.DataFrame) -> List[str]:
    """Phrases simples et honnêtes à partir du tableau (point de vente, scénarios A et B)."""
    out = []
    if not len(tab):
        return ["Pas assez de courses pour le rétro-test."]

    def ligne(sc, strat):
        r = tab[(tab["Scénario"] == sc) & (tab["Stratégie"].str.startswith(strat)) & (tab["Canal"] == "Point de vente")]
        return r.iloc[0] if len(r) else None

    a, b, h = ligne(SC_A, AU.NOM), ligne(SC_A, AU.NOM_ACTUELLE), ligne(SC_A, "Hasard")
    if a is not None and b is not None:
        out.append(f"Quinté+ 2 € par jour (point de vente), sur {int(a['Jours joués'])} jours : la méthode audacieuse "
                   f"rend {a['% rendu']:.0f} % de la mise, la méthode actuelle {b['% rendu']:.0f} %"
                   + (f", le hasard {h['% rendu']:.0f} %" if h is not None else "") + ".")
        out.append(f"Jours à 50 € ou plus : audacieuse {int(a['Jours ≥ 50 €'])}, actuelle {int(b['Jours ≥ 50 €'])} ; "
                   f"à 500 € ou plus : {int(a['Jours ≥ 500 €'])} contre {int(b['Jours ≥ 500 €'])}. "
                   f"Plus gros gain : {a['Plus gros gain (€)']:.0f} € contre {b['Plus gros gain (€)']:.0f} €.")
        out.append(f"Mais elle gagne moins souvent : {a['% jours gagnants']:.0f} % de jours gagnants contre "
                   f"{b['% jours gagnants']:.0f} %, et la pire série sans rien gagner est de "
                   f"{int(a['Pire série sans gain (jours)'])} jours (actuelle : {int(b['Pire série sans gain (jours)'])}).")
        if a["% rendu"] < 100:
            out.append("Comme toutes les méthodes, elle reste perdante sur la durée (le PMU garde environ 36 % des "
                       "mises) : elle change la FORME des gains (plus de chances de beaux jours), pas le fait qu'on "
                       "perd en moyenne.")
        else:
            out.append("Sur cette période elle a rendu plus que la mise, grâce à quelques gros jours : c'est fragile, "
                       "un seul gros gain en plus ou en moins change tout.")
    return out
