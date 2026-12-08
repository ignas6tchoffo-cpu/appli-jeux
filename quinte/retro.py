"""Rétro-test honnête : le modèle est appris sur 2016-2023, puis joué sur 2024 → aujourd'hui (jamais vu).

Comparés, avec les vrais rapports (point de vente et Internet) :
- notre méthode, les favoris de la cote, le pronostic PMU (quand il existe) et le hasard ;
- pour un Quinté+ unitaire (5 chevaux), un petit champ (combiné 6 chevaux = 6 combinaisons),
  et des paris Simple gagnant / Simple placé sur les chevaux « sous-cotés ».
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Regles, charger_regles
from .modele import Modele, probabilites, sous_cotes
from .tickets import Ticket, gain_ticket

STRATEGIES = ["Notre méthode", "Favoris (cote)", "Pronostic PMU", "Hasard"]
JEU_SG = "Simple gagnant (1 cheval)"
JEU_SP = "Simple placé (1 cheval)"


def classements(g: pd.DataFrame, prono: Dict[int, List[int]], rng: np.random.Generator, n_hasard: int):
    cid = int(g["course_id"].iloc[0])
    nums = [int(x) for x in g["num"]]
    out = {"Notre méthode": [int(x) for x in g.sort_values("force", ascending=False)["num"]],
           "Favoris (cote)": [int(x) for x in g.sort_values("rang_cote")["num"]]}
    if cid in prono:
        pr = [n for n in prono[cid] if n in set(nums)]
        if len(pr) >= 6:
            out["Pronostic PMU"] = pr
    out["Hasard"] = [list(rng.permutation(nums)) for _ in range(n_hasard)]
    return out


def retro_test(p: pd.DataFrame, m: Modele, rap: Dict[int, List[dict]], prono: Dict[int, List[int]],
               np_: Dict[int, List[int]], debut: str, fin: Optional[str] = None, R: Optional[Regles] = None) -> dict:
    """Renvoie {'tableau': DataFrame des résultats, 'courses': nb, 'detail': DataFrame par course}."""
    R = R or charger_regles()
    n_hasard = int(R.valeur("retro", "hasard_tirages", defaut=20))
    taille = int(R.valeur("retro", "champ_reduit_chevaux", defaut=6))
    rng = np.random.default_rng(int(R.valeur("retro", "graine", defaut=2024)))
    d = p[(p["date_course"] >= debut) & p["cote"].notna() & p["arrivee"].notna()]
    if fin:
        d = d[d["date_course"] <= fin]
    d = d.copy()
    d["force"] = m.force(d)
    pr = probabilites(d, d["force"].to_numpy(), tirages=500)
    d["p_gagne"] = pr["p_gagne"].to_numpy()
    d["sous_cote"] = sous_cotes(d["p_gagne"].to_numpy(), d["p_marche"].to_numpy(), R)
    res: Dict[tuple, dict] = {}
    detail = []
    favoris = {int(cid): [int(x) for x in g.sort_values("rang_cote")["num"]] for cid, g in d.groupby("course_id")}

    def compter(strat, jeu, canal, t: Ticket, cid, poids=1.0):
        lignes = rap.get(cid, [])
        if not any(l["canal"] == canal and l["type_pari"] == t.pari for l in lignes):
            return 0.0
        g, _ = gain_ticket(t, lignes, np_.get(cid, []), R, favoris=favoris.get(cid, ()))
        x = res.setdefault((strat, jeu, canal), {"Stratégie": strat, "Jeu": jeu, "Canal": canal, "Courses": 0.0,
                                                 "Misé (€)": 0.0, "Gagné (€)": 0.0, "Tickets gagnants": 0.0})
        x["Courses"] += poids
        x["Misé (€)"] += t.cout(R) * poids
        x["Gagné (€)"] += g * poids
        x["Tickets gagnants"] += (g > 0) * poids
        return g

    for cid, g in d.groupby("course_id"):
        cid = int(cid)
        if len(g) < 6:
            continue
        cl = classements(g, prono, rng, n_hasard)
        ligne = {"course_id": cid, "date_course": g["date_course"].iloc[0]}
        for strat, c in cl.items():
            listes = c if strat == "Hasard" else [c]
            poids = 1.0 / len(listes)
            for canal in ("pdv", "internet"):
                tot = 0.0
                for l in listes:
                    tot += compter(strat, "Quinté+ unitaire (2 €)", canal, Ticket("QUINTE_PLUS", "unitaire", l[:5], canal=canal), cid, poids)
                    compter(strat, f"Quinté+ combiné {taille} chevaux", canal,
                            Ticket("QUINTE_PLUS", "combine", l[:taille], canal=canal), cid, poids)
                if canal == "pdv":
                    ligne[strat] = tot * poids
        # Simple gagnant / placé : les « sous-cotés » de notre méthode, comparés au favori et à un cheval au hasard
        sc = [int(x) for x in g.loc[g["sous_cote"], "num"]]
        for canal in ("pdv", "internet"):
            for pari, jeu in (("SIMPLE_GAGNANT", JEU_SG), ("SIMPLE_PLACE", JEU_SP)):
                for n in sc:
                    compter("Notre méthode (sous-cotés seulement)", jeu, canal, Ticket(pari, "unitaire", [n], canal=canal), cid)
                compter("Notre méthode (son n°1)", jeu, canal,
                        Ticket(pari, "unitaire", cl["Notre méthode"][:1], canal=canal), cid)
                compter("Favori de la cote", jeu, canal, Ticket(pari, "unitaire", cl["Favoris (cote)"][:1], canal=canal), cid)
                h = int(rng.choice(g["num"].to_numpy()))
                compter("Hasard", jeu, canal, Ticket(pari, "unitaire", [h], canal=canal), cid)
        ligne["sous_cotes"] = len(sc)
        detail.append(ligne)
    tab = pd.DataFrame(list(res.values()))
    if len(tab):
        tab["Canal"] = tab["Canal"].map({"pdv": "Point de vente", "internet": "Internet"})
        tab["Solde (€)"] = tab["Gagné (€)"] - tab["Misé (€)"]
        tab["Rendu pour 1 € misé"] = tab["Gagné (€)"] / tab["Misé (€)"]
        tab["% rendu"] = 100 * tab["Gagné (€)"] / tab["Misé (€)"]
        tab["% jours gagnants"] = 100 * tab["Tickets gagnants"] / tab["Courses"]
        tab["Courses"] = tab["Courses"].round(0).astype(int)
        tab["Tickets gagnants"] = tab["Tickets gagnants"].round(1)
    return {"tableau": tab, "courses": d["course_id"].nunique(), "detail": pd.DataFrame(detail),
            "sous_cotes": int(d["sous_cote"].sum())}


def comparatif(tab: pd.DataFrame, jeu: str) -> pd.DataFrame:
    """Une ligne par stratégie ET par canal (point de vente, puis Internet en dessous), en % pour comparer."""
    t = tab[tab["Jeu"] == jeu]
    lignes = []
    for s in dict.fromkeys(list(t["Stratégie"])):
        for canal in ("Point de vente", "Internet"):
            r = t[(t["Stratégie"] == s) & (t["Canal"] == canal)]
            if not len(r):
                continue
            r = r.iloc[0]
            lignes.append({"Stratégie": s, "Canal": canal, "Courses (paris)": int(r["Courses"]),
                           "Jours gagnés": int(round(r["Courses"] * r["% jours gagnants"] / 100)),
                           "Misé (€)": r["Misé (€)"], "Gagné (€)": r["Gagné (€)"], "% rendu": r["% rendu"],
                           "% jours gagnants": r["% jours gagnants"]})
    return pd.DataFrame(lignes)


def verdict(tab: pd.DataFrame) -> List[str]:
    """Phrases honnêtes : bat-on le marché (les favoris) et le hasard ?"""
    out = []
    if not len(tab):
        return ["Pas assez de courses pour le rétro-test."]
    for jeu in tab["Jeu"].unique():
        for canal in ("Point de vente", "Internet"):
            t = tab[(tab["Jeu"] == jeu) & (tab["Canal"] == canal)].set_index("Stratégie")
            if "Notre méthode" not in t.index or "Favoris (cote)" not in t.index:
                continue
            a = t.loc["Notre méthode", "Rendu pour 1 € misé"]
            b = t.loc["Favoris (cote)", "Rendu pour 1 € misé"]
            texte = (f"{jeu}, {canal} : notre méthode rend {a:.2f} € pour 1 € misé, les favoris {b:.2f} €"
                     .replace(".", ","))
            if a < 1:
                texte += " → on PERD de l'argent"
            if a <= b:
                texte += " ; nous ne battons PAS le marché."
            else:
                texte += " ; mieux que les favoris sur cette période (peut être de la chance)."
            out.append(texte)
    return out
