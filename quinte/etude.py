"""Étude des favoris et des pronostiqueurs sur tout l'historique.

- favori = cheval à la plus petite cote ; « top 5 de la cote » = les 5 plus petites cotes ;
- outsider = cote supérieure à 20/1 (réglable) ;
- pronostic PMU = classement publié par le PMU avant la course (disponible seulement pour les courses récentes) ;
- rentabilité de stratégies naïves calculée avec les vrais rapports (point de vente et Internet).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Regles, charger_regles
from .donnees import bande_partants
from .tickets import Ticket, gain_ticket


def par_course(p: pd.DataFrame, R: Optional[Regles] = None) -> pd.DataFrame:
    """Une ligne par course (avec arrivée et cotes) : résultats du favori, du top 5 de la cote, des outsiders."""
    R = R or charger_regles()
    seuil = float(R.valeur("etude", "outsider_cote_min", defaut=20))
    d = p[p["cote"].notna() & p["arrivee"].notna()]
    lignes = []
    for cid, g in d.groupby("course_id"):
        if g["place"].isna().all() or (g["place"] == 1).sum() == 0:
            continue
        g = g.sort_values("rang_cote")
        fav = g.iloc[0]
        top5 = g.head(5)
        out5 = g[(g["cote"] > seuil) & (g["top5"] == 1)]
        lignes.append({
            "course_id": cid, "date_course": fav["date_course"], "discipline": fav["discipline_nom"],
            "hippodrome": fav["hippodrome"], "nb_partants": int(g["num"].count()),
            "bande_partants": bande_partants(int(g["num"].count())),
            "annee": str(fav["date_course"])[:4],
            "fav_gagne": int(fav["gagnant"]), "fav_top5": int(fav["top5"]), "fav_cote": float(fav["cote"]),
            "top5_dans_arrivee": int(top5["top5"].sum()),
            "top5_desordre": int(top5["top5"].sum() == 5),
            "outsiders_dans_5": int(len(out5)),
            "cote_gagnant": float(g.loc[g["gagnant"] == 1, "cote"].iloc[0]) if (g["gagnant"] == 1).any() else np.nan,
        })
    return pd.DataFrame(lignes)


def resume(pc: pd.DataFrame) -> dict:
    if not len(pc):
        return {}
    return {"courses": len(pc), "fav_gagne": pc["fav_gagne"].mean(), "fav_top5": pc["fav_top5"].mean(),
            "top5_moyen": pc["top5_dans_arrivee"].mean(), "top5_desordre": pc["top5_desordre"].mean(),
            "avec_outsider": (pc["outsiders_dans_5"] > 0).mean(), "outsiders_moyen": pc["outsiders_dans_5"].mean(),
            "cote_gagnant_mediane": pc["cote_gagnant"].median()}


def par_groupe(pc: pd.DataFrame, cle: str, mini: int = 30) -> pd.DataFrame:
    if not len(pc):
        return pd.DataFrame()
    g = pc.groupby(cle).agg(courses=("course_id", "count"), fav_gagne=("fav_gagne", "mean"),
                            fav_top5=("fav_top5", "mean"), top5_moyen=("top5_dans_arrivee", "mean"),
                            top5_desordre=("top5_desordre", "mean"),
                            avec_outsider=("outsiders_dans_5", lambda x: (x > 0).mean()))
    g["peu_de_courses"] = g["courses"] < mini
    return g.reset_index().sort_values("courses", ascending=False)


def par_bande_cote(p: pd.DataFrame, R: Optional[Regles] = None) -> pd.DataFrame:
    """Pour chaque tranche de cote : part des chevaux gagnants et dans les 5, comparée à ce que « promet » la cote."""
    R = R or charger_regles()
    bandes = R.valeur("etude", "bandes_cotes", defaut=[0, 3, 5, 8, 12, 20, 40, 1000])
    d = p[p["cote"].notna() & p["arrivee"].notna()].copy()
    if not len(d):
        return pd.DataFrame()
    noms = [f"{bandes[i]:g} à {bandes[i + 1]:g}" if bandes[i + 1] < 1000 else f"plus de {bandes[i]:g}"
            for i in range(len(bandes) - 1)]
    d["bande"] = pd.cut(d["cote"], bandes, labels=noms, right=True)
    g = d.groupby("bande", observed=True).agg(chevaux=("num", "count"), gagne=("gagnant", "mean"),
                                               top5=("top5", "mean"), p_marche=("p_marche", "mean"))
    return g.reset_index()


def profil_outsiders(p: pd.DataFrame, R: Optional[Regles] = None) -> pd.DataFrame:
    """Profil des outsiders (> 20/1) arrivés dans les 5, comparé aux outsiders qui n'y sont pas."""
    R = R or charger_regles()
    seuil = float(R.valeur("etude", "outsider_cote_min", defaut=20))
    d = p[(p["cote"] > seuil) & p["arrivee"].notna()]
    if not len(d):
        return pd.DataFrame()

    def prof(x: pd.DataFrame) -> dict:
        return {"Chevaux": len(x), "Cote médiane": x["cote"].median(), "Âge moyen": x["age"].mean(),
                "Gains moyens (€)": x["gains_carriere"].mean(),
                "Part de déferrés": x["deferre"].fillna("").str.startswith("DEFERRE").mean(),
                "Part avec changement de driver": x["driver_change"].fillna(0).mean(),
                "Part de « cote en baisse » (matin → départ)":
                    ((x["cote_matin"] > x["cote"]) & x["cote_matin"].notna()).mean()}

    return pd.DataFrame({"Outsiders dans les 5": prof(d[d["top5"] == 1]),
                         "Outsiders hors des 5": prof(d[d["top5"] == 0])}).T.reset_index().rename(
        columns={"index": ""})


def pronostic_pmu(p: pd.DataFrame, prono: Dict[int, List[int]]) -> pd.DataFrame:
    """Pour chaque course avec un pronostic PMU : combien de ses 5 premiers sont dans l'arrivée, son n°1 gagne-t-il,
    comparé au top 5 de la cote."""
    lignes = []
    d = p[p["arrivee"].notna()]
    for cid, g in d.groupby("course_id"):
        if cid not in prono or not (g["gagnant"] == 1).any():
            continue
        top = set(g.loc[g["top5"] == 1, "num"])
        gagnant = int(g.loc[g["gagnant"] == 1, "num"].iloc[0])
        pr = [n for n in prono[cid] if n in set(g["num"])][:5]
        cote5 = list(g.sort_values("rang_cote")["num"].head(5)) if g["cote"].notna().all() else []
        lignes.append({"course_id": cid, "date_course": g["date_course"].iloc[0],
                       "discipline": g["discipline_nom"].iloc[0], "bande_partants": bande_partants(len(g)),
                       "prono_n1_gagne": int(pr[0] == gagnant) if pr else 0,
                       "prono_dans_5": len(set(pr) & top), "prono_desordre": int(set(pr) == top),
                       "cote_dans_5": len(set(cote5) & top) if cote5 else np.nan,
                       "fav_gagne": int(cote5[0] == gagnant) if cote5 else np.nan})
    return pd.DataFrame(lignes)


# --- rentabilité de stratégies naïves ------------------------------------------------------------------------

def strategies_naives(p: pd.DataFrame, rap: Dict[int, List[dict]], prono: Dict[int, List[int]],
                      np_: Dict[int, List[int]], R: Optional[Regles] = None) -> pd.DataFrame:
    """Mise et gains réels de stratégies simples, séparément point de vente et Internet."""
    R = R or charger_regles()
    res: Dict[tuple, dict] = {}

    def ajouter(nom, canal, t: Ticket, cid):
        lignes = rap.get(cid, [])
        if not any(l["canal"] == canal and l["type_pari"] == t.pari for l in lignes):
            return
        g, _ = gain_ticket(t, lignes, np_.get(cid, []), R)
        x = res.setdefault((nom, canal), {"Stratégie": nom, "Canal": "Point de vente" if canal == "pdv" else "Internet",
                                          "Courses": 0, "Misé (€)": 0.0, "Gagné (€)": 0.0, "Tickets gagnants": 0})
        x["Courses"] += 1
        x["Misé (€)"] += t.cout(R)
        x["Gagné (€)"] += g
        x["Tickets gagnants"] += int(g > 0)

    d = p[p["cote"].notna() & p["arrivee"].notna()]
    for cid, g in d.groupby("course_id"):
        g = g.sort_values("rang_cote")
        cl = [int(x) for x in g["num"]]
        for canal in ("pdv", "internet"):
            ajouter("Quinté+ unitaire : les 5 favoris", canal, Ticket("QUINTE_PLUS", "unitaire", cl[:5], canal=canal), cid)
            if len(cl) >= 6:
                ajouter("Quinté+ combiné 6 favoris", canal, Ticket("QUINTE_PLUS", "combine", cl[:6], canal=canal), cid)
            ajouter("Simple gagnant sur le favori", canal, Ticket("SIMPLE_GAGNANT", "unitaire", cl[:1], canal=canal), cid)
            ajouter("Simple placé sur le favori", canal, Ticket("SIMPLE_PLACE", "unitaire", cl[:1], canal=canal), cid)
            if cid in prono:
                pr = [n for n in prono[cid] if n in set(cl)]
                if len(pr) >= 5:
                    ajouter("Quinté+ unitaire : pronostic PMU", canal,
                            Ticket("QUINTE_PLUS", "unitaire", pr[:5], canal=canal), cid)
                    ajouter("Simple gagnant : n°1 du pronostic PMU", canal,
                            Ticket("SIMPLE_GAGNANT", "unitaire", pr[:1], canal=canal), cid)
    out = pd.DataFrame(list(res.values()))
    if len(out):
        out["Solde (€)"] = out["Gagné (€)"] - out["Misé (€)"]
        out["Rendu pour 1 € misé"] = out["Gagné (€)"] / out["Misé (€)"]
    return out


def _v(x, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def conclusions(pc: pd.DataFrame, pp: pd.DataFrame, naives: pd.DataFrame, mini: int = 30) -> List[str]:
    """Phrases simples tirées des chiffres (aucune n'est écrite à l'avance)."""
    out = []
    if not len(pc):
        return ["Pas encore assez de courses importées pour conclure."]
    r = resume(pc)
    out.append(f"Sur {r['courses']} Quinté+, le favori (plus petite cote) gagne {100 * r['fav_gagne']:.0f} % du temps "
               f"et finit dans les 5 premiers {100 * r['fav_top5']:.0f} % du temps.")
    out.append(f"En moyenne, {_v(r['top5_moyen'])} des 5 favoris sont dans l'arrivée ; les 5 favoris forment "
               f"exactement l'arrivée (désordre) dans {_v(100 * r['top5_desordre'])} % des courses.")
    out.append(f"Au moins un outsider (cote > 20/1) est dans les 5 premiers dans {100 * r['avec_outsider']:.0f} % "
               f"des courses.")
    for cle, nom in (("discipline", "discipline"), ("bande_partants", "nombre de partants")):
        g = par_groupe(pc, cle, mini)
        g = g[~g["peu_de_courses"]]
        if len(g) >= 2:
            pire = g.sort_values("fav_top5").iloc[0]
            mieux = g.sort_values("fav_top5").iloc[-1]
            out.append(f"Par {nom} : le favori se trompe le plus en « {pire[cle]} » (dans les 5 : "
                       f"{100 * pire['fav_top5']:.0f} %) et le moins en « {mieux[cle]} » "
                       f"({100 * mieux['fav_top5']:.0f} %).")
    g = par_groupe(pc, "hippodrome", mini)
    g = g[~g["peu_de_courses"]]
    if len(g) >= 2:
        pire = g.sort_values("fav_top5").iloc[0]
        out.append(f"Hippodrome où le favori déçoit le plus (au moins {mini} courses) : {pire['hippodrome']} "
                   f"({100 * pire['fav_top5']:.0f} % dans les 5).")
    if len(pp):
        out.append(f"Pronostic PMU ({len(pp)} courses) : son n°1 gagne {100 * pp['prono_n1_gagne'].mean():.0f} % du "
                   f"temps ; {_v(pp['prono_dans_5'].mean())} de ses 5 chevaux sont dans l'arrivée, contre "
                   f"{_v(pp['cote_dans_5'].mean())} pour les 5 favoris de la cote.")
    if len(naives):
        best = naives.sort_values("Rendu pour 1 € misé").iloc[-1]
        out.append(f"Aucune stratégie simple n'est gagnante si le rendu est sous 1 € : la meilleure ici "
                   f"(« {best['Stratégie']} », {best['Canal']}) rend {_v(best['Rendu pour 1 € misé'], 2)} € pour 1 € "
                   f"misé." if best["Rendu pour 1 € misé"] < 1 else
                   f"Une stratégie simple a rendu plus que la mise sur la période : « {best['Stratégie']} » "
                   f"({best['Canal']}, {_v(best['Rendu pour 1 € misé'], 2)} € pour 1 €). Cela peut être de la chance : "
                   f"regarde le nombre de tickets gagnants.")
    return out
