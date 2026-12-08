"""Rétro-test du Super Pick5 avec les vrais rapports (et de l'ancien Pick5, désordre seulement).

Pour chaque course terminée : les 3 méthodes, les favoris de la cote et le hasard ; tickets unitaire, combiné 6, 7, 8
et champ réduit (1 base + 6 associés). Gains calculés à mise entière puis réduits selon le Flexi choisi.
Attention : au Super Pick5, gagner = avoir les 5 premiers. Le Super Désordre = l'ordre exact à 2 chevaux inversés près.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from quinte import donnees as D
from quinte import melange as ML
from quinte.config import Regles, charger_regles
from quinte.rupture import course_ouverte
from quinte.tickets import Ticket, gain_ticket

from . import methodes as SM

TYPES = {"u": ("Unitaire (5 chevaux)", "unitaire", 5), "c6": ("Combiné 6", "combine", 6),
         "c7": ("Combiné 7", "combine", 7), "c8": ("Combiné 8", "combine", 8),
         "cr": ("Champ réduit 1 base + 6", "champ_reduit", 7),
         "cr2": ("Champ réduit 2 bases + 4", "champ_reduit", 6),
         "cr4": ("Champ réduit 4 bases + 4 (petit prix)", "champ_reduit", 8)}
BASES = {"cr": 1, "cr2": 2, "cr4": 4}     # nombre de bases (elles gardent leur place sur le ticket)
TYPES_DE_BASE = list(TYPES)               # calculés d'office ; les formules ci-dessous à la demande (plus long)
for _n in (9, 10, 11):
    TYPES[f"c{_n}"] = (f"Combiné {_n}", "combine", _n)
for _b in (1, 2, 3, 4):
    for _a in range(4, 13):
        TYPES[f"b{_b}a{_a}"] = (f"Champ réduit {_b} base{'s' if _b > 1 else ''} + {_a} associés", "champ_reduit",
                                _b + _a)
        BASES[f"b{_b}a{_a}"] = _b
for _b in (3, 4):
    TYPES[f"t{_b}"] = (f"Champ total {_b} bases + tous les autres", "champ_total", 99)
    BASES[f"t{_b}"] = _b
STRATS = SM.METHODES + [SM.PRONO, "Favoris (cote)", "Hasard"]
SEUILS = (50, 500, 1000, 5000)


def ticket(pari: str, typ: str, nums: List[int], canal: str) -> Optional[Ticket]:
    _, formule, n = TYPES[typ]
    if formule == "champ_total":
        nb = BASES[typ]
        return Ticket(pari, "champ_total", nums[nb:], bases=nums[:nb], canal=canal) if len(nums) >= 5 else None
    if len(nums) < n:
        return None
    if formule == "champ_reduit":
        nb = BASES.get(typ, 1)
        return Ticket(pari, "champ_reduit", nums[nb:n], bases=nums[:nb], canal=canal)
    return Ticket(pari, formule, nums[:n], canal=canal)


def rang_paye(libs: List[str]) -> str:
    low = " ".join(libs).lower()
    if "super d" in low:
        return "super désordre"
    if "désordre" in low or "desordre" in low:
        return "désordre"
    if "ordre" in low:
        return "ordre"
    return "désordre" if libs else ""


def arrivee_5(x) -> List[int]:
    """Les numéros des 5 premiers (6 en cas d'ex aequo) lus dans « arrivee »."""
    return [int(a) for a in str(x or "").replace("=", "-").split("-") if a.strip().isdigit()][:6]


def perdu_sur(nb: List[int], arr: List[int], nps: List[int]) -> bool:
    """Vrai si le ticket ne peut rien toucher : moins de 4 des 5 premiers et aucun non-partant dedans (calcul rapide,
    même résultat que gain_ticket)."""
    return len(arr) >= 5 and not (set(nb) & set(nps)) and len(set(nb) & set(arr)) < 4


def melange_seul(nom: str) -> Optional[str]:
    """« Mélange : rupture (addition) » -> la méthode rupture (une méthode seule notée comme un mélange)."""
    if not ML.est_melange(nom) or " + " in nom:
        return None
    court = nom.replace(f"{ML.PREFIXE} : ", "").rsplit(" (", 1)[0]
    return next((m for m, c in ML.COURTS.items() if c == court), None)


def jouer(t: pd.DataFrame, rap: Dict[int, List[dict]], np_: Dict[int, List[int]], pari: str = "SUPER_PICK5",
          jeu: str = "sp5", R: Optional[Regles] = None, n_hasard: int = 10, depuis: Optional[str] = None,
          jusqu_a: Optional[str] = None, prono: Optional[Dict[int, List[int]]] = None,
          melanges: Optional[List[tuple]] = None, seulement_melanges: bool = False,
          types: Optional[List[str]] = None) -> Dict[tuple, List[dict]]:
    """{(type, stratégie, canal, joueur): [jour...]} ; jour = date, prix (mise entière), gain (mise entière), rangs.
    prono : {course_id du tableau: pronostic PMU} (sans pronostic, la course n'est pas jouée par « Pronostic PMU »).
    melanges : [(méthodes, façon)] à jouer aussi, sous le nom ML.nom(...) ; chevaux = les premiers du mélange, écrits
    du mieux coté au moins bien coté (une méthode seule garde sa façon d'écrire : rupture, pronostic, hasard).
    seulement_melanges : ne joue que les mélanges (plus rapide)."""
    R = R or charger_regles()
    prono = prono or {}
    types = types or list(TYPES_DE_BASE)
    rng = np.random.default_rng(int(R.valeur("retro", "graine", defaut=2024)) + 55)
    d = t[(t["jeu"] == jeu) & t["arrivee"].notna() & (t["arrivee"] != "")]
    if depuis:
        d = d[d["date_course"] >= depuis]
    if jusqu_a:
        d = d[d["date_course"] <= jusqu_a]
    out: Dict[tuple, List[dict]] = {}
    for cid, g in d.sort_values(["date_course", "course_id"]).groupby("course_id", sort=False):
        loc = SM.id_local(int(cid))
        lignes = rap.get(loc, [])
        if not any(l["type_pari"] == pari for l in lignes) or len(g) < 8 or g["cote"].isna().all():
            continue
        g = g.reset_index(drop=True)
        cl = SM.classements(g, R, prono.get(int(cid)))
        jour = str(g["date_course"].iloc[0])
        ouverte = course_ouverte(g["cote"].min(), g["discipline"].iloc[0], g["categorie_course"].iloc[0])
        wd = pd.Timestamp(jour).weekday()
        nums = [int(x) for x in g["num"]]
        arrivee = "-".join(str(g["arrivee"].iloc[0]).split("-")[:5])
        source = str(g["source_cote"].iloc[0]) if "source_cote" in g else ""
        tirages = [[int(x) for x in rng.permutation(nums)] for _ in range(n_hasard)]   # toujours tirés (même suite)
        choix = {} if seulement_melanges else {s: [cl[s]] for s in cl}
        if not seulement_melanges:
            choix["Hasard"] = tirages
        if melanges:
            cls = dict(cl)
            cls[ML.HASARD] = ML.hasard(int(cid), nums)
            cotes = dict(zip(g["num"].astype(int), g["cote"].astype(float)))
            for choisies, facon in melanges:
                if all(m in cls for m in choisies):      # pronostic PMU absent : ce mélange ne joue pas ce jour-là
                    choix[ML.nom(choisies, facon)] = [ML.melanger(cls, choisies, facon, cotes, nums)]
        arr5 = arrivee_5(g["arrivee"].iloc[0])
        nps = np_.get(loc, [])
        for strat, listes in choix.items():
            seule = melange_seul(strat)
            propre = strat in (SM.NOM_RUPTURE, SM.PRONO) or seule in (SM.NOM_RUPTURE, SM.PRONO, ML.HASARD)
            for joueur, c in enumerate(listes):
                for canal in ("pdv", "internet"):
                    if not any(l["canal"] == canal and l["type_pari"] == pari for l in lignes):
                        continue
                    for typ in types:
                        n = TYPES[typ][2]
                        if strat in SM.METHODES or strat == "Favoris (cote)":
                            nb = SM.ticket_methode(strat, c, g, n)
                        elif ML.est_melange(strat) and not propre:   # mélange : écrit par cote, comme les méthodes
                            nb = SM.ordre_ecrit(list(c[:n]), g)
                        else:
                            nb = list(c[:n])
                        if typ == "cr":
                            nb = list(c[:n])          # la base = le n°1 de la méthode
                        elif TYPES[typ][1] == "champ_total":   # bases = les premiers de la méthode + tous les autres
                            b = BASES[typ]
                            reste = [x for x in c if x not in c[:b]] + [x for x in nums if x not in c]
                            nb = list(c[:b]) + (reste if propre else SM.ordre_ecrit(reste, g))
                        elif typ in BASES:   # bases = les premiers de la méthode, associés écrits par cote
                            b = BASES[typ]
                            nb = list(c[:b]) + (list(c[b:n]) if propre else SM.ordre_ecrit(list(c[b:n]), g))
                        tk = ticket(pari, typ, nb, canal)
                        if tk is None:
                            continue
                        sans_np = not (set(nb) & set(nps))
                        if perdu_sur(nb, arr5, nps) or (sans_np and len(arr5) == 5 and not set(tk.bases) <= set(arr5)):
                            gain, libs = 0.0, []
                        else:
                            gain, libs = gain_ticket(tk, lignes, nps, R, arrivee=arr5 if len(arr5) == 5 else None)
                        prix = tk.cout_pari(R)
                        prix_sp5 = prix if pari == "SUPER_PICK5" else Ticket(
                            "SUPER_PICK5", tk.formule, tk.chevaux, bases=tk.bases, canal=canal).cout_pari(R)
                        out.setdefault((typ, strat, canal, joueur), []).append(
                            {"date": jour, "prix": prix, "prix_sp5": prix_sp5, "gain": gain, "rang": rang_paye(libs),
                             "ouverte": ouverte, "wd": wd, "partants": len(g), "course_id": loc,
                             "chevaux": list(nb), "arrivee": arrivee, "source_cote": source})
    return out


def detail(res: Dict[tuple, List[dict]], typ: str, canal: str = "pdv", flexi: int = 100,
           strategies: Optional[List[str]] = None) -> pd.DataFrame:
    """Course par course : arrivée, cote utilisée pour choisir, chevaux du ticket de chaque méthode (ordre écrit ;
    champ réduit : la base d'abord), s'il avait les 5 premiers, rang payé et gain (Flexi compris)."""
    strategies = strategies or (SM.METHODES + ["Favoris (cote)"])
    f = flexi / 100
    lignes = []
    for (t, s, c, j), jours in res.items():
        if t != typ or c != canal or s not in strategies or j != 0:
            continue
        for x in jours:
            arr = [a for a in str(x.get("arrivee", "")).replace("=", "-").split("-") if a.strip().isdigit()][:5]
            ch = x.get("chevaux", [])
            lignes.append({"Date": x["date"], "Arrivée (5 premiers)": x.get("arrivee", ""), "Cote utilisée": x.get("source_cote", ""),
                           "Méthode": s, "Chevaux (ordre écrit)": "-".join(map(str, ch)),
                           "A les 5": "oui" if arr and {int(a) for a in arr} <= set(ch) else "non",
                           "Rang payé": x["rang"] or "", "Mise": round(x["prix"] * f, 2), "Gain": round(x["gain"] * f, 2)})
    if not lignes:
        return pd.DataFrame()
    ordre = {m: i for i, m in enumerate(strategies)}
    out = pd.DataFrame(lignes)
    return out.sort_values(["Date", "Méthode"], key=lambda col: col.map(ordre) if col.name == "Méthode" else col,
                           ascending=[False, True]).reset_index(drop=True)


def garder(j: dict, jours: str) -> bool:
    if jours == "ouvertes":
        return bool(j["ouverte"])
    if jours == "weekend":
        return j["wd"] >= 5
    return True


def resume(jours: List[dict], flexi: int = 100) -> dict:
    if not jours:
        return {}
    jours = sorted(jours, key=lambda j: j["date"])
    f = flexi / 100
    mise = np.array([j["prix"] * f for j in jours])
    g = np.array([j["gain"] * f for j in jours])
    serie = pire = 0
    for x in g:
        serie = serie + 1 if x <= 0 else 0
        pire = max(pire, serie)
    srt = np.sort(g)[::-1]
    r = [j["rang"] for j in jours]
    out = {"jours": len(jours), "misé": mise.sum(), "gagné": g.sum(), "% rendu": 100 * g.sum() / mise.sum(),
           "% sans top1": 100 * (g.sum() - srt[0]) / mise.sum(), "% sans top3": 100 * (g.sum() - srt[:3].sum()) / mise.sum(),
           "jours gagnants": int((g > 0).sum()), "% jours gagnés": 100 * float((g > 0).mean()), "ordre": r.count("ordre"), "super désordre": r.count("super désordre"),
           "désordre": r.count("désordre")}
    for s in SEUILS:
        out[f"≥{s}"] = int((g >= s).sum())
    out.update({"plus gros": g.max(), "pire série": pire,
                "coût/jour": float(np.mean([j.get("prix_sp5", j["prix"]) for j in jours])) * f})
    return out


def tableau(res: Dict[tuple, List[dict]], typ: str, canal: str = "pdv", flexi: int = 100, jours: str = "tous",
            strats: Optional[List[str]] = None) -> pd.DataFrame:
    """Une ligne par stratégie (le hasard = moyenne des joueurs au hasard). strats : lignes voulues, dans l'ordre
    (par défaut STRATS ; on peut y ajouter des mélanges)."""
    lignes = []
    for strat in strats or STRATS:
        joueurs = [v for (t, s, c, _), v in res.items() if t == typ and s == strat and c == canal]
        if not joueurs:
            continue
        rs = [resume([j for j in v if garder(j, jours)], flexi) for v in joueurs]
        rs = [r for r in rs if r]
        if not rs:
            continue
        x = pd.DataFrame(rs).mean(numeric_only=True).to_dict()
        x["stratégie"] = strat if strat != "Hasard" else f"Hasard (moyenne de {len(rs)} joueurs)"
        lignes.append(x)
    return pd.DataFrame(lignes)


def classement_melanges(res: Dict[tuple, List[dict]], typ: str, canal: str = "pdv", flexi: int = 100,
                        jours: str = "tous", coupure: str = "2023-12-31") -> pd.DataFrame:
    """Tous les mélanges calculés (et les méthodes seules, notées « Mélange : x (addition) »), même colonnes que
    quinte.melange.classement_melanges pour pouvoir utiliser ML.cote_a_cote. Prudent = sans les 3 meilleurs jours."""
    f = flexi / 100
    lignes = []
    for (t, nm, c, _), js in res.items():
        if t != typ or c != canal or not ML.est_melange(nm):
            continue
        js = [j for j in js if garder(j, jours)]
        if not js:
            continue
        mise = sum(j["prix"] for j in js) * f
        gains = sorted((j["gain"] * f for j in js), reverse=True)
        a = [j for j in js if j["date"] <= coupure]
        b = [j for j in js if j["date"] > coupure]
        ma, ga = sum(j["prix"] for j in a) * f, sum(j["gain"] for j in a) * f
        mb, gb = sum(j["prix"] for j in b) * f, sum(j["gain"] for j in b) * f
        ng = sum(1 for x in gains if x > 0)
        lignes.append({"Mélange": nm, "Jours joués": len(js), "Jours gagnés": ng,
                       "% rendu": 100 * sum(gains) / mise if mise else 0.0,
                       "% sans les 3 meilleurs jours": 100 * (sum(gains) - sum(gains[:3])) / mise if mise else 0.0,
                       f"% rendu jusqu'au {coupure[8:10]}/{coupure[5:7]}/{coupure[:4]}": 100 * ga / ma if ma else np.nan,
                       "% rendu après": 100 * gb / mb if mb else np.nan, "Jours avant": len(a), "Jours après": len(b),
                       "% jours gagnants": 100 * ng / len(js), "Plus gros gain (€)": gains[0] if gains else 0.0})
    out = pd.DataFrame(lignes)
    return out.sort_values("% rendu", ascending=False).reset_index(drop=True) if len(out) else out


def seules_et_melanges() -> List[tuple]:
    """Les 6 méthodes seules (notées comme un mélange d'une seule méthode) + les 70 mélanges de 2 et 3 méthodes."""
    return [([m], "addition") for m in ML.SOURCES] + ML.tous_les_melanges()


def pronos(cnx_sp5, cnx_pick5=None) -> Dict[int, List[int]]:
    """Pronostics PMU des deux bases, avec les numéros de course du tableau (décalés)."""
    out = SM.pronostics(cnx_sp5, SM.DECALAGE["sp5"])
    out.update(SM.pronostics(cnx_pick5, SM.DECALAGE["pick5"]))
    return out


def donnees_retro(cnx_sp5, cnx_pick5=None, R: Optional[Regles] = None):
    """(table des partants avec méthodes, rapports par course SP5, non-partants SP5, idem Pick5)."""
    R = R or charger_regles()
    t = SM.tableau(cnx_sp5, R, cnx_pick5=cnx_pick5)
    rap = D.rapports_par_course(D.rapports(cnx_sp5))
    np_ = D.non_partants(cnx_sp5)
    rap5 = D.rapports_par_course(D.rapports(cnx_pick5)) if cnx_pick5 is not None else {}
    np5 = D.non_partants(cnx_pick5) if cnx_pick5 is not None else {}
    return t, rap, np_, rap5, np5
