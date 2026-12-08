"""Méthode « Mélange » du Quinté+ : on coche 2 méthodes ou plus et on mélange leurs classements.

Deux façons :
- « addition » : pour chaque cheval, on additionne ses rangs dans les méthodes cochées (rang 1 = le premier). Le plus
  petit total passe devant ; à égalité, la meilleure cote (celle vue ~15 min avant) ; puis le plus petit numéro.
  Un cheval absent d'un classement (pronostic PMU court, par exemple) y prend le rang « dernier + 1 ».
- « partage » : chaque méthode cochée apporte à tour de rôle son meilleur cheval pas encore pris, dans l'ordre où
  les méthodes ont été choisies (méthode 1, méthode 2, méthode 1, méthode 2...).

Le classement mélangé sert ensuite comme celui de n'importe quelle méthode : ordre écrit pour l'unitaire, premiers
chevaux pour les combinés, bases = les premiers pour les champs réduits.
Hasard : tirage avec une graine fixe par course (même résultat à chaque fois, rétro-test reproductible).
Pronostic PMU : publié seulement depuis le 08/07/2026 ; sans lui, un mélange qui le contient n'est pas joué.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import audacieuse as AU
from . import delaisses as DL
from . import rupture as RU
from .config import Regles, charger_regles

FAV, PRONO, HASARD = "Favoris (cote)", "Pronostic PMU", "Hasard"
SOURCES = [AU.NOM_ACTUELLE, AU.NOM, RU.NOM, FAV, PRONO, HASARD]
COURTS = {AU.NOM_ACTUELLE: "actuelle", AU.NOM: "audacieuse", RU.NOM: "rupture", FAV: "favoris",
          PRONO: "pronostic PMU", HASARD: "hasard"}
# sources possibles en plus (choix à la main) : la méthode actuelle avec 1 ou 2 délaissés en fin de ticket de 6
SOURCES_PLUS = SOURCES + DL.NOMS
COURTS.update({DL.nom(1): "actuelle + 1 délaissé", DL.nom(2): "actuelle + 2 délaissés"})
FACONS = {"addition": "Addition des classements", "partage": "Partage des chevaux"}
PREFIXE = "Mélange"
GRAINE = 20261207
DEBUT_PRONO = "2026-07-08"


def hasard(course_id: int, nums: Iterable[int]) -> List[int]:
    """Classement au hasard, toujours le même pour une course donnée."""
    rng = np.random.default_rng(GRAINE + int(course_id))
    return [int(x) for x in rng.permutation(sorted(int(n) for n in nums))]


def melanger(classements: Dict[str, Sequence[int]], choisies: Sequence[str], facon: str,
             cotes: Optional[Dict[int, float]] = None, partants: Optional[Iterable[int]] = None) -> List[int]:
    """Classement mélangé (tous les chevaux). choisies : méthodes dans l'ordre où elles ont été choisies."""
    cl = [[int(x) for x in classements[m]] for m in choisies if m in classements and len(classements[m])]
    if not cl:
        return []
    tous = list(dict.fromkeys([int(x) for x in partants] if partants is not None else [x for c in cl for x in c]))
    ok = set(tous)
    cl = [[x for x in c if x in ok] for c in cl]
    cotes = cotes or {}

    def cote(n):
        v = cotes.get(n)
        return v if v is not None and v == v and v > 0 else 999.0

    if facon == "addition":
        rangs = [{n: i + 1 for i, n in enumerate(c)} for c in cl]
        total = {n: sum(r.get(n, len(c) + 1) for r, c in zip(rangs, cl)) for n in tous}
        return sorted(tous, key=lambda n: (total[n], cote(n), n))
    if facon == "partage":
        out: List[int] = []
        pos = [0] * len(cl)
        while len(out) < len(tous):
            avance = False
            for i, c in enumerate(cl):
                while pos[i] < len(c) and c[pos[i]] in out:
                    pos[i] += 1
                if pos[i] < len(c):
                    out.append(c[pos[i]])
                    pos[i] += 1
                    avance = True
                if len(out) == len(tous):
                    break
            if not avance:
                break
        reste = sorted((n for n in tous if n not in out), key=lambda n: (cote(n), n))
        return out + reste
    raise ValueError(f"façon inconnue : {facon}")


def nom(choisies: Sequence[str], facon: str) -> str:
    """« Mélange : actuelle + audacieuse (addition) »."""
    return f"{PREFIXE} : " + " + ".join(COURTS.get(m, m) for m in choisies) + f" ({facon})"


def est_melange(methode: Optional[str]) -> bool:
    return bool(methode) and str(methode).startswith(PREFIXE)


def tous_les_melanges(tailles: Sequence[int] = (2, 3)) -> List[tuple]:
    """Toutes les combinaisons de 2 et 3 méthodes × les 2 façons : [(méthodes, façon)]."""
    return [(list(c), f) for k in tailles for c in combinations(SOURCES, k) for f in FACONS]


def classements_course(g: pd.DataFrame, prono: Optional[List[int]], R: Optional[Regles] = None,
                       avec_delaisses: bool = False) -> Dict[str, List[int]]:
    """Les 6 classements d'une course terminée (g : partants avec cote, rang_cote, force, p_gagne) ; avec_delaisses :
    aussi « actuelle + 1 / 2 délaissés » (ticket de 6 chevaux)."""
    R = R or charger_regles()
    nums = [int(x) for x in g["num"]]
    out = {AU.NOM_ACTUELLE: [int(x) for x in g.sort_values("force", ascending=False)["num"]],
           AU.NOM: AU.classement(g, R), RU.NOM: RU.classement(g, R),
           FAV: [int(x) for x in g.sort_values(["rang_cote", "num"])["num"]],
           HASARD: hasard(int(g["course_id"].iloc[0]), nums)}
    if prono:
        pr = [x for x in prono if x in set(nums)]
        if len(pr) >= 8:
            out[PRONO] = pr + [n for n in out[FAV] if n not in pr]
    if avec_delaisses:
        from .modele import probabilites
        gp = g.assign(p_top5=probabilites(g, g["force"].to_numpy(), tirages=2000)["p_top5"].to_numpy())
        dels = DL.delaisses(gp)
        for k in (1, 2):
            out[DL.nom(k)] = DL.classement(out[AU.NOM_ACTUELLE], dels, k, 6)
    return out


# --- rétro-test -------------------------------------------------------------------------------------------------

def retro_melanges(f: pd.DataFrame, m, rap: Dict[int, List[dict]], np_: Dict[int, List[int]],
                   tirages_max: Dict[int, Dict[int, float]], prono: Dict[int, List[int]], debut: str,
                   fin: Optional[str] = None, melanges: Optional[List[tuple]] = None, types: Optional[List[str]] = None,
                   R: Optional[Regles] = None, avec_max: bool = True) -> dict:
    """Même résultat que retro_formules.retro_formules, mais pour des mélanges : {'jours': {(type, nom du mélange,
    canal, 0): [jour...]}, 'courses': n, 'debut': debut}. Les courses sans pronostic PMU ne comptent pas pour un
    mélange qui le contient. avec_max=False : pas de calcul de l'option Max (plus rapide, pour « tous les mélanges »)."""
    from . import retro_formules as RF
    from .retro_audace import NUM_MAX, probas
    from .rupture import course_ouverte
    from .tickets import categorie_rapport
    R = R or charger_regles()
    melanges = melanges or tous_les_melanges()
    types = types or [t[0] for t in RF.TYPES]
    avec_dl = any(x in DL.NOMS for ch, _ in melanges for x in ch)
    d = f[(f["date_course"] >= debut) & f["cote"].notna() & f["arrivee"].notna()]
    if fin:
        d = d[d["date_course"] <= fin]
    d = probas(d, m)
    jours: Dict[tuple, List[dict]] = {}
    n = 0
    for cid, g in d.sort_values(["date_course", "course_id"]).groupby("course_id", sort=False):
        cid = int(cid)
        if len(g) < 9:
            continue
        lignes = rap.get(cid, [])
        if not any(l["type_pari"] == "QUINTE_PLUS" for l in lignes):
            continue
        g = g.reset_index(drop=True)
        jour = str(g["date_course"].iloc[0])
        fav = [int(x) for x in g.sort_values("rang_cote")["num"]]
        ouverte = course_ouverte(g["cote"].min(), g["discipline"].iloc[0] if "discipline" in g else "",
                                 g["categorie_course"].iloc[0] if "categorie_course" in g else "")
        wd = pd.Timestamp(jour).weekday()
        arr = [int(x) for x in g.loc[g["place"].notna() & (g["place"] <= 5), "num"]]
        co = RF.Course(lignes, np_.get(cid, []), fav, arr, (tirages_max.get(cid) or {}) if avec_max else {}, R)
        cls = classements_course(g, prono.get(cid), R, avec_delaisses=avec_dl)
        cotes = dict(zip(g["num"].astype(int), g["cote"].astype(float)))
        n += 1
        vus: Dict[tuple, List[int]] = {}
        for choisies, facon in melanges:
            if any(x not in cls for x in choisies):
                continue                                   # pronostic PMU absent ce jour-là
            cl = melanger(cls, choisies, facon, cotes)
            nm = nom(choisies, facon)
            for canal in ("pdv", "internet"):
                if not co.a_rapports(canal):
                    continue
                for cle in types:
                    t = RF.ticket_type(cle, cl, cl, canal)
                    if t is None:
                        continue
                    if avec_max:
                        sans, vec, libs = co.ticket_vecteur(t)
                        j = {"date": jour, "prix": t.cout_pari(R), "sans": sans, "m7": float(vec[NUM_MAX - 1]),
                             "m30": float(vec.mean()), "mx": vec.astype(np.float32) if sans > 0 else None,
                             "libs": libs, "max_connu": bool(co.tirage), "ouverte": ouverte, "wd": wd}
                    else:
                        sans, _, libs = co.ticket_vecteur(t)
                        j = {"date": jour, "prix": t.cout_pari(R), "sans": sans, "m7": sans, "m30": sans, "mx": None,
                             "libs": libs, "max_connu": False, "ouverte": ouverte, "wd": wd}
                    if t.formule != "unitaire" and any(categorie_rapport(x) == "ordre" for x in libs):
                        sp, vecp, libsp = co.ticket_vecteur(t, prudent=True)
                        j.update(sans_p=sp, m7_p=float(vecp[NUM_MAX - 1]) if avec_max else sp,
                                 m30_p=float(vecp.mean()) if avec_max else sp,
                                 mx_p=vecp.astype(np.float32) if (sp > 0 and avec_max) else None, libs_p=libsp)
                    jours.setdefault((cle, nm, canal, 0), []).append(j)
    return {"jours": jours, "courses": n, "debut": debut}


def _rendu(js: List[dict], prudent: bool) -> tuple:
    mise = sum(j["prix"] for j in js)
    gains = sorted(((j["sans_p"] if prudent and "sans_p" in j else j["sans"]) for j in js), reverse=True)
    return mise, sum(gains), gains


def classement_melanges(res: dict, cle: str, canal: str = "pdv", coupure: str = "2023-12-31",
                        prudent: bool = False, jours: str = "tous", references: Optional[dict] = None) -> pd.DataFrame:
    """Tous les mélanges calculés pour un type de ticket, triés par % rendu (toute la période).
    Colonnes : rendu toute période, sans les 3 meilleurs jours (chiffre prudent), avant / après la coupure, jours
    gagnants. references : {nom: res} de méthodes seules à mettre dans le même tableau (même calcul)."""
    from .retro_formules import jour_garde
    sources = dict(res["jours"])
    for nm, r in (references or {}).items():
        sources.update(r["jours"])
    lignes = []
    for (t, nm, c, _), js in sources.items():
        if t != cle or c != canal:
            continue
        js = [j for j in js if jour_garde(j, jours)]
        if not js:
            continue
        mise, gain, gains = _rendu(js, prudent)
        a = [j for j in js if j["date"] <= coupure]
        b = [j for j in js if j["date"] > coupure]
        ma, ga, _ = _rendu(a, prudent) if a else (0, 0, [])
        mb, gb, _ = _rendu(b, prudent) if b else (0, 0, [])
        lignes.append({"Mélange": nm, "Jours joués": len(js), "Jours gagnés": sum(1 for g in gains if g > 0),
                       "% rendu": 100 * gain / mise if mise else 0.0,
                       "% sans les 3 meilleurs jours": 100 * (gain - sum(gains[:3])) / mise if mise else 0.0,
                       f"% rendu jusqu'au {coupure[8:10]}/{coupure[5:7]}/{coupure[:4]}": 100 * ga / ma if ma else np.nan,
                       "% rendu après": 100 * gb / mb if mb else np.nan,
                       "Jours avant": len(a), "Jours après": len(b),
                       "% jours gagnants": 100 * sum(1 for g in gains if g > 0) / len(js),
                       "Plus gros gain (€, mise entière)": gains[0] if gains else 0.0})
    out = pd.DataFrame(lignes)
    return out.sort_values("% rendu", ascending=False).reset_index(drop=True) if len(out) else out


TRIS = {"rendu": "% rendu (toute la période)", "prudent": "chiffre prudent (sans les 3 meilleurs jours)",
        "2024-2026": "% rendu 2024-2026 (le vrai test)"}


def cote_a_cote(tab: pd.DataFrame, seules: Optional[pd.DataFrame] = None, tri: str = "rendu",
                periodes: Sequence[str] = ("2016-2023", "2024-2026")) -> pd.DataFrame:
    """Une ligne par mélange avec addition et partage l'un à côté de l'autre (sortie de classement_melanges).
    seules : même tableau pour les méthodes seules, ajoutées en tête pour comparer. Trié par le meilleur % rendu."""
    if tab is None or not len(tab):
        return pd.DataFrame()
    t = tab.copy()
    t["facon"] = t["Mélange"].str.extract(r"\((addition|partage)\)$")[0]
    t["base"] = t["Mélange"].str.replace(r" \((addition|partage)\)$", "", regex=True).str.replace(
        f"{PREFIXE} : ", "", regex=False)
    avant = [c for c in t.columns if c.startswith("% rendu jusqu")][0]
    mesures = {"% rendu": "rendu", "% sans les 3 meilleurs jours": "prudent", avant: periodes[0],
               "% rendu après": periodes[1], "Jours gagnés": "jours gagnés", "% jours gagnants": "% jours gagnés"}
    lignes = []
    for base, g in t.groupby("base", sort=False):
        x = {"Méthodes mélangées": base, "Jours joués": int(g["Jours joués"].max())}
        for col, court in mesures.items():
            for fa in FACONS:
                r = g[g["facon"] == fa]
                x[f"{court} · {fa}"] = float(r[col].iloc[0]) if len(r) else np.nan
        vals = [x.get(f"{tri} · {fa}") for fa in FACONS]
        x["_tri"] = max([v for v in vals if v is not None and v == v] or [-1])
        lignes.append(x)
    out = pd.DataFrame(lignes).sort_values("_tri", ascending=False).drop(columns="_tri")
    if seules is not None and len(seules):
        s = []
        for _, r in seules.iterrows():
            nm = str(r["Mélange"]).replace(f"{PREFIXE} : ", "").replace(" (addition)", "")
            x = {"Méthodes mélangées": f"(seule) {nm}", "Jours joués": int(r["Jours joués"])}
            for col, court in mesures.items():
                for fa in FACONS:
                    x[f"{court} · {fa}"] = float(r[col]) if col in r else np.nan
            s.append(x)
        out = pd.concat([pd.DataFrame(s), out], ignore_index=True)
    return out.reset_index(drop=True)
