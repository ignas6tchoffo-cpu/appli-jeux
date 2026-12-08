"""Rétro-test par TYPE DE TICKET (unitaire, combinés, champs réduits), en Flexi ou non, avec ou sans option Max.

Même période que les autres rétro-tests (courses jamais vues par le modèle, depuis 2024) et vrais rapports.
Règles de paiement appliquées (prudentes) :
- un ticket combiné ou champ réduit = plusieurs combinaisons de 5 chevaux, chacune payée SÉPARÉMENT : une combinaison
  peut gagner le désordre, d'autres les bonus 4sur5 ou bonus 3 (tous comptés) ;
- l'ORDRE n'est compté que pour la combinaison exactement dans l'ordre où on a rangé les chevaux (prudent) ;
- la tirelire n'est comptée que pour un ticket unitaire (pour un combiné, on prend l'Ordre sans tirelire) ;
- Flexi : on paie 50 % ou 25 % du prix, et tous les gains sont réduits d'autant ;
- option Max : + 50 % du prix des combinaisons (1 € par combinaison de 2 €), gains multipliés si le numéro est tiré.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import audacieuse as AU
from . import delaisses as DL
from . import rupture as RU
from .rupture import course_ouverte  # noqa: F401  (gardé ici pour les anciens appels)
from .config import Regles, charger_regles
from .modele import Modele
from .retro_audace import NUM_MAX, _moyenne, _resume, probas
from .tickets import Ticket, _gain_avec_max, categorie_rapport, gain_combinaison, remplacer_non_partants

# (clé, libellé, formule, nb de bases, nb de chevaux en tout)
TYPES = [("unitaire", "Unitaire (5 chevaux, 1 combinaison)", "unitaire", 0, 5),
         ("c6", "Combiné 6 chevaux (6 combinaisons)", "combine", 0, 6),
         ("c7", "Combiné 7 chevaux (21 combinaisons)", "combine", 0, 7),
         ("c8", "Combiné 8 chevaux (56 combinaisons)", "combine", 0, 8),
         ("b1a5", "Champ réduit : 1 base + 5 associés (5 combinaisons)", "champ_reduit", 1, 6),
         ("b2a4", "Champ réduit : 2 bases + 4 associés (4 combinaisons)", "champ_reduit", 2, 6),
         ("b2a5", "Champ réduit : 2 bases + 5 associés (10 combinaisons)", "champ_reduit", 2, 7)]
NOMS_TYPES = {k: lib for k, lib, *_ in TYPES}
FLEXIS = [100, 50, 25]
MAX_VARIANTES = {"sans": "Sans option Max", "num": "Avec Max, numéro choisi", "m30": "Avec Max (moyenne des 30 numéros)"}
# jours joués
JOURS = {"tous": "Tous les jours", "weekend": "2 jours par semaine (samedi et dimanche)",
         "ouvertes": "Courses « ouvertes » seulement"}
MULTIPLES = [1, 2, 3, 5, 10]          # nombre de mises de base (2 €) par combinaison
GALOP = ("PLAT", "HAIE", "STEEPLECHASE", "CROSS")


STRATS_F = [AU.NOM_ACTUELLE, AU.NOM, RU.NOM, "Favoris (cote)", "Pronostic PMU", "Hasard"]


def ticket_type(cle: str, classement: List[int], bases: Optional[List[int]] = None, canal: str = "pdv",
                flexi: int = 100) -> Optional[Ticket]:
    """Le ticket d'un type donné à partir d'un classement de chevaux (et des bases si champ réduit)."""
    _, _, formule, nb_b, n = next(t for t in TYPES if t[0] == cle)
    cl = [int(x) for x in classement]
    if formule == "unitaire":
        return Ticket("QUINTE_PLUS", "unitaire", cl[:5], canal=canal, flexi=flexi) if len(cl) >= 5 else None
    if formule == "combine":
        return Ticket("QUINTE_PLUS", "combine", cl[:n], canal=canal, flexi=flexi) if len(cl) >= n else None
    b = [int(x) for x in (bases or cl)[:nb_b]]
    assoc = [x for x in cl if x not in b][:n - nb_b]
    if len(assoc) < n - nb_b:
        return None
    return Ticket("QUINTE_PLUS", "champ_reduit", assoc, bases=b, canal=canal, flexi=flexi)


class Course:
    """Gains d'une course, combinaison par combinaison, gardés en mémoire (beaucoup de tickets se recoupent)."""

    def __init__(self, lignes: List[dict], np_: List[int], favoris: List[int], arrivee: List[int],
                 tirage: Dict[int, float], R: Regles):
        self.R = R
        self.np_ = set(np_)
        self.fav = favoris
        self.top5 = set(arrivee)                    # chevaux classés dans les 5 premiers (ex aequo compris)
        self.tirage = tirage or {}
        self.lignes = {c: [l for l in lignes if l["type_pari"] == "QUINTE_PLUS" and l["canal"] == c]
                       for c in ("pdv", "internet")}
        self.sans_tirelire = {c: [l for l in v if "tirelire" not in str(l["libelle"]).lower()]
                              for c, v in self.lignes.items()}
        # version PRUDENTE pour les combinés : on ne compte jamais l'ordre (seulement désordre et bonus)
        self.prudent = {c: [l for l in v if categorie_rapport(l["libelle"]) != "ordre"]
                        for c, v in self.sans_tirelire.items()}
        self.avec_np = any(None in [int(x) if x.strip().isdigit() else None
                                    for x in str(l["combinaison"]).replace("=", "-").split("-")]
                           for v in self.lignes.values() for l in v)
        self._memo: Dict[tuple, Tuple[float, str]] = {}

    def a_rapports(self, canal: str) -> bool:
        return bool(self.lignes[canal])

    def _lignes(self, canal: str, mode: str) -> List[dict]:
        return {"unitaire": self.lignes, "combine": self.sans_tirelire, "prudent": self.prudent}[mode][canal]

    def combi(self, c: tuple, canal: str, mode: str) -> Tuple[float, str]:
        if self.np_ & set(c) and self.fav:
            c = remplacer_non_partants(c, self.np_, self.fav)
        if not self.avec_np and len(self.top5 & set(c)) < 3:
            return 0.0, ""                                  # moins de 3 des 5 premiers : rien à gagner
        k = (c, canal, mode)
        if k not in self._memo:
            self._memo[k] = gain_combinaison("QUINTE_PLUS", c, self._lignes(canal, mode), self.np_)
        return self._memo[k]

    def ticket_vecteur(self, t: Ticket, prudent: bool = False) -> Tuple[float, np.ndarray, List[str]]:
        """Pour la mise de base entière (100 %) : gain sans Max, gain avec Max pour chacun des 30 numéros (vecteur),
        rangs payés. prudent : pour un combiné / champ réduit, l'ordre n'est pas compté."""
        mb = self.R.mise_base("QUINTE_PLUS", t.canal)
        mode = "unitaire" if t.formule == "unitaire" else ("prudent" if prudent else "combine")
        lignes = self._lignes(t.canal, mode)
        sans = 0.0
        m30 = np.zeros(30)
        libs = []
        coefs = np.array([self.tirage.get(n, 1.0) for n in range(1, 31)])
        for c in t.combinaisons():
            d, lib = self.combi(tuple(c), t.canal, mode)
            if d <= 0:
                continue
            libs.append(lib)
            sans += d * mb
            if self.tirage:
                for co in set(coefs.tolist()):
                    m30[coefs == co] += _gain_avec_max(d, lib, lignes, c, co, self.R) * mb
            else:
                m30 += d * mb
        return sans, m30, libs

    def ticket(self, t: Ticket, prudent: bool = False) -> Tuple[float, float, float, List[str]]:
        """Pour la mise de base entière (100 %) : gain sans Max, avec Max n°7, moyenne Max des 30 numéros."""
        sans, m30, libs = self.ticket_vecteur(t, prudent)
        return sans, float(m30[NUM_MAX - 1]), float(m30.mean()), libs


def retro_formules(f: pd.DataFrame, m: Modele, rap: Dict[int, List[dict]], np_: Dict[int, List[int]],
                   tirages_max: Dict[int, Dict[int, float]], prono: Dict[int, List[int]], debut: str,
                   fin: Optional[str] = None, R: Optional[Regles] = None, n_hasard: int = 10,
                   avec_delaisses: bool = True) -> dict:
    """Renvoie {'jours': {(type, strat, canal, joueur): [jour...]}, 'courses': n, 'debut': debut}.
    Chaque jour : date, prix à 100 % (sans Max), gains à 100 % sans Max / Max n°7 / Max moyenne, rangs payés."""
    R = R or charger_regles()
    rng = np.random.default_rng(int(R.valeur("retro", "graine", defaut=2024)) + 7)
    d = f[(f["date_course"] >= debut) & f["cote"].notna() & f["arrivee"].notna()]
    if fin:
        d = d[d["date_course"] <= fin]
    d = probas(d, m)
    jours: Dict[tuple, List[dict]] = {}
    choix_dl: Dict[tuple, list] = {}
    from .modele import probabilites as MO_probabilites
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
        co = Course(lignes, np_.get(cid, []), fav, arr, tirages_max.get(cid) or {}, R)
        nums = [int(x) for x in g["num"]]
        actuelle = [int(x) for x in g.sort_values("force", ascending=False)["num"]]
        aud = AU.classement(g, R)
        rup = RU.classement(g, R)
        choix = {AU.NOM_ACTUELLE: [(actuelle, actuelle)], AU.NOM: [(aud, aud[:2])], RU.NOM: [(rup, rup)],
                 "Favoris (cote)": [(fav, fav)], "Hasard": []}
        if cid in prono:
            pr = [x for x in prono[cid] if x in set(nums)]
            if len(pr) >= 8:
                choix["Pronostic PMU"] = [(pr, pr)]
        for _ in range(n_hasard):
            h = [int(x) for x in rng.permutation(nums)]
            choix["Hasard"].append((h, h))
        n += 1
        if avec_delaisses:
            # méthode actuelle + 1 ou 2 délaissés (rang de cote ≥ 9, les mieux notés par le modèle) en fin de ticket
            gp = g.assign(p_top5=MO_probabilites(g, g["force"].to_numpy(), tirages=2000)["p_top5"].to_numpy())
            dels = DL.delaisses(gp)
            for kd in (1, 2):
                for cle, _, _, _, nn in TYPES:
                    cl_k = DL.classement(actuelle, dels, kd, nn)
                    choix_dl.setdefault((DL.nom(kd), cle), []).append(cl_k)
                    for canal in ("pdv", "internet"):
                        if not co.a_rapports(canal):
                            continue
                        t = ticket_type(cle, cl_k, cl_k, canal)
                        if t is None:
                            continue
                        sans, vec, libs = co.ticket_vecteur(t)
                        j = {"date": jour, "prix": t.cout_pari(R), "sans": sans, "m7": float(vec[NUM_MAX - 1]),
                             "m30": float(vec.mean()), "mx": vec.astype(np.float32) if sans > 0 else None,
                             "libs": libs, "max_connu": bool(co.tirage), "ouverte": ouverte, "wd": wd}
                        if t.formule != "unitaire" and any(categorie_rapport(x) == "ordre" for x in libs):
                            sp, vecp, libsp = co.ticket_vecteur(t, prudent=True)
                            j.update(sans_p=sp, m7_p=float(vecp[NUM_MAX - 1]), m30_p=float(vecp.mean()),
                                     mx_p=vecp.astype(np.float32) if sp > 0 else None, libs_p=libsp)
                        jours.setdefault((cle, DL.nom(kd), canal, 0), []).append(j)
        for strat, liste in choix.items():
            for joueur, (cl, bases) in enumerate(liste):
                for canal in ("pdv", "internet"):
                    if not co.a_rapports(canal):
                        continue
                    for cle, *_ in TYPES:
                        t = ticket_type(cle, cl, bases, canal)
                        if t is None:
                            continue
                        sans, vec, libs = co.ticket_vecteur(t)
                        j = {"date": jour, "prix": t.cout_pari(R), "sans": sans, "m7": float(vec[NUM_MAX - 1]),
                             "m30": float(vec.mean()), "mx": vec.astype(np.float32) if sans > 0 else None,
                             "libs": libs, "max_connu": bool(co.tirage), "ouverte": ouverte, "wd": wd}
                        if t.formule != "unitaire" and any(categorie_rapport(x) == "ordre" for x in libs):
                            sp, vecp, libsp = co.ticket_vecteur(t, prudent=True)
                            j.update(sans_p=sp, m7_p=float(vecp[NUM_MAX - 1]), m30_p=float(vecp.mean()),
                                     mx_p=vecp.astype(np.float32) if sp > 0 else None, libs_p=libsp)
                        jours.setdefault((cle, strat, canal, joueur), []).append(j)
    return {"jours": jours, "courses": n, "debut": debut}


CLES_MAX = {"sans": "sans", "n7": "m7", "m30": "m30"}


def jour_garde(j: dict, jours: str) -> bool:
    if jours == "weekend":
        return j.get("wd", pd.Timestamp(j["date"]).weekday()) >= 5
    if jours == "ouvertes":
        return bool(j.get("ouverte", False))
    return True


def gain_jour(j: dict, maxv: str, num_max: int, prudent: bool) -> Tuple[float, float, List[str]]:
    """(gain avec l'option Max choisie, gain sans Max, rangs payés) d'un jour, pour la mise de base entière."""
    suf = "_p" if prudent and "sans_p" in j else ""
    sans = j["sans" + suf]
    if maxv == "sans" or sans <= 0:
        return sans, sans, j["libs" + suf]
    if maxv == "m30":
        return j["m30" + suf], sans, j["libs" + suf]
    vec = j.get("mx" + suf)
    if vec is None:                                   # ancien calcul : seulement le n°7
        return (j["m7" + suf] if num_max == NUM_MAX else sans), sans, j["libs" + suf]
    return float(vec[int(num_max) - 1]), sans, j["libs" + suf]


def tableau(res: dict, cle: str, flexi: int = 100, maxv: str = "sans", R: Optional[Regles] = None,
            prudent: bool = False, multiple: int = 1, num_max: int = NUM_MAX, jours: str = "tous",
            strats: Optional[List[str]] = None) -> pd.DataFrame:
    """Une ligne par stratégie et par canal (point de vente puis Internet), comme les autres tableaux.
    flexi : 100, 50 ou 25 (% de la mise de base) ; multiple : nombre de mises de base par combinaison (1 = 2 €,
    2 = 4 €...) ; maxv : sans / num (numéro num_max) / m30 (moyenne des 30 numéros) ; jours : tous / weekend /
    ouvertes ; prudent : l'ordre n'est pas compté dans les combinés (seulement le désordre et les bonus)."""
    R = R or charger_regles()
    if maxv == "n7":
        maxv, num_max = "num", NUM_MAX
    prix_max = float(R.valeur("option_max", "prix_pour_2_euros", defaut=1.0)) / 2.0
    fr = flexi / 100.0 * max(int(multiple), 1)
    lignes = []
    for strat in (strats or STRATS_F):
        for canal in ("pdv", "internet"):
            cles = sorted(k for k in res["jours"] if k[0] == cle and k[1] == strat and k[2] == canal)
            if not cles:
                continue
            out = []
            for k in cles:
                js = []
                for j in res["jours"][k]:
                    if maxv != "sans" and not j["max_connu"]:
                        continue                       # option Max : seulement les jours où elle existait
                    if not jour_garde(j, jours):
                        continue
                    mise = j["prix"] * fr * (1 + (prix_max if maxv != "sans" else 0))
                    g, sans, libs = gain_jour(j, maxv, num_max, prudent)
                    js.append({"date": j["date"], "mise": mise, "gain": g * fr, "sans_max": sans * fr, "libs": libs})
                if js:
                    out.append(_resume(js))
            if not out:
                continue
            x = _moyenne(out) if strat == "Hasard" else out[0]
            lignes.append({"Stratégie": strat + (f" (moyenne de {len(out)} joueurs)" if strat == "Hasard" else ""),
                           "Canal": "Point de vente" if canal == "pdv" else "Internet",
                           "Prix d'un ticket (€)": (x["Misé (€)"] / x["Jours joués"]) if x.get("Jours joués") else 0.0,
                           **x})
    return pd.DataFrame(lignes)


def prix_ticket(cle: str, flexi: int = 100, multiple: int = 1, avec_max: bool = False,
                R: Optional[Regles] = None) -> float:
    """Prix d'un ticket du type donné (2 € la combinaison × Flexi × nombre de mises, + option Max)."""
    R = R or charger_regles()
    t = ticket_type(cle, list(range(1, 15)), canal="pdv")
    prix_max = float(R.valeur("option_max", "prix_pour_2_euros", defaut=1.0)) / 2.0
    return t.cout_pari(R) * flexi / 100.0 * max(int(multiple), 1) * (1 + (prix_max if avec_max else 0))


def resume_types(res: dict, strat: str, canal: str = "pdv", R: Optional[Regles] = None,
                 prudent: bool = False, jours: str = "tous", strats: Optional[List[str]] = None) -> pd.DataFrame:
    """Vue d'ensemble pour une stratégie : chaque type de ticket × Flexi (sans Max)."""
    out = []
    for cle, lib, *_ in TYPES:
        for fl in FLEXIS:
            t = tableau(res, cle, fl, "sans", R, prudent, jours=jours, strats=strats)
            r = t[(t["Stratégie"].str.startswith(strat)) & (t["Canal"] == ("Point de vente" if canal == "pdv" else "Internet"))]
            if not len(r):
                continue
            r = r.iloc[0]
            out.append({"Type de ticket": lib, "Mise": "entière" if fl == 100 else f"Flexi {fl} %",
                        "Prix d'un ticket (€)": r["Prix d'un ticket (€)"], "Jours joués": r["Jours joués"],
                        "Jours gagnés": r["Jours gagnés"], "% rendu": r["% rendu"],
                        "% jours gagnants": r["% jours gagnants"], "Jours ≥ 50 €": r["Jours ≥ 50 €"],
                        "Jours ≥ 500 €": r["Jours ≥ 500 €"], "Jours ≥ 1000 €": r["Jours ≥ 1000 €"],
                        "Plus gros gain (€)": r["Plus gros gain (€)"], "Bilan (€)": r["Bilan (€)"]})
    return pd.DataFrame(out)
