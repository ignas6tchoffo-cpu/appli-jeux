"""Les 3 méthodes du Quinté+ appliquées aux courses du Super Pick5 (et de l'ancien Pick5).

Le modèle (méthodes actuelle et audacieuse) a été appris sur les Quinté+ : ses variables (forme du cheval, du
driver, de l'entraîneur, cote...) sont calculées ici avec TOUT l'historique connu (Quinté+ + Super Pick5 + Pick5),
course par course et sans jamais regarder la course elle-même. La méthode rupture n'utilise que les rangs de cote.
Cote utilisée : celle vue ~15 min avant le départ (relevé automatique de l'appli s'il existe, sinon cote de
référence du PMU), comme pour le rétro-test du Quinté+.
"""
from __future__ import annotations

import threading
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from quinte import audacieuse as AU
from quinte import donnees as D
from quinte import modele as MO
from quinte import rupture as RU
from quinte.config import Regles, charger_regles
from quinte.db import connecter as connecter_quinte
from quinte.tickets import Ticket

NOM_ACTUELLE, NOM_AUDACIEUSE, NOM_RUPTURE = AU.NOM_ACTUELLE, AU.NOM, RU.NOM
METHODES = [NOM_ACTUELLE, NOM_AUDACIEUSE, NOM_RUPTURE]
PRONO = "Pronostic PMU"      # même nom que dans quinte/melange.py
FAVORIS = "Favoris (cote)"
PRONO_MIN = 5                # moins de 5 chevaux dans le pronostic : la course n'est pas jouée avec lui
DECALAGE = {"sp5": 10_000_000, "pick5": 20_000_000}     # pour ne pas confondre les numéros de course des bases
_verrou = threading.RLock()
_memo: Dict[str, tuple] = {}


def _cle(*cnxs) -> str:
    out = []
    for c in cnxs:
        if c is None:
            out.append("-")
            continue
        r = c.execute("SELECT COUNT(*), MAX(date_course), TOTAL(nb_partants) FROM courses").fetchone()
        s = c.execute("SELECT COUNT(*), MAX(horodatage) FROM cotes_snapshots").fetchone()
        p = c.execute("SELECT TOTAL(cote_direct), TOTAL(non_partant) FROM partants").fetchone()
        out.append(f"{r[0]}/{r[1]}/{r[2]}/{s[0]}/{s[1]}/{p[0]:.1f}/{p[1]}")
    return "|".join(out)


def _brut(cnx, decalage: int, cote_ref: bool) -> pd.DataFrame:
    p = D.partants(cnx)
    if not len(p):
        return p
    if cote_ref:
        h = cotes_releve(cnx)
        p = D.cote_decision(p, h)
        p = p.copy()
        avec = {k[0] for k in h}
        p["source_cote"] = [("relevé de l'appli" if int(c) in avec else "cote de référence PMU") for c in p["course_id"]]
    p = p.copy()
    p["course_id"] = p["course_id"].astype(int) + decalage
    return p


def cotes_releve(cnx) -> Dict[tuple, float]:
    """Cotes relevées par l'appli avant le départ : le relevé le plus proche de 15 min avant (entre 15 et 45 min),
    sinon le dernier relevé pris entre 5 et 15 min avant (c'est le moment où l'on prépare le ticket). Une course sans
    relevé garde la cote de référence du PMU (figée par le PMU environ 25 min avant le départ)."""
    h15 = D.cotes_h15(cnx, 15, 45)
    tard = D.cotes_h15(cnx, 5, 45)
    avec = {k[0] for k in h15}
    out = dict(h15)
    out.update({k: v for k, v in tard.items() if k[0] not in avec})
    return out


def tableau(cnx_sp5, R: Optional[Regles] = None, cnx_pick5=None, cnx_quinte=None, cote_ref: bool = True) -> pd.DataFrame:
    """Partants du Super Pick5 (et du Pick5 si donné) avec les variables du modèle, la force et p_gagne.
    course_id = id dans sa base + DECALAGE ; colonne « jeu » = sp5 / pick5. Gardé en mémoire tant que rien ne change."""
    R = R or charger_regles()
    cq = cnx_quinte or connecter_quinte()
    cle = f"{_cle(cnx_sp5, cnx_pick5)}|{_cle(cq)}|{cote_ref}|{MO.FICHIER_MODELE.stat().st_mtime if MO.FICHIER_MODELE.exists() else 0}"
    with _verrou:
        x = _memo.get("tableau")
        if x is not None and x[0] == cle:
            return x[1]
        q = _brut(cq, 0, cote_ref)
        sp = _brut(cnx_sp5, DECALAGE["sp5"], cote_ref).assign(jeu="sp5")
        pk = _brut(cnx_pick5, DECALAGE["pick5"], cote_ref).assign(jeu="pick5") if cnx_pick5 is not None else pd.DataFrame()
        autres = pd.concat([d for d in (sp, pk) if len(d)], ignore_index=True) if len(sp) or len(pk) else sp
        if not len(autres):
            return autres
        base = [c for c in autres.columns if c != "jeu" and (not len(q) or c in q.columns)]
        tout = pd.concat([q[base].assign(jeu="quinte"), autres[base + ["jeu"]]], ignore_index=True) if len(q) \
            else autres[base + ["jeu"]].reset_index(drop=True)
        jeu = dict(zip(tout["course_id"], tout["jeu"]))
        src = dict(zip(autres["course_id"], autres["source_cote"])) if "source_cote" in autres else {}
        g = MO.construire(tout.drop(columns=["jeu"]), R)
        g["jeu"] = g["course_id"].map(jeu)
        g = g[g["jeu"] != "quinte"].copy()
        g["source_cote"] = g["course_id"].map(src).fillna("cote du moment" if not cote_ref else "cote de référence PMU")
        m = MO.Modele.charger()
        if m is not None and len(g):
            g["force"] = m.force(g)
            e = np.exp(g["force"] - g.groupby("course_id")["force"].transform("max"))
            g["p_gagne"] = e / e.groupby(g["course_id"]).transform("sum")
        _memo["tableau"] = (cle, g)
        return g


def id_local(course_id: int) -> int:
    for d in sorted(DECALAGE.values(), reverse=True):
        if course_id >= d:
            return int(course_id - d)
    return int(course_id)


def pronostics(cnx, decalage: int = 0) -> Dict[int, List[int]]:
    """Pronostic PMU de chaque course de la base : {course_id + decalage: numéros dans l'ordre du PMU}."""
    if cnx is None:
        return {}
    try:
        pr = D.pronostics(cnx, "PMU")
    except Exception:            # vieille base sans table des pronostics
        return {}
    return {int(k) + decalage: v for k, v in D.classement_pronostic(pr).items()}


def classement_prono(prono: Optional[List[int]], nums: List[int], favoris: List[int]) -> Optional[List[int]]:
    """Le pronostic PMU (non-partants enlevés), complété par les favoris de la cote. None s'il manque."""
    if not prono:
        return None
    ok = set(int(x) for x in nums)
    pr = list(dict.fromkeys(int(x) for x in prono if int(x) in ok))
    if len(pr) < PRONO_MIN:
        return None
    return pr + [n for n in favoris if n not in pr]


def classements(g: pd.DataFrame, R: Optional[Regles] = None, prono: Optional[List[int]] = None) -> Dict[str, List[int]]:
    """g : partants (non-partants exclus) d'UNE course. {méthode: numéros dans l'ordre de la méthode}.
    prono : pronostic PMU de la course (absent = pas de ligne « Pronostic PMU »)."""
    R = R or charger_regles()
    g = g.reset_index(drop=True)
    out = {NOM_RUPTURE: RU.classement(g, R)}
    if "p_gagne" in g and g["p_gagne"].notna().all() and g["cote"].notna().any():
        out[NOM_ACTUELLE] = [int(x) for x in g.sort_values("p_gagne", ascending=False)["num"]]
        out[NOM_AUDACIEUSE] = AU.classement(g, R)
    fav = g.assign(c=g["cote"].fillna(999)).sort_values(["c", "num"])
    out[FAVORIS] = [int(x) for x in fav["num"]]
    pr = classement_prono(prono, [int(x) for x in g["num"]], out[FAVORIS])
    if pr:
        out[PRONO] = pr
    return out


def ordre_ecrit(nums: List[int], g: pd.DataFrame) -> List[int]:
    """Ordre à écrire sur le ticket : du mieux coté au moins bien coté (l'« ordre » se joue dans cet ordre)."""
    cote = dict(zip(g["num"].astype(int), g["cote"]))
    return sorted(nums, key=lambda n: (cote.get(n) if cote.get(n) == cote.get(n) and cote.get(n) else 999, n))


def ticket_methode(methode: str, cl: List[int], g: pd.DataFrame, n: int) -> List[int]:
    """Les n chevaux d'une méthode, dans l'ordre écrit. Rupture : son propre ordre (favori, rangs 4-7, rang 9...).
    Pronostic PMU et mélanges : leur propre ordre aussi."""
    if methode == NOM_RUPTURE or methode not in METHODES + [FAVORIS]:
        return list(cl[:n])
    return ordre_ecrit(list(cl[:n]), g)


def course_du_tableau(t: pd.DataFrame, course_id_local: int, jeu: str = "sp5") -> pd.DataFrame:
    return t[t["course_id"] == course_id_local + DECALAGE[jeu]]


# --- tickets conseillés (méthode audacieuse mise en avant) ------------------------------------------------------
# Choix tiré de l'étude sur l'ancien Pick5 (essais_pmu/sp5_methode2), revue le 07/12/2026 avec le vrai prix du Super
# Pick5 : au champ réduit, les bases gardent leur place et les associés tournent dans TOUS les ordres (guide PMU) :
# 2 bases + 4 associés = 4 × 3 × 2 = 24 combinaisons = 48 €, 12 € en Flexi 25 % (et pas 2 €).
# Le combiné 6 (6 combinaisons, 3 € en Flexi 25 %) est donc le ticket à petit prix.
CONSEILLES = [("c6", "Combiné 6 chevaux · Flexi 25 % (petit prix)"),
              ("cr2+4", "2 bases + 4 chevaux · Flexi 25 % (plus cher)")]
PHRASE_CONSEIL = ("Sur l'ancien Pick5 (2024-2026, 2 075 courses), l'audacieuse a rendu environ **93 %** des mises en "
                  "combiné 6 (**69 %** sans les 3 meilleurs jours, 93 jours gagnés) et **112 %** en 2 bases + 4 (**76 %** "
                  "sans les 3 meilleurs jours, 75 jours gagnés). Un gain tous les 20 à 30 jours environ, avec de longues "
                  "séries sans rien. **Aucune garantie de gagner de l'argent** : joue seulement ce que tu acceptes de "
                  "perdre.")


def tickets_conseilles(cl: List[int], g: pd.DataFrame, canal: str = "pdv") -> List[tuple]:
    """cl : classement audacieuse (non-partants exclus). [(clé, libellé, Ticket)] :
    a) combiné des 6 premiers (écrits par cote), Flexi 25 % : 6 combinaisons, 3 € ;
    b) 2 bases (les 2 premiers, à leur place) + 4 associés (dans tous les ordres), Flexi 25 % : 24 combinaisons, 12 €.
    Vide si moins de 6 chevaux."""
    six = [int(x) for x in cl[:6]]
    if len(six) < 6:
        return []
    lib = dict(CONSEILLES)
    return [("c6", lib["c6"], Ticket("SUPER_PICK5", "combine", ordre_ecrit(six, g), canal=canal, flexi=25)),
            ("cr2+4", lib["cr2+4"], Ticket("SUPER_PICK5", "champ_reduit", ordre_ecrit(six[2:], g), bases=six[:2],
                                           canal=canal, flexi=25))]
