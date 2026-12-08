"""Chargement de l'historique Quinté+ en tableaux (pandas) pour les études, le modèle et le rétro-test."""
from __future__ import annotations

import sqlite3
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .lecture import lire_arrivee

DISCIPLINES = {"ATTELE": "Trot attelé", "MONTE": "Trot monté", "PLAT": "Plat", "HAIE": "Haies",
               "STEEPLECHASE": "Steeple-chase", "CROSS": "Cross"}


def nom_discipline(d) -> str:
    return DISCIPLINES.get(str(d), str(d).capitalize() if d else "?")


def bande_partants(n) -> str:
    if n is None or (isinstance(n, float) and np.isnan(n)):
        return "?"
    n = int(n)
    if n <= 12:
        return "12 ou moins"
    if n <= 14:
        return "13-14"
    if n <= 16:
        return "15-16"
    return "17 et plus"


def courses(cnx: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql_query("SELECT * FROM courses ORDER BY date_course", cnx)
    if len(df):
        df["date"] = pd.to_datetime(df["date_course"]).dt.date
        df["discipline_nom"] = df["discipline"].map(nom_discipline)
        df["bande_partants"] = df["nb_partants"].map(bande_partants)
    return df


def partants(cnx: sqlite3.Connection, depuis: Optional[str] = None) -> pd.DataFrame:
    """Une ligne par cheval (non-partants exclus), avec la course, le rang de cote et la probabilité du marché."""
    q = ("SELECT p.*, c.date_course, c.discipline, c.hippodrome, c.nb_partants AS nb_partants_course, c.distance, "
         "c.autostart, c.arrivee, c.allocation, c.categorie AS categorie_course, c.heure_depart "
         "FROM partants p JOIN courses c ON c.id = p.course_id "
         "WHERE p.non_partant = 0")
    args = []
    if depuis:
        q += " AND c.date_course >= ?"
        args.append(depuis)
    df = pd.read_sql_query(q + " ORDER BY c.date_course, p.course_id, p.num", cnx, params=args)
    if not len(df):
        return df
    df["date"] = pd.to_datetime(df["date_course"])
    # rang dans l'arrivée (depuis le texte d'arrivée de la course, plus sûr que le champ du cheval)
    pos: Dict[tuple, int] = {}
    for cid, arr in df[["course_id", "arrivee"]].drop_duplicates().itertuples(index=False):
        for i, n in enumerate(lire_arrivee(arr), 1):
            pos[(cid, n)] = i
    df["place"] = [pos.get((c, n)) for c, n in zip(df["course_id"], df["num"])]
    df["gagnant"] = (df["place"] == 1).astype(int)
    df["top5"] = df["place"].between(1, 5).astype(int)
    df["cote"] = df["cote_direct"].where(df["cote_direct"] > 0)
    df["cote_matin"] = df["cote_reference"].where(df["cote_reference"] > 0)
    inv = 1.0 / df["cote"]
    df["p_marche"] = inv / inv.groupby(df["course_id"]).transform("sum")
    df["rang_cote"] = df.groupby("course_id")["cote"].rank(method="first")
    df["nb"] = df.groupby("course_id")["num"].transform("count")
    df["discipline_nom"] = df["discipline"].map(nom_discipline)
    return df


COTE_REF = "reference"      # cote vue environ 15 min avant le départ (réaliste)
COTE_FIN = "finale"         # cote finale, connue seulement après le départ (irréaliste pour jouer)


def cotes_h15(cnx: sqlite3.Connection, minutes: int = 15, fenetre: int = 45) -> Dict[tuple, float]:
    """{(course_id, num): cote} relevée par l'appli le plus près possible de « minutes » avant le départ (relevé
    automatique des cotes), sans dépasser ce moment, et au plus « fenetre » minutes avant."""
    q = ("SELECT s.course_id, s.num, s.horodatage, s.cote_direct, c.heure_depart FROM cotes_snapshots s "
         "JOIN courses c ON c.id = s.course_id WHERE s.cote_direct > 0 AND c.heure_depart IS NOT NULL")
    out: Dict[tuple, tuple] = {}
    for cid, num, h, cote, dep in cnx.execute(q):
        try:
            d = pd.Timestamp(dep)
            t = pd.Timestamp(h)
        except (ValueError, TypeError):
            continue
        avant = (d - t).total_seconds() / 60.0
        if not (minutes <= avant <= fenetre):
            continue
        k = (int(cid), int(num))
        if k not in out or avant < out[k][0]:
            out[k] = (avant, float(cote))
    return {k: v[1] for k, v in out.items()}


def cote_decision(p: pd.DataFrame, h15: Optional[Dict[tuple, float]] = None) -> pd.DataFrame:
    """La table des partants avec la cote qu'on peut VRAIMENT voir au moment de jouer (environ 15 min avant) :
    le relevé automatique de l'appli s'il existe, sinon la cote de référence du PMU (figée juste avant le départ,
    avant les gros mouvements de la dernière minute), sinon la cote finale (rare)."""
    if not len(p):
        return p
    p = p.copy()
    ref = p["cote_reference"].where(p["cote_reference"] > 0) if "cote_reference" in p else p["cote"]
    cote = ref.fillna(p["cote"])
    if h15:
        s = pd.Series([h15.get((int(c), int(n))) for c, n in zip(p["course_id"], p["num"])], index=p.index, dtype=float)
        cote = s.fillna(cote)
    p["cote_finale"] = p["cote"]
    p["cote"] = cote
    inv = 1.0 / p["cote"]
    p["p_marche"] = inv / inv.groupby(p["course_id"]).transform("sum")
    p["rang_cote"] = p.groupby("course_id")["cote"].rank(method="first")
    return p


def rapports(cnx: sqlite3.Connection, depuis: Optional[str] = None) -> pd.DataFrame:
    q = "SELECT r.*, c.date_course FROM rapports r JOIN courses c ON c.id = r.course_id"
    args = []
    if depuis:
        q += " WHERE c.date_course >= ?"
        args.append(depuis)
    return pd.read_sql_query(q, cnx, params=args)


def rapports_par_course(rap: pd.DataFrame) -> Dict[int, List[dict]]:
    out: Dict[int, List[dict]] = {}
    for r in rap.to_dict("records"):
        out.setdefault(int(r["course_id"]), []).append(r)
    return out


def pronostics(cnx: sqlite3.Connection, source: str = "PMU") -> pd.DataFrame:
    return pd.read_sql_query("SELECT p.*, c.date_course FROM pronostics p JOIN courses c ON c.id=p.course_id "
                             "WHERE p.source=? ORDER BY p.course_id, p.rang", cnx, params=(source,))


def classement_pronostic(pr: pd.DataFrame) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {}
    for cid, g in pr.groupby("course_id"):
        out[int(cid)] = [int(x) for x in g.sort_values("rang")["num"]]
    return out


def non_partants(cnx: sqlite3.Connection) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {}
    for cid, n in cnx.execute("SELECT course_id, num FROM partants WHERE non_partant=1"):
        out.setdefault(int(cid), []).append(int(n))
    return out
