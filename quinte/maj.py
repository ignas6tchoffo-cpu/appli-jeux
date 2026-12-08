"""Mise à jour automatique du Quinté+ du jour, alertes et notifications macOS.

- dans l'application : à l'ouverture, puis dans un « fragment » Streamlit qui se relance tout seul ;
- appli fermée : un LaunchAgent macOS lance toutes les 5 minutes   /usr/bin/python3 -m quinte.maj --agent
  Le programme ne contacte le PMU que s'il y a quelque chose à faire (programme du matin, cotes avant le départ,
  résultats après la course, rattrapage du soir) : le reste du temps il s'arrête tout de suite.
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
import subprocess
import sys
from datetime import date, datetime, time, timedelta
from typing import List, Optional, Tuple

from .api import ClientPMU, ErreurAPI
from .config import Regles, charger_regles
from .db import connecter, noter, parametre, poser_parametre
from .importeur import importer_jour, jours_a_importer

journal = logging.getLogger("quinte")


def _heure(t: str) -> time:
    h, m = str(t).split(":")
    return time(int(h), int(m))


def course_du_jour(cnx: sqlite3.Connection, jour: date) -> Optional[sqlite3.Row]:
    return cnx.execute("SELECT * FROM courses WHERE date_course=? ORDER BY reunion, course LIMIT 1",
                       (jour.isoformat(),)).fetchone()


def depart(course) -> Optional[datetime]:
    if course is None or not course["heure_depart"]:
        return None
    return datetime.strptime(course["heure_depart"], "%Y-%m-%dT%H:%M")


def intervalle(course, maintenant: datetime, R: Regles) -> Optional[timedelta]:
    """Délai entre deux mises à jour de la course du jour. None = plus rien à faire aujourd'hui."""
    if course is None:
        return timedelta(minutes=30)
    if course["statut"] and "ARRIVEE_DEFINITIVE" in course["statut"]:
        return None
    dep = depart(course)
    if dep is None:
        return timedelta(minutes=30)
    fin = int(R.valeur("mise_a_jour", "fin_minutes_avant_depart", defaut=30))
    if maintenant >= dep:
        return timedelta(minutes=5)          # on attend l'arrivée et les rapports
    if dep - maintenant <= timedelta(minutes=fin):
        return timedelta(minutes=int(R.valeur("mise_a_jour", "cotes_fin_toutes_les_minutes", defaut=1)))
    return timedelta(minutes=int(R.valeur("mise_a_jour", "cotes_toutes_les_minutes", defaut=5)))


def non_partants(cnx: sqlite3.Connection, course_id: int) -> List[Tuple[int, str]]:
    return [(r[0], r[1]) for r in cnx.execute("SELECT num, nom FROM partants WHERE course_id=? AND non_partant=1 "
                                              "ORDER BY num", (course_id,))]


def nb_rapports(cnx: sqlite3.Connection, course_id: int) -> int:
    return cnx.execute("SELECT COUNT(*) FROM rapports WHERE course_id=?", (course_id,)).fetchone()[0]


def a_faire(cnx: sqlite3.Connection, maintenant: datetime, R: Regles, force: bool = False) -> bool:
    """Faut-il contacter le PMU maintenant ?"""
    if force:
        return True
    jour = maintenant.date()
    if maintenant.time() < _heure(R.valeur("mise_a_jour", "programme_le_matin", defaut="08:00")):
        return False
    derniere = parametre(cnx, "maj_jour_derniere")
    c = course_du_jour(cnx, jour)
    if c is None:
        imp = cnx.execute("SELECT statut, le FROM imports WHERE date_course=?", (jour.isoformat(),)).fetchone()
        if imp and imp[0] in ("pas_de_quinte", "vide"):
            # revérifier toutes les 2 heures (le programme peut arriver plus tard)
            return not derniere or maintenant - datetime.fromisoformat(derniere) >= timedelta(hours=2)
        return True
    pas = intervalle(c, maintenant, R)
    if pas is None:      # course finie : encore un passage tant que les rapports manquent
        if nb_rapports(cnx, c["id"]):
            return False
        pas = timedelta(minutes=5)
    return not derniere or maintenant - datetime.fromisoformat(derniere) >= pas - timedelta(seconds=5)


def mettre_a_jour(cnx: sqlite3.Connection, client: Optional[ClientPMU] = None, maintenant: Optional[datetime] = None,
                  R: Optional[Regles] = None, force: bool = False, rattrapage_jours: int = 7) -> dict:
    """Met à jour la course du jour (et rattrape les derniers jours). Renvoie ce qui a changé."""
    R = R or charger_regles()
    maintenant = maintenant or datetime.now()
    jour = maintenant.date()
    res = {"fait": False, "nouveaux_np": [], "course_id": None, "message": "", "erreur": None}
    if not a_faire(cnx, maintenant, R, force):
        return res
    client = client or ClientPMU(R)
    avant = course_du_jour(cnx, jour)
    np_avant = set(n for n, _ in non_partants(cnx, avant["id"])) if avant is not None else None
    try:
        r = importer_jour(cnx, client, jour, aujourd_hui=jour, snapshot=True)
        res.update(fait=True, course_id=r["course_id"], message=r["statut"])
        # rattrapage des jours précédents (une fois par jour)
        if parametre(cnx, "rattrapage_fait") != jour.isoformat():
            for d in jours_a_importer(cnx, jour - timedelta(days=rattrapage_jours), jour - timedelta(days=1)):
                importer_jour(cnx, client, d, aujourd_hui=jour)
            poser_parametre(cnx, "rattrapage_fait", jour.isoformat())
    except ErreurAPI as e:
        res["erreur"] = str(e)
        noter(cnx, "erreur", f"mise à jour du jour : {e}")
    poser_parametre(cnx, "maj_jour_derniere", maintenant.isoformat(timespec="seconds"))
    apres = course_du_jour(cnx, jour)
    if apres is not None and np_avant is not None:
        res["nouveaux_np"] = [(n, nom) for n, nom in non_partants(cnx, apres["id"]) if n not in np_avant]
    cnx.commit()
    return res


# --- alertes -------------------------------------------------------------------------------------------

def alertes_du_jour(cnx: sqlite3.Connection, maintenant: datetime, R: Regles, nouveaux_np=()) -> List[Tuple[str, str]]:
    """(clé unique, texte) des alertes à montrer aujourd'hui. Les clés évitent d'envoyer deux fois la même."""
    jour = maintenant.date()
    c = course_du_jour(cnx, jour)
    if c is None:
        return []
    out = []
    j = jour.isoformat()
    if (c["cagnotte_quinte"] or 0) > 0 or (c["cagnotte_quinte_internet"] or 0) > 0:
        m = max(c["cagnotte_quinte"] or 0, c["cagnotte_quinte_internet"] or 0)
        out.append((f"{j}-cagnotte", f"Cagnotte sur le Quinté+ aujourd'hui : {m:,.0f} €".replace(",", " ")))
    if c["cagnottes"]:
        out.append((f"{j}-cagnottes", f"Cagnottes du jour : {c['cagnottes']}"))
    if c["option_max"] and "jackpot" in str(c["option_max"]).lower():
        out.append((f"{j}-jackpot", "Jackpot annoncé sur le Quinté+ aujourd'hui"))
    for n, nom in nouveaux_np:
        out.append((f"{j}-np-{n}", f"Nouveau non-partant sur le Quinté+ : n°{n} {nom or ''}".strip()))
    dep = depart(c)
    avant = int(R.valeur("mise_a_jour", "agent_minutes_avant_depart", defaut=15))
    if dep and timedelta(0) < dep - maintenant <= timedelta(minutes=avant + 3):
        out.append((f"{j}-valider", f"C'est le moment de valider ton Quinté+ : départ à {dep:%Hh%M} "
                                    f"({c['hippodrome'] or ''}, R{c['reunion']}C{c['course']})"))
    if c["arrivee"] and nb_rapports(cnx, c["id"]):
        out.append((f"{j}-resultats", "Arrivée du Quinté+ : " + " - ".join(c["arrivee"].split("-")[:5])))
    return out


def nouvelles_alertes(cnx: sqlite3.Connection, alertes: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    out = []
    for cle, texte in alertes:
        if cnx.execute("SELECT 1 FROM alertes WHERE cle=?", (cle,)).fetchone() is None:
            cnx.execute("INSERT INTO alertes(cle, texte) VALUES (?, ?)", (cle, texte))
            out.append((cle, texte))
    cnx.commit()
    return out


def notifier(texte: str, titre: str = "Quinté+") -> bool:
    """Notification macOS (osascript). Ne fait rien ailleurs."""
    if sys.platform != "darwin":
        return False
    t = texte.replace("\\", "").replace('"', "'")
    ti = titre.replace('"', "'")
    try:
        subprocess.run(["osascript", "-e", f'display notification "{t}" with title "{ti}" sound name "Glass"'],
                       check=False, timeout=10, capture_output=True)
        return True
    except Exception:
        return False


def agent(force: bool = False) -> int:
    """Passage du LaunchAgent : mise à jour si nécessaire, rattrapage du soir, notifications."""
    R = charger_regles()
    maintenant = datetime.now()
    cnx = connecter()
    res = mettre_a_jour(cnx, maintenant=maintenant, R=R, force=force)
    # rattrapage du soir : la course du jour et les 7 derniers jours, une fois
    soir = _heure((R.valeur("mise_a_jour", "agent_heures", defaut=["21:00"]) or ["21:00"])[-1])
    if maintenant.time() >= soir and parametre(cnx, "agent_soir") != maintenant.date().isoformat():
        try:
            client = ClientPMU(R)
            for d in jours_a_importer(cnx, maintenant.date() - timedelta(days=7), maintenant.date()):
                importer_jour(cnx, client, d, aujourd_hui=maintenant.date())
            poser_parametre(cnx, "agent_soir", maintenant.date().isoformat())
            cnx.commit()
        except ErreurAPI as e:
            noter(cnx, "erreur", f"agent du soir : {e}")
    # suivi « à blanc » du Simple gagnant (10-15 min avant le départ) et programme de la prochaine course
    try:
        from . import calculs as CA
        from . import direct as DI
        DI.noter_suivi_blanc(cnx, maintenant, R, predire=lambda cid: CA.predictions(cid, cnx, R))
        c = course_du_jour(cnx, maintenant.date())
        if c is None or c["arrivee"] or (depart(c) and depart(c) < maintenant):
            DI._importer_prochaines(cnx, ClientPMU(R), maintenant, R)
    except Exception as e:
        noter(cnx, "erreur", f"agent (suivi à blanc / prochaine course) : {e}")
    for _, texte in nouvelles_alertes(cnx, alertes_du_jour(cnx, maintenant, R, res.get("nouveaux_np", []))):
        notifier(texte)
    # Super Pick5 (rubrique à part, sa propre base) : même passage, sans réinstaller le LaunchAgent
    try:
        from superpick5.maj import agent_passage
        agent_passage(maintenant)
    except Exception as e:
        noter(cnx, "erreur", f"agent Super Pick5 : {e}")
    poser_parametre(cnx, "agent_dernier_passage", maintenant.isoformat(timespec="seconds"))
    cnx.commit()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mise à jour du Quinté+ du jour")
    ap.add_argument("--agent", action="store_true", help="passage du LaunchAgent (notifications)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.agent:
        return agent(a.force)
    cnx = connecter()
    print(mettre_a_jour(cnx, force=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
