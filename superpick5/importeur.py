"""Import des courses Super Pick5 (et de l'ancien Pick5) depuis l'API PMU.

- importer_jour : programme du jour -> course(s) du pari -> partants, cotes, non-partants, rapports pdv et Internet ;
- importer_periode : plusieurs jours (du plus récent au plus ancien), reprend là où il s'était arrêté.
Le cache disque (donnees/cache_pmu) est partagé avec le Quinté+ : seul un petit extrait du programme est gardé
(« sp5 » / « pick5 »), jamais le programme entier.

En ligne de commande :
    /usr/bin/python3 -m superpick5.importeur --superpick5          (depuis le 05/11/2026)
    /usr/bin/python3 -m superpick5.importeur --pick5 [--debut 2023-01-01]   (ancien Pick5, long, en arrière-plan)
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from datetime import date, datetime, timedelta
from typing import Callable, List, Optional

from quinte import lecture as L
from quinte.api import ClientPMU, ErreurAPI
from quinte.config import DONNEES, Regles, charger_regles
from quinte.db import noter, parametre, poser_parametre
from quinte.importeur import (course_terminee, enregistrer_course, enregistrer_partants, enregistrer_pronostics,
                              enregistrer_rapports, enregistrer_snapshot, jours_a_importer, noter_import)

from .db import connecter, connecter_pick5

JEUX = {"SUPER_PICK5": ("SUPER_PICK5", "E_SUPER_PICK5"), "PICK5": ("PICK5", "E_PICK5")}
DEBUT_SP5 = date(2026, 11, 5)
DEBUT_PRONO = date(2026, 7, 8)        # l'API ne publie pas de pronostic PMU sur ces courses avant cette date
PID_PICK5 = DONNEES / "import_pick5.pid"


def jeu_de(course: dict) -> Optional[str]:
    tp = {str(p.get("typePari") or p.get("codePari") or "") for p in course.get("paris") or []}
    for jeu, codes in JEUX.items():
        if tp & set(codes):
            return jeu
    return None


def trouver(programme: Optional[dict], jeu: str) -> list:
    out = []
    if not isinstance(programme, dict):
        return out
    p = programme.get("programme", programme)
    for r in p.get("reunions") or []:
        for c in r.get("courses") or []:
            if jeu_de(c) == jeu:
                out.append((r, c))
    return out


def extrait(client: ClientPMU, d: date, jeu: str, aujourd_hui: Optional[date] = None):
    """Courses du pari ce jour-là (réunion + course). Gardé sur disque pour les jours passés. None = pas de programme."""
    passe = d < (aujourd_hui or date.today())
    nom = jeu.lower().replace("_", "")
    if passe:
        x, trouve = client.lire_cache(d, nom)
        if trouve:
            return x
    prog = client.telecharger(client.chemin_programme(d))
    ext = None
    if prog is not None:
        ext = {"courses": [{"reunion": {k: v for k, v in r.items() if k != "courses"}, "course": c}
                           for r, c in trouver(prog, jeu)],
               "dates": (prog.get("programme") or {}).get("datesProgrammesDisponibles")}
    if passe:
        client.ecrire_cache(d, nom, ext)
    return ext


def rapports_complets(x, jeu: str) -> bool:
    if not isinstance(x, list):
        return False
    return any(str(b.get("typePari", "")) in JEUX[jeu] and b.get("rapports") for b in x if isinstance(b, dict))


def obtenir_rapports(client: ClientPMU, d: date, nom: str, chemin: str, jeu: str, cache: bool, garder: bool):
    """Des rapports incomplets ne sont jamais lus depuis le cache ni écrits dedans (même règle que le Quinté+)."""
    ancien = d < date.today() - timedelta(days=3)
    if cache:
        x, trouve = client.lire_cache(d, nom)
        if trouve and (ancien or rapports_complets(x, jeu)):
            return x
    x = client.telecharger(chemin)
    if garder and (ancien or rapports_complets(x, jeu)):
        client.ecrire_cache(d, nom, x)
    return x


def a_des_pronostics(cnx: sqlite3.Connection, course_id: int) -> bool:
    return cnx.execute("SELECT 1 FROM pronostics WHERE course_id=? AND source='PMU' LIMIT 1", (course_id,)).fetchone() \
        is not None


def importer_pronostics(cnx: sqlite3.Connection, client: ClientPMU, d: date, r_: int, c_: int, course_id: int,
                        passe: bool) -> int:
    """Pronostic PMU (et synthèses) de la course, s'il est publié. Renvoie le nombre de lignes du pronostic PMU."""
    sel = client.obtenir(d, f"R{r_}C{c_}_pronostics", client.chemin_course(d, r_, c_, "pronostics"),
                         cache=passe, garder=passe)
    det = client.obtenir(d, f"R{r_}C{c_}_pronostics_detailles", client.chemin_course(d, r_, c_, "pronostics-detailles"),
                         cache=passe, garder=passe)
    pronos = L.lire_pronostics(sel, det)
    enregistrer_pronostics(cnx, course_id, pronos)
    return sum(1 for p in pronos if p["source"] == "PMU")


def importer_jour(cnx: sqlite3.Connection, client: ClientPMU, d: date, jeu: str = "SUPER_PICK5",
                  aujourd_hui: Optional[date] = None, snapshot: bool = False, pronostics: bool = True) -> dict:
    auj = aujourd_hui or date.today()
    passe = d < auj
    M = L.Manques()
    ext = extrait(client, d, jeu, auj)
    if ext is None:
        noter_import(cnx, d, "vide", "pas de programme (HTTP 204)")
        return {"statut": "vide", "course_id": None, "terminee": passe}
    if not ext.get("courses"):
        noter_import(cnx, d, "pas_de_quinte", f"aucune course {jeu} ce jour-là")
        return {"statut": "pas_de_quinte", "course_id": None, "terminee": passe}
    dernier, messages, toutes = None, [], True
    for bloc in ext["courses"]:
        ligne = L.lire_course(bloc["reunion"], bloc["course"], M)
        ligne["date_course"] = d.isoformat()
        r_, c_ = ligne["reunion"], ligne["course"]
        if r_ is None or c_ is None:
            continue
        terminee = course_terminee(ligne.get("statut")) or passe
        toutes = toutes and terminee
        part = client.obtenir(d, f"R{r_}C{c_}_participants", client.chemin_course(d, r_, c_, "participants"),
                              cache=terminee, garder=terminee)
        partants = L.lire_partants(part, M)
        rp = ri = []
        if terminee or ligne.get("arrivee"):
            garder = terminee and course_terminee(ligne.get("statut")) or passe
            rp = L.lire_rapports(obtenir_rapports(client, d, f"R{r_}C{c_}_rapports_pdv",
                                                  client.chemin_course(d, r_, c_, "rapports-definitifs?specialisation=OFFLINE"),
                                                  jeu, terminee, garder), "pdv", M)
            ri = L.lire_rapports(obtenir_rapports(client, d, f"R{r_}C{c_}_rapports_internet",
                                                  client.chemin_course(d, r_, c_, "rapports-definitifs?specialisation=INTERNET"),
                                                  jeu, terminee, garder), "internet", M)
        if partants:
            ligne["nb_partants"] = sum(1 for p in partants if not p["non_partant"])
            if ligne.get("nb_declares") is None:
                ligne["nb_declares"] = len(partants)
        cid = enregistrer_course(cnx, ligne)
        enregistrer_partants(cnx, cid, partants)
        enregistrer_rapports(cnx, cid, "pdv", rp)
        enregistrer_rapports(cnx, cid, "internet", ri)
        if snapshot and partants:
            enregistrer_snapshot(cnx, cid, partants)
        if pronostics and d >= DEBUT_PRONO and not a_des_pronostics(cnx, cid):
            try:
                importer_pronostics(cnx, client, d, r_, c_, cid, passe)
            except ErreurAPI as e:          # le pronostic ne doit jamais bloquer l'import de la course
                noter(cnx, "erreur", f"pronostic {jeu} {d} : {e}")
        dernier = cid
        if terminee and not any(x["type_pari"] == jeu for x in rp):
            messages.append("pas de rapports point de vente")
    statut = "ok" if dernier and not messages else ("incomplet" if dernier else "erreur")
    if not passe and not toutes:
        statut = "en_cours"
    noter_import(cnx, d, statut, "; ".join(messages))
    cnx.commit()
    return {"statut": statut, "course_id": dernier, "terminee": toutes}


def rattraper_pronostics(cnx: sqlite3.Connection, client: ClientPMU, aujourd_hui: Optional[date] = None) -> dict:
    """Pronostic PMU des courses déjà en base (depuis le 08/07/2026) qui n'en ont pas encore. {trouvés, absents}."""
    auj = aujourd_hui or date.today()
    out = {"trouves": 0, "absents": []}
    for r in cnx.execute("SELECT id, date_course, reunion, course FROM courses WHERE date_course >= ? ORDER BY date_course",
                         (DEBUT_PRONO.isoformat(),)).fetchall():
        if a_des_pronostics(cnx, r["id"]):
            out["trouves"] += 1
            continue
        d = date.fromisoformat(r["date_course"])
        if importer_pronostics(cnx, client, d, r["reunion"], r["course"], r["id"], d < auj):
            out["trouves"] += 1
        else:
            out["absents"].append(r["date_course"])
    cnx.commit()
    return out


def importer_periode(cnx: sqlite3.Connection, debut: date, fin: date, jeu: str = "SUPER_PICK5",
                     client: Optional[ClientPMU] = None, R: Optional[Regles] = None,
                     progression: Optional[Callable[[int, int, date, str], None]] = None) -> dict:
    R = R or charger_regles()
    client = client or ClientPMU(R)
    compte: dict = {}
    jours = jours_a_importer(cnx, debut, fin)
    for i, d in enumerate(jours, 1):
        try:
            s = importer_jour(cnx, client, d, jeu)["statut"]
        except ErreurAPI as e:
            noter_import(cnx, d, "erreur", str(e))
            s = "erreur"
        except Exception as e:          # données inattendues : on note et on continue
            noter_import(cnx, d, "erreur", repr(e))
            noter(cnx, "erreur", f"{jeu} {d.isoformat()} : {e!r}")
            s = "erreur"
        cnx.commit()
        compte[s] = compte.get(s, 0) + 1
        if progression:
            progression(i, len(jours), d, s)
    return compte


def import_pick5_en_cours() -> bool:
    try:
        os.kill(int(PID_PICK5.read_text()), 0)
        return True
    except Exception:
        return False


def lancer_pick5_en_arriere_plan(debut: Optional[str] = None) -> bool:
    import subprocess
    if import_pick5_en_cours():
        return False
    args = [sys.executable, "-m", "superpick5.importeur", "--pick5"] + (["--debut", debut] if debut else [])
    with open(DONNEES / "import_pick5.log", "a") as log:
        subprocess.Popen(args, cwd=str(DONNEES.parent), stdout=log, stderr=log, start_new_session=True)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Import Super Pick5 / Pick5 (PMU)")
    ap.add_argument("--superpick5", action="store_true")
    ap.add_argument("--pick5", action="store_true")
    ap.add_argument("--debut", default=None)
    a = ap.parse_args(argv)
    R = charger_regles()
    hier = date.today() - timedelta(days=1)
    if a.superpick5:
        cnx = connecter()
        print(importer_periode(cnx, DEBUT_SP5, date.today(), "SUPER_PICK5", R=R), flush=True)
    if a.pick5:
        PID_PICK5.write_text(str(os.getpid()))
        cnx = connecter_pick5()
        debut = date.fromisoformat(a.debut or str(R.valeur("superpick5", "pick5_historique_debut", defaut="2013-01-01")))
        def prog(i, n, d, s):
            if i % 20 == 0 or i == n:
                poser_parametre(cnx, "import_progression", f"{i}/{n} · {d.isoformat()}")
                cnx.commit()
                print(f"{datetime.now():%H:%M:%S} {i}/{n} {d} {s}", flush=True)
        try:
            print(importer_periode(cnx, debut, min(hier, DEBUT_SP5 - timedelta(days=1)), "PICK5", R=R,
                                   progression=prog), flush=True)
        finally:
            try:
                PID_PICK5.unlink()
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
