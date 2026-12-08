"""Import des courses Quinté+ (une par jour) dans donnees/quinte.db.

- importer_jour : programme du jour -> course Quinté+ -> partants, rapports (point de vente et Internet), pronostics.
- importer_historique : du plus récent au plus ancien, reprend là où il s'était arrêté (table imports).

En ligne de commande (lancé en arrière-plan, peut durer plusieurs heures) :
    /usr/bin/python3 -m quinte.importeur --historique
"""
from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
from datetime import date, datetime, timedelta
from typing import Callable, List, Optional

from . import lecture as L
from .api import ClientPMU, ErreurAPI
from .config import DONNEES, Regles, charger_regles
from .db import connecter, noter, parametre, poser_parametre

journal = logging.getLogger("quinte")
COLS_COURSE = ["date_course", "reunion", "course", "hippodrome_code", "hippodrome", "libelle", "discipline",
               "specialite", "distance", "corde", "parcours", "categorie", "autostart", "nb_declares", "nb_partants",
               "allocation", "heure_depart", "depart_ms", "statut", "meteo", "conditions", "duree_course_ms", "arrivee",
               "e_paris", "cagnotte_quinte", "cagnotte_quinte_internet", "cagnottes", "option_max", "evenements"]
COLS_PARTANT = ["num", "nom", "id_cheval", "statut", "non_partant", "disqualifie", "incident", "ordre_arrivee",
                "cote_direct", "cote_reference", "favori", "driver", "driver_change", "entraineur", "proprietaire",
                "eleveur", "age", "sexe", "race", "musique", "deferre", "oeilleres", "handicap_distance", "poids",
                "place_corde", "gains_carriere", "gains_victoires", "gains_place", "gains_annee", "gains_annee_prec",
                "nb_courses", "nb_victoires", "nb_places", "supplement", "temps_obtenu", "reduction_km",
                "avis_entraineur", "inedit", "pere", "mere"]
PID = DONNEES / "import_quinte.pid"
TERMINEE = ("ARRIVEE_DEFINITIVE", "ARRIVEE_DEFINITIVE_COMPLETE", "FIN_COURSE")


def course_terminee(statut: Optional[str]) -> bool:
    return bool(statut) and ("ARRIVEE_DEFINITIVE" in statut)


# --- écriture en base ----------------------------------------------------------------------------------

def enregistrer_course(cnx: sqlite3.Connection, ligne: dict) -> int:
    vals = [ligne.get(k) for k in COLS_COURSE]
    maj = ", ".join(f"{k}=excluded.{k}" for k in COLS_COURSE[3:])
    cnx.execute(f"INSERT INTO courses({', '.join(COLS_COURSE)}) VALUES ({', '.join('?' * len(COLS_COURSE))}) "
                f"ON CONFLICT(date_course, reunion, course) DO UPDATE SET {maj}, maj_le=datetime('now','localtime')",
                vals)
    return cnx.execute("SELECT id FROM courses WHERE date_course=? AND reunion=? AND course=?",
                       (ligne["date_course"], ligne["reunion"], ligne["course"])).fetchone()[0]


def enregistrer_partants(cnx: sqlite3.Connection, course_id: int, partants: List[dict]) -> None:
    cols = ["course_id"] + COLS_PARTANT
    maj = ", ".join(f"{k}=excluded.{k}" for k in COLS_PARTANT[1:])
    for p in partants:
        cnx.execute(f"INSERT INTO partants({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
                    f"ON CONFLICT(course_id, num) DO UPDATE SET {maj}", [course_id] + [p.get(k) for k in COLS_PARTANT])


def enregistrer_rapports(cnx: sqlite3.Connection, course_id: int, canal: str, rapports: List[dict]) -> None:
    if not rapports:
        return
    cnx.execute("DELETE FROM rapports WHERE course_id=? AND canal=?", (course_id, canal))
    for r in rapports:
        cnx.execute("INSERT OR REPLACE INTO rapports(course_id, canal, type_pari, libelle, combinaison, dividende_1e, "
                    "dividende_base, mise_base, nb_gagnants, rembourse) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (course_id, canal, r["type_pari"], r["libelle"], r["combinaison"], r["dividende_1e"],
                     r["dividende_base"], r["mise_base"], r["nb_gagnants"], r["rembourse"]))


def enregistrer_pronostics(cnx: sqlite3.Connection, course_id: int, pronos: List[dict]) -> None:
    if not pronos:
        return
    cnx.execute("DELETE FROM pronostics WHERE course_id=?", (course_id,))
    for p in pronos:
        cnx.execute("INSERT OR REPLACE INTO pronostics(course_id, source, auteur, rang, num, info) VALUES (?,?,?,?,?,?)",
                    (course_id, p["source"], p["auteur"], p["rang"], p["num"], p["info"]))


def enregistrer_snapshot(cnx: sqlite3.Connection, course_id: int, partants: List[dict], quand: Optional[datetime] = None):
    h = (quand or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    for p in partants:
        cnx.execute("INSERT OR IGNORE INTO cotes_snapshots(course_id, num, horodatage, cote_direct, cote_reference, statut) "
                    "VALUES (?,?,?,?,?,?)", (course_id, p["num"], h, p.get("cote_direct"), p.get("cote_reference"),
                                             p.get("statut")))


def noter_import(cnx: sqlite3.Connection, d: date, statut: str, message: str = "") -> None:
    cnx.execute("INSERT INTO imports(date_course, statut, message) VALUES (?,?,?) ON CONFLICT(date_course) DO UPDATE "
                "SET statut=excluded.statut, message=excluded.message, le=datetime('now','localtime')",
                (d.isoformat(), statut, message[:1000]))


# --- un jour --------------------------------------------------------------------------------------------

def programme_quinte(client: ClientPMU, d: date, aujourd_hui: Optional[date] = None):
    """Extrait du programme (courses Quinté+). Gardé sur disque pour les jours passés."""
    passe = d < (aujourd_hui or date.today())
    if passe:
        x, trouve = client.lire_cache(d, "quinte")
        if trouve:
            return x
    prog = client.telecharger(client.chemin_programme(d))
    ext = None
    if prog is not None:
        ext = L.extrait_programme(prog) or {"quinte": [], "dates": (prog.get("programme") or {}).get("datesProgrammesDisponibles")}
    if passe:
        client.ecrire_cache(d, "quinte", ext)
    return ext


def rapports_complets(x) -> bool:
    """Les rapports du Quinté+ sont-ils vraiment publiés ? Juste après l'arrivée, le PMU répond souvent « vide »
    (HTTP 204) ou seulement quelques paris sans montants : il ne faut pas garder ça comme définitif."""
    if not isinstance(x, list):
        return False
    return any(str(b.get("typePari", "")) in ("QUINTE_PLUS", "E_QUINTE_PLUS") and b.get("rapports")
               for b in x if isinstance(b, dict))


def obtenir_rapports(client: ClientPMU, d: date, nom: str, chemin: str, cache: bool, garder: bool):
    """Comme client.obtenir, mais des rapports incomplets ne sont jamais lus depuis le cache ni écrits dedans
    (avant : un « vide » reçu 15 minutes après l'arrivée restait en cache, et les tickets restaient « en attente »)."""
    ancien = d < date.today() - timedelta(days=3)       # vieux jour : ce qu'on a est définitif, même vide
    if cache:
        x, trouve = client.lire_cache(d, nom)
        if trouve and (ancien or rapports_complets(x)):
            return x
    x = client.telecharger(chemin)
    if garder and (ancien or rapports_complets(x)):
        client.ecrire_cache(d, nom, x)
    return x


def importer_jour(cnx: sqlite3.Connection, client: ClientPMU, d: date, aujourd_hui: Optional[date] = None,
                  pronostics: bool = True, snapshot: bool = False) -> dict:
    """Importe (ou met à jour) la course Quinté+ du jour d. Renvoie {statut, course_id, message, terminee}."""
    auj = aujourd_hui or date.today()
    passe = d < auj
    M = L.Manques()
    ext = programme_quinte(client, d, auj)
    if ext is None:
        noter_import(cnx, d, "vide", "pas de programme (HTTP 204)")
        return {"statut": "vide", "course_id": None, "message": "pas de programme", "terminee": passe}
    if not passe and ext.get("dates"):
        poser_parametre(cnx, "dates_programmes", ",".join(str(x) for x in ext["dates"]))
    if not ext.get("quinte"):
        noter_import(cnx, d, "pas_de_quinte", "aucune course Quinté+ ce jour-là")
        return {"statut": "pas_de_quinte", "course_id": None, "message": "pas de Quinté+", "terminee": passe}
    dernier_id = None
    messages = []
    terminee_toutes = True
    for bloc in ext["quinte"]:
        reunion, c = bloc["reunion"], bloc["course"]
        ligne = L.lire_course(reunion, c, M)
        ligne["date_course"] = d.isoformat()
        r_, c_ = ligne["reunion"], ligne["course"]
        if r_ is None or c_ is None:
            messages.append("numéro de réunion ou de course absent")
            continue
        terminee = course_terminee(ligne.get("statut")) or passe
        terminee_toutes = terminee_toutes and terminee
        # participants : depuis le cache seulement si la course est finie
        part = client.obtenir(d, f"R{r_}C{c_}_participants", client.chemin_course(d, r_, c_, "participants"),
                              cache=terminee, garder=terminee)
        partants = L.lire_partants(part, M)
        rap_pdv = rap_int = []
        if terminee or ligne.get("arrivee"):
            rp = obtenir_rapports(client, d, f"R{r_}C{c_}_rapports_pdv",
                                  client.chemin_course(d, r_, c_, "rapports-definitifs?specialisation=OFFLINE"),
                                  cache=terminee, garder=terminee and course_terminee(ligne.get("statut")) or passe)
            rap_pdv = L.lire_rapports(rp, "pdv", M)
            if ligne.get("e_paris") or d >= date(2014, 1, 1):
                ri = obtenir_rapports(client, d, f"R{r_}C{c_}_rapports_internet",
                                      client.chemin_course(d, r_, c_, "rapports-definitifs?specialisation=INTERNET"),
                                      cache=terminee, garder=terminee and course_terminee(ligne.get("statut")) or passe)
                rap_int = L.lire_rapports(ri, "internet", M)
        pronos = []
        if pronostics and _pronostics_utiles(cnx, d):
            sel = client.obtenir(d, f"R{r_}C{c_}_pronostics", client.chemin_course(d, r_, c_, "pronostics"),
                                 cache=passe, garder=passe)
            det = client.obtenir(d, f"R{r_}C{c_}_pronostics_detailles",
                                 client.chemin_course(d, r_, c_, "pronostics-detailles"), cache=passe, garder=passe)
            pronos = L.lire_pronostics(sel, det)
            _compter_pronostics(cnx, d, bool(pronos))
        # nombre de partants réel
        if partants:
            ligne["nb_partants"] = sum(1 for p in partants if not p["non_partant"])
            if ligne.get("nb_declares") is None:
                ligne["nb_declares"] = len(partants)
        cid = enregistrer_course(cnx, ligne)
        enregistrer_partants(cnx, cid, partants)
        enregistrer_rapports(cnx, cid, "pdv", rap_pdv)
        enregistrer_rapports(cnx, cid, "internet", rap_int)
        enregistrer_pronostics(cnx, cid, pronos)
        if snapshot and partants:
            enregistrer_snapshot(cnx, cid, partants)
        dernier_id = cid
        if not partants:
            messages.append("pas de partants")
        if terminee and not rap_pdv:
            messages.append("pas de rapports point de vente")
    if M.champs:
        noter(cnx, "info", f"{d.isoformat()} champs absents : {M.texte()}")
    statut = "ok" if dernier_id and not messages else ("incomplet" if dernier_id else "erreur")
    if not passe and not terminee_toutes:
        statut = "en_cours"
    noter_import(cnx, d, statut, "; ".join(messages))
    return {"statut": statut, "course_id": dernier_id, "message": "; ".join(messages), "terminee": terminee_toutes}


def _pronostics_utiles(cnx: sqlite3.Connection, d: date) -> bool:
    limite = parametre(cnx, "pronostics_limite")
    return not (limite and d.isoformat() < limite)


def _compter_pronostics(cnx: sqlite3.Connection, d: date, trouve: bool) -> None:
    """En remontant le temps : après N jours sans pronostics, on arrête d'en demander pour les dates plus anciennes."""
    if trouve:
        poser_parametre(cnx, "pronostics_vides_suite", 0)
        plus_ancien = parametre(cnx, "pronostics_plus_ancien")
        if not plus_ancien or d.isoformat() < plus_ancien:
            poser_parametre(cnx, "pronostics_plus_ancien", d.isoformat())
        return
    n = int(parametre(cnx, "pronostics_vides_suite", 0) or 0) + 1
    poser_parametre(cnx, "pronostics_vides_suite", n)
    R = charger_regles()
    if n >= int(R.valeur("api", "pronostics_vides_avant_arret", defaut=30)) and parametre(cnx, "pronostics_plus_ancien"):
        poser_parametre(cnx, "pronostics_limite", d.isoformat())


# --- historique -----------------------------------------------------------------------------------------

def premiere_date(client: ClientPMU, cnx: sqlite3.Connection, debut: date, fin: date) -> date:
    """Cherche (par dichotomie) le premier jour qui a un programme. Résultat gardé dans les paramètres."""
    deja = parametre(cnx, "premiere_date")
    if deja:
        return date.fromisoformat(deja)
    bas, haut = debut, fin          # bas : sans programme (supposé), haut : avec programme
    if programme_quinte(client, bas) is not None:
        poser_parametre(cnx, "premiere_date", bas.isoformat())
        return bas
    while (haut - bas).days > 1:
        milieu = bas + timedelta(days=(haut - bas).days // 2)
        if programme_quinte(client, milieu) is not None:
            haut = milieu
        else:
            bas = milieu
    poser_parametre(cnx, "premiere_date", haut.isoformat())
    cnx.commit()
    return haut


def jours_a_importer(cnx: sqlite3.Connection, debut: date, fin: date, refaire_erreurs: bool = True) -> List[date]:
    faits = {r[0]: r[1] for r in cnx.execute("SELECT date_course, statut FROM imports")}
    out = []
    d = fin
    while d >= debut:
        s = faits.get(d.isoformat())
        if s is None or s == "en_cours" or (refaire_erreurs and s == "erreur"):
            out.append(d)
        d -= timedelta(days=1)
    return out


def importer_historique(cnx: sqlite3.Connection, client: Optional[ClientPMU] = None, fin: Optional[date] = None,
                        debut: Optional[date] = None, regles: Optional[Regles] = None,
                        progression: Optional[Callable[[int, int, date, str], None]] = None,
                        maximum: Optional[int] = None) -> dict:
    R = regles or charger_regles()
    client = client or ClientPMU(R)
    fin = fin or (date.today() - timedelta(days=1))
    if debut is None:
        debut = premiere_date(client, cnx, R.date("api", "premiere_date_cherchee"), date(2014, 6, 1))
    jours = jours_a_importer(cnx, debut, fin)
    if maximum:
        jours = jours[:maximum]
    poser_parametre(cnx, "import_historique_debut", debut.isoformat())
    poser_parametre(cnx, "import_historique_etat", "en cours")
    cnx.commit()
    compte = {"ok": 0, "pas_de_quinte": 0, "vide": 0, "incomplet": 0, "erreur": 0, "en_cours": 0}
    for i, d in enumerate(jours, 1):
        try:
            res = importer_jour(cnx, client, d)
            compte[res["statut"]] = compte.get(res["statut"], 0) + 1
            msg = res["statut"]
        except ErreurAPI as e:
            noter_import(cnx, d, "erreur", str(e))
            noter(cnx, "erreur", f"{d.isoformat()} : {e}")
            compte["erreur"] += 1
            msg = "erreur"
        except Exception as e:        # données inattendues : on note et on continue
            noter_import(cnx, d, "erreur", repr(e))
            noter(cnx, "erreur", f"{d.isoformat()} : {e!r}")
            compte["erreur"] += 1
            msg = "erreur"
        cnx.commit()
        if progression:
            progression(i, len(jours), d, msg)
    poser_parametre(cnx, "import_historique_etat", "terminé" if not compte["erreur"] else "terminé avec erreurs")
    poser_parametre(cnx, "import_historique_fin_le", datetime.now().strftime("%Y-%m-%d %H:%M"))
    cnx.commit()
    return compte


def etat_import(cnx: sqlite3.Connection) -> dict:
    r = cnx.execute("SELECT MIN(date_course), MAX(date_course), COUNT(*) FROM courses").fetchone()
    par = {s: n for s, n in cnx.execute("SELECT statut, COUNT(*) FROM imports GROUP BY statut")}
    return {"premiere": r[0], "derniere": r[1], "nb_courses": r[2], "par_statut": par,
            "etat": parametre(cnx, "import_historique_etat"), "debut": parametre(cnx, "import_historique_debut"),
            "premiere_date": parametre(cnx, "premiere_date"), "progression": parametre(cnx, "import_progression")}


def import_en_cours() -> bool:
    """Un import de l'historique tourne-t-il (fichier PID d'un processus vivant) ?"""
    try:
        pid = int(PID.read_text())
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def lancer_import_en_arriere_plan() -> bool:
    """Lance l'import de l'historique dans un processus séparé (l'appli reste utilisable)."""
    import subprocess
    if import_en_cours():
        return False
    racine = DONNEES.parent
    with open(DONNEES / "import_quinte.log", "a") as log:
        subprocess.Popen([sys.executable, "-m", "quinte.importeur", "--historique"], cwd=str(racine), stdout=log,
                         stderr=log, start_new_session=True)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Import de l'historique Quinté+ (PMU)")
    ap.add_argument("--historique", action="store_true", help="importer tout l'historique (long)")
    ap.add_argument("--maximum", type=int, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    cnx = connecter()
    if a.historique:
        PID.write_text(str(os.getpid()))
        def prog(i, n, d, msg):
            if i % 10 == 0 or i == n:
                poser_parametre(cnx, "import_progression", f"{i}/{n} · {d.isoformat()}")
                print(f"{datetime.now():%H:%M:%S} {i}/{n} {d} {msg}", flush=True)
        try:
            c = importer_historique(cnx, progression=prog, maximum=a.maximum)
            print("Terminé :", c, flush=True)
        finally:
            PID.unlink(missing_ok=True) if hasattr(PID, "unlink") else None
    return 0


if __name__ == "__main__":
    sys.exit(main())
