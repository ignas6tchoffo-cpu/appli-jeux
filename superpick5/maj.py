"""Mise à jour automatique du Super Pick5 du jour (mêmes règles de fraîcheur que le Quinté+), suivi « à blanc » des
tickets des 3 méthodes ~15 min avant le départ, et alertes macOS. Appelé :
- dans l'appli (pages Super Pick5, fil d'arrière-plan) ;
- appli fermée : par le LaunchAgent du Quinté+ déjà installé (quinte.maj --agent appelle agent_passage)."""
from __future__ import annotations

import sqlite3
import threading
import time as _time
from datetime import date, datetime, timedelta
from typing import List, Optional

import pandas as pd

from quinte import maj as MJ
from quinte.api import ClientPMU, ErreurAPI
from quinte.config import Regles, charger_regles
from quinte.db import noter, parametre, poser_parametre
from quinte.tickets import Ticket, gain_ticket

from . import methodes as SM
from .db import connecter
from .importeur import importer_jour, jours_a_importer, DEBUT_SP5

TICKETS_SUIVI = [("u", "Unitaire 2 €", "unitaire", 5, 100), ("c6", "Combiné 6 Flexi 25 %", "combine", 6, 25),
                 ("c7", "Combiné 7 Flexi 25 %", "combine", 7, 25), ("c8", "Combiné 8 Flexi 25 %", "combine", 8, 25)]


def prochaine_course(cnx: sqlite3.Connection, maintenant: Optional[datetime] = None):
    """La course du jour si elle n'est pas finie, sinon la prochaine connue, sinon la dernière."""
    m = maintenant or datetime.now()
    r = cnx.execute("SELECT * FROM courses WHERE date_course >= ? AND (arrivee IS NULL OR arrivee = '') "
                    "ORDER BY date_course, heure_depart LIMIT 1", (m.date().isoformat(),)).fetchone()
    return r or cnx.execute("SELECT * FROM courses ORDER BY date_course DESC, heure_depart DESC LIMIT 1").fetchone()


def derniere_terminee(cnx: sqlite3.Connection):
    return cnx.execute("SELECT * FROM courses WHERE arrivee IS NOT NULL AND arrivee != '' "
                       "ORDER BY date_course DESC, heure_depart DESC LIMIT 1").fetchone()


def jours_sans_pdv(cnx: sqlite3.Connection, maintenant: datetime, jours: int = 3) -> List[date]:
    """Jours récents (3 derniers) dont la course est finie, avec des rapports Super Pick5 Internet mais aucun
    rapport point de vente."""
    q = ("SELECT c.date_course FROM courses c WHERE c.arrivee IS NOT NULL AND c.arrivee != '' AND c.date_course >= ? "
         "AND c.date_course <= ? "
         "AND EXISTS (SELECT 1 FROM rapports r WHERE r.course_id=c.id AND r.canal='internet' AND r.type_pari='SUPER_PICK5') "
         "AND NOT EXISTS (SELECT 1 FROM rapports r WHERE r.course_id=c.id AND r.canal='pdv' AND r.type_pari='SUPER_PICK5')")
    debut = (maintenant.date() - timedelta(days=jours)).isoformat()
    return sorted({date.fromisoformat(r[0]) for r in cnx.execute(q, (debut, maintenant.date().isoformat()))})


def mettre_a_jour(cnx: sqlite3.Connection, client: Optional[ClientPMU] = None, maintenant: Optional[datetime] = None,
                  R: Optional[Regles] = None, force: bool = False) -> dict:
    R = R or charger_regles()
    maintenant = maintenant or datetime.now()
    jour = maintenant.date()
    res = {"fait": False, "erreur": None}
    manque = jours_sans_pdv(cnx, maintenant)
    if manque and not force and not MJ.a_faire(cnx, maintenant, R, False):
        # course finie avec les rapports Internet mais pas encore ceux des points de vente : on redemande
        # (le PMU les publie parfois plus tard) toutes les 15 minutes, et seulement ces jours-là
        der = parametre(cnx, "pdv_derniere")
        if der and maintenant - datetime.fromisoformat(der) < timedelta(minutes=15):
            return res
        client = client or ClientPMU(R)
        try:
            for d in manque:
                importer_jour(cnx, client, d, "SUPER_PICK5", aujourd_hui=jour)
            res.update(fait=True, statut="rapports pdv redemandés")
        except ErreurAPI as e:
            res["erreur"] = str(e)
            noter(cnx, "erreur", f"Super Pick5 (rapports pdv) : {e}")
        poser_parametre(cnx, "pdv_derniere", maintenant.isoformat(timespec="seconds"))
        cnx.commit()
        return res
    if not MJ.a_faire(cnx, maintenant, R, force):
        return res
    client = client or ClientPMU(R)
    try:
        r = importer_jour(cnx, client, jour, "SUPER_PICK5", aujourd_hui=jour, snapshot=True)
        res.update(fait=True, statut=r["statut"])
        if parametre(cnx, "rattrapage_fait") != jour.isoformat():
            for d in jours_a_importer(cnx, max(DEBUT_SP5, jour - timedelta(days=7)), jour - timedelta(days=1)):
                importer_jour(cnx, client, d, "SUPER_PICK5", aujourd_hui=jour)
            poser_parametre(cnx, "rattrapage_fait", jour.isoformat())
        c = MJ.course_du_jour(cnx, jour)
        if c is None or c["arrivee"] or (MJ.depart(c) and MJ.depart(c) < maintenant):
            demain = jour + timedelta(days=1)
            if parametre(cnx, "prochaine_essai") != f"{demain}-{maintenant:%H}":
                importer_jour(cnx, client, demain, "SUPER_PICK5", aujourd_hui=jour)
                poser_parametre(cnx, "prochaine_essai", f"{demain}-{maintenant:%H}")
    except ErreurAPI as e:
        res["erreur"] = str(e)
        noter(cnx, "erreur", f"Super Pick5 : {e}")
    poser_parametre(cnx, "maj_jour_derniere", maintenant.isoformat(timespec="seconds"))
    cnx.commit()
    return res


def noter_suivi_blanc(cnx: sqlite3.Connection, maintenant: datetime, R: Regles) -> List[str]:
    """10-15 min avant le départ (jusqu'à 5 min si raté) : note les 10 premiers chevaux de chaque méthode avec les
    cotes du moment. Une seule fois par course et par méthode."""
    c = MJ.course_du_jour(cnx, maintenant.date())
    dep = MJ.depart(c)
    if c is None or dep is None or c["arrivee"]:
        return []
    reste = (dep - maintenant).total_seconds() / 60
    if not (float(R.valeur("suivi_blanc", "minutes_tard", defaut=5)) <= reste <= float(R.valeur("suivi_blanc", "minutes_max", defaut=15))):
        return []
    deja = {r[0] for r in cnx.execute("SELECT strategie FROM suivi_blanc_tickets WHERE course_id=?", (c["id"],))}
    if set(SM.METHODES + [SM.PRONO]) <= deja:
        return []
    t = SM.tableau(cnx, R, cote_ref=False)
    g = SM.course_du_tableau(t, int(c["id"]))
    if not len(g) or g["cote"].isna().all():
        return []
    from quinte.rupture import ouverte
    ok = {r[0] for r in cnx.execute("SELECT num FROM partants WHERE course_id=? AND non_partant=0", (c["id"],))}
    if ok:
        g = g[g["num"].astype(int).isin(ok)]
    cl = SM.classements(g, R, SM.pronostics(cnx).get(int(c["id"])))
    cote = dict(zip(g["num"].astype(int), g["cote"]))
    faits = []
    for meth in SM.METHODES + [SM.PRONO]:
        if meth not in cl or meth in deja:
            continue
        nums = cl[meth][:10]      # 10 chevaux (3 bases + 6 associés a besoin de 9)
        cur = cnx.execute("INSERT OR IGNORE INTO suivi_blanc_tickets(course_id, strategie, chevaux, cotes, ouverte, "
                          "minutes_avant, pris_le) VALUES (?,?,?,?,?,?,?)",
                          (c["id"], meth, "-".join(map(str, nums)), "-".join(f"{cote.get(n, 0):g}" for n in nums),
                           int(ouverte(g)), round(reste, 1), maintenant.isoformat(timespec="seconds")))
        if cur.rowcount:
            faits.append(meth)
    cnx.commit()
    return faits


# Formules vues sur les captures de tickets gagnants (étude du 07/12/2026), suivies à blanc en plus des conseillés.
SUIVI_CAPTURES = {
    SM.NOM_AUDACIEUSE: [("Conseillé (captures) : 3 bases + 6 associés · audacieuse · Flexi 25 % (15 €)", 3, 6)],
    SM.NOM_ACTUELLE: [("Conseillé (captures) : 4 bases + tous les autres · actuelle · Flexi 25 %", 4, None)]}


def bilan_suivi(cnx: sqlite3.Connection, R: Regles) -> pd.DataFrame:
    """Ce qu'auraient rendu les tickets notés à blanc (unitaire 2 €, combinés 6/7/8 en Flexi 25 %)."""
    lignes = []
    for r in cnx.execute("SELECT s.*, c.date_course FROM suivi_blanc_tickets s JOIN courses c ON c.id=s.course_id "
                         "ORDER BY c.date_course").fetchall():
        rap = [dict(x) for x in cnx.execute("SELECT * FROM rapports WHERE course_id=? AND type_pari='SUPER_PICK5'",
                                            (r["course_id"],))]
        if not rap:
            continue
        np_ = [x[0] for x in cnx.execute("SELECT num FROM partants WHERE course_id=? AND non_partant=1", (r["course_id"],))]
        cl = [int(x) for x in str(r["chevaux"]).split("-") if x.strip().isdigit()]
        cotes = [float(x) if x else 999.0 for x in str(r["cotes"] or "").split("-")]
        g = pd.DataFrame({"num": cl, "cote": (cotes + [999.0] * len(cl))[:len(cl)]})
        if r["strategie"] == SM.NOM_AUDACIEUSE:
            for cle, lib, t0 in SM.tickets_conseilles(cl, g):
                for canal in ("pdv", "internet"):
                    if not any(x["canal"] == canal for x in rap):
                        continue
                    t = Ticket("SUPER_PICK5", t0.formule, t0.chevaux, bases=t0.bases, canal=canal, flexi=t0.flexi)
                    gain, libs = gain_ticket(t, rap, np_, R)
                    lignes.append({"date": r["date_course"], "methode": r["strategie"], "ticket": "Conseillé : " + lib,
                                   "canal": canal, "chevaux": ("bases " + "-".join(map(str, t.bases)) + " / " if t.bases
                                                               else "") + "-".join(map(str, t.chevaux)),
                                   "mise": t.cout(R), "gain": gain, "rang": "; ".join(dict.fromkeys(libs)),
                                   "cotes_notees": r["cotes"], "minutes_avant": r["minutes_avant"]})
        for lib, b, n_ass in SUIVI_CAPTURES.get(r["strategie"], []):
            if n_ass is None:     # champ total : tous les autres partants de la course
                tous = [x[0] for x in cnx.execute("SELECT num FROM partants WHERE course_id=? ORDER BY num",
                                                  (r["course_id"],))]
                bases, ass = cl[:b], [x for x in tous if x not in cl[:b]]
                formule = "champ_total"
            else:
                if len(cl) < b + n_ass:     # courses notées avant le 07/12/2026 : 8 chevaux seulement
                    continue
                bases, ass = cl[:b], SM.ordre_ecrit(cl[b:b + n_ass], g)
                formule = "champ_reduit"
            if len(bases) < b or len(ass) < 5 - b:
                continue
            for canal in ("pdv", "internet"):
                if not any(x["canal"] == canal for x in rap):
                    continue
                t = Ticket("SUPER_PICK5", formule, ass, bases=bases, canal=canal, flexi=25)
                gain, libs = gain_ticket(t, rap, np_, R)
                lignes.append({"date": r["date_course"], "methode": r["strategie"], "ticket": lib, "canal": canal,
                               "chevaux": f"{t.grille()} / " + ",".join(map(str, ass)), "mise": t.cout(R),
                               "gain": gain, "rang": "; ".join(dict.fromkeys(libs)), "cotes_notees": r["cotes"],
                               "minutes_avant": r["minutes_avant"]})
        for cle, lib, formule, n, fl in TICKETS_SUIVI:
            if len(cl) < n:
                continue
            nums = SM.ticket_methode(r["strategie"], cl, g, n)
            for canal in ("pdv", "internet"):
                if not any(x["canal"] == canal for x in rap):
                    continue
                t = Ticket("SUPER_PICK5", formule, nums, canal=canal, flexi=fl)
                gain, libs = gain_ticket(t, rap, np_, R)
                lignes.append({"date": r["date_course"], "methode": r["strategie"], "ticket": lib, "canal": canal,
                               "chevaux": "-".join(map(str, nums)), "mise": t.cout(R), "gain": gain,
                               "rang": "; ".join(dict.fromkeys(libs))})
    return pd.DataFrame(lignes)


def alertes(cnx: sqlite3.Connection, maintenant: datetime, R: Regles):
    c = MJ.course_du_jour(cnx, maintenant.date())
    if c is None:
        return []
    j = maintenant.date().isoformat()
    out = []
    dep = MJ.depart(c)
    avant = int(R.valeur("mise_a_jour", "agent_minutes_avant_depart", defaut=15))
    if dep and timedelta(0) < dep - maintenant <= timedelta(minutes=avant + 3):
        out.append((f"{j}-sp5-valider", f"Super Pick5 : départ à {dep:%Hh%M} ({c['hippodrome'] or ''}, "
                                        f"R{c['reunion']}C{c['course']}). C'est le moment de valider."))
    if c["arrivee"] and MJ.nb_rapports(cnx, c["id"]):
        out.append((f"{j}-sp5-resultats", "Arrivée du Super Pick5 : " + " - ".join(c["arrivee"].split("-")[:5])))
    return out


def agent_passage(maintenant: Optional[datetime] = None, notifier: bool = True) -> dict:
    """Un passage complet (appelé par le LaunchAgent du Quinté+, toutes les 5 minutes)."""
    R = charger_regles()
    maintenant = maintenant or datetime.now()
    cnx = connecter()
    try:
        res = mettre_a_jour(cnx, maintenant=maintenant, R=R)
        try:
            noter_suivi_blanc(cnx, maintenant, R)
        except Exception as e:          # le suivi ne doit jamais bloquer la mise à jour
            noter(cnx, "erreur", f"Super Pick5 suivi à blanc : {e}")
        if notifier:
            for _, texte in MJ.nouvelles_alertes(cnx, alertes(cnx, maintenant, R)):
                MJ.notifier(texte, "Super Pick5")
        cnx.commit()
        return res
    finally:
        cnx.close()


# --- dans l'appli : mise à jour en arrière-plan, jamais plus d'une fois toutes les 45 s -------------------------

_etat = {"thread": None}
_verrou = threading.Lock()


def _travail(R: Regles, chemin=None):
    cnx = connecter(chemin)
    maintenant = datetime.now()
    try:
        c = MJ.course_du_jour(cnx, maintenant.date())
        fini = c is not None and c["arrivee"] and MJ.nb_rapports(cnx, c["id"]) > 0
        r = mettre_a_jour(cnx, maintenant=maintenant, R=R, force=not fini)
        noter_suivi_blanc(cnx, maintenant, R)
        poser_parametre(cnx, "direct_erreur", r.get("erreur") or "")
    except Exception as e:
        poser_parametre(cnx, "direct_erreur", f"{type(e).__name__}: {e}"[:300])
    finally:
        poser_parametre(cnx, "direct_derniere_maj", datetime.now().isoformat(timespec="seconds"))
        cnx.commit()
        cnx.close()


def rafraichir(R: Optional[Regles] = None, attente: float = 4.0, chemin=None) -> dict:
    R = R or charger_regles()
    mini = float(R.valeur("direct", "intervalle_min_secondes", defaut=45))
    with _verrou:
        cnx = connecter(chemin)
        dm = parametre(cnx, "direct_derniere_maj")
        cnx.close()
        du = dm is None or (datetime.now() - datetime.fromisoformat(dm)).total_seconds() >= mini
        t = _etat["thread"]
        if du and not (t is not None and t.is_alive()):
            t = threading.Thread(target=_travail, args=(R, chemin), daemon=True, name="superpick5-direct")
            _etat["thread"] = t
            t.start()
    t = _etat["thread"]
    if t is not None and t.is_alive() and attente > 0:
        t.join(attente)
    cnx = connecter(chemin)
    out = {"maj": parametre(cnx, "direct_derniere_maj"), "erreur": parametre(cnx, "direct_erreur"),
           "en_cours": t is not None and t.is_alive()}
    cnx.close()
    return out
