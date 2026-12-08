"""Données « en direct » : mise à jour PMU à chaque ouverture de page ou clic (sans bloquer), prochaine course
Quinté+ (même un autre jour), et suivi « à blanc » du Simple gagnant 10-15 minutes avant le départ.

- rafraichir() : lance la mise à jour en arrière-plan si la dernière date de plus de 45 s, et attend au plus 4 s.
  Si le PMU est lent, la page s'affiche avec les dernières données (et leur heure) ; la mise à jour continue derrière.
- prochaine_course() : la course du jour si elle n'est pas encore partie, sinon la suivante (le programme des jours
  suivants est importé dès qu'il est publié par le PMU).
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import date, datetime, timedelta
from typing import Callable, List, Optional

from . import maj as MJ
from .api import ClientPMU, ErreurAPI
from .config import Regles, charger_regles
from .db import connecter, noter, parametre, poser_parametre
from .importeur import importer_jour

_etat = {"thread": None, "debut": 0.0}
_verrou = threading.Lock()


def client_direct(R: Regles) -> ClientPMU:
    c = ClientPMU(R)
    c.delai = float(R.valeur("direct", "delai_reponse", defaut=8))
    c.essais = int(R.valeur("direct", "essais", defaut=2))
    c.attente = 1.0
    return c


def derniere_maj(cnx: sqlite3.Connection) -> Optional[datetime]:
    x = parametre(cnx, "direct_derniere_maj")
    try:
        return datetime.fromisoformat(x) if x else None
    except ValueError:
        return None


# --- prochaine course --------------------------------------------------------------------------------------

def dates_publiees(cnx: sqlite3.Connection) -> List[date]:
    out = []
    for x in (parametre(cnx, "dates_programmes") or "").split(","):
        try:
            out.append(datetime.strptime(x.strip(), "%d%m%Y").date())
        except ValueError:
            pass
    return sorted(out)


def prochaine_course(cnx: sqlite3.Connection, maintenant: Optional[datetime] = None) -> Optional[sqlite3.Row]:
    """La course Quinté+ du jour si elle n'est pas encore partie, sinon la prochaine déjà en base."""
    maintenant = maintenant or datetime.now()
    for c in cnx.execute("SELECT * FROM courses WHERE date_course >= ? ORDER BY date_course, reunion, course",
                         (maintenant.date().isoformat(),)):
        dep = MJ.depart(c)
        if c["arrivee"]:
            continue
        if dep is None or dep > maintenant - timedelta(minutes=0):
            return c
    return None


def derniere_course_terminee(cnx: sqlite3.Connection) -> Optional[sqlite3.Row]:
    return cnx.execute("SELECT c.* FROM courses c WHERE c.arrivee IS NOT NULL AND c.arrivee != '' AND EXISTS "
                       "(SELECT 1 FROM rapports r WHERE r.course_id=c.id) ORDER BY date_course DESC LIMIT 1").fetchone()


def evenements(course) -> dict:
    try:
        return json.loads(course["evenements"]) if course is not None and course["evenements"] else {}
    except (ValueError, IndexError, KeyError):
        return {}


def cagnottes_quinte(course) -> dict:
    """{'pdv': €, 'internet': €, 'autres': [(pari, €, internet, garanti)]} pour la carte « Prochain Quinté+ »."""
    ev = evenements(course)
    autres = []
    for x in ev.get("cagnottes") or []:
        tp = str(x.get("typePari") or "")
        if tp in ("QUINTE_PLUS", "E_QUINTE_PLUS"):
            continue
        autres.append((tp, float(x.get("montant") or 0), bool(x.get("cagnotteInternet")),
                       str(x.get("typeCagnotte") or "") == "GARANTI"))
    return {"pdv": float(course["cagnotte_quinte"] or 0), "internet": float(course["cagnotte_quinte_internet"] or 0),
            "autres": autres, "evenement": ev.get("paris_evenement") or [], "special": bool(ev.get("pari_special"))}


def jour_special(course, R: Regles) -> Optional[str]:
    """Texte du bandeau « jour spécial » (grosse cagnotte sur le Quinté+), sinon None."""
    if course is None:
        return None
    cq = cagnottes_quinte(course)
    seuil = float(R.valeur("direct", "grosse_cagnotte_euros", defaut=100000))
    m = max(cq["pdv"], cq["internet"])
    if m >= seuil or cq["special"]:
        return (f"Cagnotte sur le Quinté+ : {m:,.0f} € en point de vente".replace(",", " ")
                + (f" et {cq['internet']:,.0f} € en ligne".replace(",", " ") if cq["internet"] else ""))
    return None


def _importer_prochaines(cnx, client, maintenant: datetime, R: Regles) -> None:
    """Importe (programme + partants) la prochaine date publiée si la course du jour est finie ou absente."""
    derniere = parametre(cnx, "direct_prochain_le")
    pas = timedelta(minutes=int(R.valeur("direct", "prochain_toutes_les_minutes", defaut=30)))
    if derniere and maintenant - datetime.fromisoformat(derniere) < pas:
        return
    jour = maintenant.date()
    for d in [x for x in dates_publiees(cnx) if x > jour][:1]:
        importer_jour(cnx, client, d, aujourd_hui=jour, pronostics=False)
    poser_parametre(cnx, "direct_prochain_le", maintenant.isoformat(timespec="seconds"))
    cnx.commit()


# --- suivi à blanc ------------------------------------------------------------------------------------------

def noter_suivi_blanc(cnx: sqlite3.Connection, maintenant: datetime, R: Regles,
                      predire: Optional[Callable[[int], object]] = None) -> List[str]:
    """10-15 min avant le départ (ou jusqu'à 5 min si raté) : note le Simple gagnant du n°1 de notre méthode et du
    favori de la cote, avec la cote du moment. Une seule fois par course et par stratégie."""
    c = MJ.course_du_jour(cnx, maintenant.date())
    dep = MJ.depart(c)
    if c is None or dep is None or c["arrivee"]:
        return []
    reste = (dep - maintenant).total_seconds() / 60
    mi = float(R.valeur("suivi_blanc", "minutes_min", defaut=10))
    ma = float(R.valeur("suivi_blanc", "minutes_max", defaut=15))
    tard = float(R.valeur("suivi_blanc", "minutes_tard", defaut=5))
    if not (tard <= reste <= ma):
        return []
    part = cnx.execute("SELECT num, cote_direct FROM partants WHERE course_id=? AND non_partant=0 AND cote_direct > 0 "
                       "ORDER BY cote_direct, num", (c["id"],)).fetchall()
    if not part:
        return []
    cotes = {int(r[0]): float(r[1]) for r in part}
    choix = {"Favori de la cote": int(part[0][0])}
    # méthode rupture : seulement les cotes du moment (pas besoin du modèle)
    faits_t = []
    try:
        import pandas as pd
        from . import rupture as RU
        g = pd.DataFrame({"num": list(cotes), "cote": list(cotes.values())})
        g["discipline"] = c["discipline"] if "discipline" in c.keys() else ""
        g["categorie"] = c["categorie"] if "categorie" in c.keys() else ""
        sr = RU.simple(g, R)
        if sr is not None:
            choix["Méthode rupture (rang 4)"] = sr
        cl = RU.classement(g, R)[:7]
        cur = cnx.execute("INSERT OR IGNORE INTO suivi_blanc_tickets(course_id, strategie, chevaux, cotes, ouverte, "
                          "minutes_avant, pris_le) VALUES (?,?,?,?,?,?,?)",
                          (c["id"], RU.NOM, "-".join(map(str, cl)), "-".join(f"{cotes[n]:g}" for n in cl),
                           int(RU.ouverte(g)), round(reste, 1), maintenant.isoformat(timespec="seconds")))
        if cur.rowcount:
            faits_t.append(RU.NOM + " (ticket)")
    except Exception as e:              # le suivi ne doit jamais bloquer la mise à jour
        noter(cnx, "erreur", f"suivi à blanc rupture : {e}")
    if predire is not None:
        g = None
        try:
            g = predire(c["id"])
            if g is not None and len(g):
                choix["Notre méthode n°1"] = int(g.sort_values("p_gagne", ascending=False)["num"].iloc[0])
                from .audacieuse import simple_sous_joue
                sj = simple_sous_joue(g, R)
                if sj is not None:
                    choix["Méthode audacieuse (sous-joué)"] = sj
        except Exception as e:          # le suivi ne doit jamais bloquer la mise à jour
            noter(cnx, "erreur", f"suivi à blanc : {e}")
        try:
            if g is not None and len(g):
                # méthode actuelle + 1 ou 2 délaissés : les 6 chevaux (combiné 6 et 1 base + 5)
                from . import delaisses as DL
                g2 = g[g["num"].astype(int).isin(set(cotes))]
                act = [int(x) for x in g2.sort_values("p_gagne", ascending=False)["num"]]
                dels = DL.delaisses(g2.assign(cote=g2["num"].astype(int).map(cotes)))
                for kd in (1, 2):
                    six = DL.ajouter(act, dels, 6, kd)
                    cur = cnx.execute("INSERT OR IGNORE INTO suivi_blanc_tickets(course_id, strategie, chevaux, cotes, "
                                      "ouverte, minutes_avant, pris_le) VALUES (?,?,?,?,?,?,?)",
                                      (c["id"], DL.nom(kd), "-".join(map(str, six)),
                                       "-".join(f"{cotes.get(n, 0):g}" for n in six), None, round(reste, 1),
                                       maintenant.isoformat(timespec="seconds")))
                    if cur.rowcount:
                        faits_t.append(DL.nom(kd) + " (ticket)")
        except Exception as e:          # le suivi ne doit jamais bloquer la mise à jour
            noter(cnx, "erreur", f"suivi à blanc délaissés : {e}")
    faits = []
    for strat, n in choix.items():
        cur = cnx.execute("INSERT OR IGNORE INTO suivi_blanc(course_id, strategie, num, cote, minutes_avant, pris_le) "
                          "VALUES (?,?,?,?,?,?)", (c["id"], strat, n, cotes.get(n), round(reste, 1),
                                                   maintenant.isoformat(timespec="seconds")))
        if cur.rowcount:
            faits.append(strat)
    cnx.commit()
    return faits + faits_t


def bilan_suivi_tickets(cnx: sqlite3.Connection, R: Regles):
    """Tickets de la méthode rupture notés ~15 min avant : ce qu'auraient rendu le combiné 6 et le combiné 7 en
    Flexi 25 % et l'unitaire 2 € (courses finies seulement). Une ligne par (course, ticket, canal)."""
    import pandas as pd
    from .tickets import Ticket, gain_ticket
    lignes = []
    for r in cnx.execute("SELECT s.*, c.date_course FROM suivi_blanc_tickets s JOIN courses c ON c.id=s.course_id "
                         "ORDER BY c.date_course").fetchall():
        rap = [dict(x) for x in cnx.execute("SELECT * FROM rapports WHERE course_id=? AND type_pari='QUINTE_PLUS'",
                                            (r["course_id"],))]
        if not rap:
            continue
        np_ = [x[0] for x in cnx.execute("SELECT num FROM partants WHERE course_id=? AND non_partant=1", (r["course_id"],))]
        fav = [x[0] for x in cnx.execute("SELECT num FROM partants WHERE course_id=? AND non_partant=0 "
                                         "ORDER BY cote_direct IS NULL, cote_direct, num", (r["course_id"],))]
        cl = [int(x) for x in str(r["chevaux"]).split("-") if x.strip().isdigit()]
        from .delaisses import est_delaisse
        types = ((("c6", "Combiné 6 Flexi 25 %", "combine", 6, 25), ("b1a5", "1 base + 5 Flexi 25 %", "champ_reduit", 6, 25))
                 if est_delaisse(r["strategie"]) else
                 (("c6", "Combiné 6 Flexi 25 %", "combine", 6, 25), ("c7", "Combiné 7 Flexi 25 %", "combine", 7, 25),
                  ("unitaire", "Unitaire 2 €", "unitaire", 5, 100)))
        for cle, lib, formule, n, fl in types:
            if len(cl) < n:
                continue
            for canal in ("pdv", "internet"):
                if not any(x["canal"] == canal for x in rap):
                    continue
                t = (Ticket("QUINTE_PLUS", "champ_reduit", cl[1:n], bases=cl[:1], canal=canal, flexi=fl)
                     if formule == "champ_reduit" else Ticket("QUINTE_PLUS", formule, cl[:n], canal=canal, flexi=fl))
                g, libs = gain_ticket(t, rap, np_, R, favoris=fav)
                lignes.append({"date": r["date_course"], "strategie": r["strategie"], "ticket": lib, "canal": canal,
                               "chevaux": "-".join(map(str, cl[:n])), "ouverte": bool(r["ouverte"] or 0),
                               "minutes_avant": r["minutes_avant"], "mise": t.cout(R), "gain": g,
                               "rang": "; ".join(libs)})
    return pd.DataFrame(lignes)


def bilan_suivi_blanc(cnx: sqlite3.Connection, R: Regles):
    """Une ligne par (stratégie, canal) : paris, misé, gagné, % rendu, % gagnants (seulement les courses finies)."""
    import pandas as pd
    from .tickets import Ticket, gain_ticket
    lignes = []
    for r in cnx.execute("SELECT s.*, c.date_course FROM suivi_blanc s JOIN courses c ON c.id=s.course_id "
                         "ORDER BY c.date_course").fetchall():
        rap = [dict(x) for x in cnx.execute("SELECT * FROM rapports WHERE course_id=? AND type_pari='SIMPLE_GAGNANT'",
                                            (r["course_id"],))]
        np_ = [x[0] for x in cnx.execute("SELECT num FROM partants WHERE course_id=? AND non_partant=1", (r["course_id"],))]
        for canal in ("pdv", "internet"):
            if not any(x["canal"] == canal for x in rap):
                continue
            t = Ticket("SIMPLE_GAGNANT", "unitaire", [int(r["num"])], canal=canal)
            g, _ = gain_ticket(t, rap, np_, R)
            lignes.append({"date": r["date_course"], "strategie": r["strategie"], "canal": canal, "num": r["num"],
                           "cote": r["cote"], "minutes_avant": r["minutes_avant"], "mise": t.cout(R), "gain": g})
    return pd.DataFrame(lignes)


# --- mise à jour en arrière-plan ---------------------------------------------------------------------------

def _travail(R: Regles, chemin=None, predire=None, rechauffer=None) -> None:
    cnx = connecter() if chemin is None else connecter(chemin)
    maintenant = datetime.now()
    try:
        client = client_direct(R)
        c = MJ.course_du_jour(cnx, maintenant.date())
        fini = c is not None and c["arrivee"] and MJ.nb_rapports(cnx, c["id"]) > 0
        # course du jour finie avec ses rapports : plus rien à télécharger pour elle (règles normales)
        res = MJ.mettre_a_jour(cnx, client=client, maintenant=maintenant, R=R, force=not fini)
        if res.get("nouveaux_np"):
            poser_parametre(cnx, "direct_nouveaux_np", json.dumps(res["nouveaux_np"], ensure_ascii=False))
        c = MJ.course_du_jour(cnx, maintenant.date())
        if c is None or c["arrivee"] or (MJ.depart(c) and MJ.depart(c) < maintenant):
            _importer_prochaines(cnx, client, maintenant, R)
        noter_suivi_blanc(cnx, maintenant, R, predire)
        poser_parametre(cnx, "direct_erreur", res.get("erreur") or "")
    except (ErreurAPI, OSError, sqlite3.Error) as e:
        poser_parametre(cnx, "direct_erreur", str(e)[:300])
    except Exception as e:                 # jamais d'erreur qui remonte dans un fil d'arrière-plan
        poser_parametre(cnx, "direct_erreur", f"{type(e).__name__}: {e}"[:300])
    finally:
        poser_parametre(cnx, "direct_derniere_maj", datetime.now().isoformat(timespec="seconds"))
        cnx.commit()
        cnx.close()
    if rechauffer is not None:
        try:
            rechauffer()
        except Exception:
            pass


def en_cours() -> bool:
    t = _etat["thread"]
    return t is not None and t.is_alive()


def rafraichir(R: Optional[Regles] = None, attente: Optional[float] = None, forcer: bool = False,
               predire=None, chemin=None, rechauffer=None) -> dict:
    """À appeler à chaque affichage d'une page Quinté+. Renvoie {'lance': bool, 'fini': bool, 'maj': datetime}."""
    R = R or charger_regles()
    attente = float(R.valeur("direct", "attente_max_secondes", defaut=4)) if attente is None else attente
    mini = float(R.valeur("direct", "intervalle_min_secondes", defaut=45))
    with _verrou:
        cnx = connecter() if chemin is None else connecter(chemin)
        dm = derniere_maj(cnx)
        cnx.close()
        du = forcer or dm is None or (datetime.now() - dm).total_seconds() >= mini
        lance = False
        if du and not en_cours():
            t = threading.Thread(target=_travail, args=(R, chemin, predire, rechauffer), daemon=True, name="quinte-direct")
            _etat.update(thread=t, debut=time.monotonic())
            t.start()
            lance = True
    t = _etat["thread"]
    if t is not None and t.is_alive() and attente > 0:
        fin = time.monotonic() + attente
        while t.is_alive() and time.monotonic() < fin:
            t.join(0.1)
            c2 = connecter() if chemin is None else connecter(chemin)
            dm2 = derniere_maj(c2)
            c2.close()
            if dm2 is not None and dm2 != dm:      # données PMU à jour : inutile d'attendre la préparation des calculs
                break
    cnx = connecter() if chemin is None else connecter(chemin)
    out = {"lance": lance, "fini": not en_cours(), "maj": derniere_maj(cnx), "erreur": parametre(cnx, "direct_erreur")}
    cnx.close()
    return out
