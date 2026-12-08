"""Mes tickets : enregistrement et vérification automatique avec les rapports du bon canal."""
from __future__ import annotations

import re
import sqlite3
from typing import List, Optional

from .config import Regles
from .numero_max import coefs
from .tickets import FORMULES, Ticket, gain_ticket


def lire_nums(texte: str) -> List[int]:
    """« 4-12, 6 11 » -> [4, 12, 6, 11] (ordre gardé, sans doublon)."""
    out = []
    for x in re.findall(r"\d+", texte or ""):
        n = int(x)
        if n not in out:
            out.append(n)
    return out


def enregistrer(cnx: sqlite3.Connection, date_course: str, reunion, course, t: Ticket, R: Regles,
                note: Optional[str] = None, methode: Optional[str] = None) -> int:
    if t.nb_combinaisons() == 0:
        raise ValueError("ticket incomplet")
    if t.max_num is not None and not (1 <= int(t.max_num) <= int(R.valeur("option_max", "numeros", defaut=30))):
        raise ValueError("le numéro Max doit être entre 1 et 30")
    cur = cnx.execute("INSERT INTO tickets(date_course, reunion, course, canal, pari, formule, bases, chevaux, "
                      "taille_multi, flexi, nb_combinaisons, cout, note, max_num, methode, multiple, places, complement) "
                      "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (date_course, reunion, course, t.canal, t.pari, t.formule, ",".join(map(str, t.bases)),
                       ",".join(map(str, t.chevaux)), t.taille_multi, t.flexi, t.nb_combinaisons(), t.cout(R), note,
                       t.max_num if t.avec_max() else None, methode, max(int(t.multiple or 1), 1),
                       ",".join(map(str, t.places)) if t.places else None, t.complement))
    cnx.commit()
    return cur.lastrowid


def changer_methode(cnx: sqlite3.Connection, ticket_id: int, methode: Optional[str]) -> None:
    """Corrige la méthode d'un ticket déjà enregistré (None = « autre »)."""
    cnx.execute("UPDATE tickets SET methode=? WHERE id=?", (methode, int(ticket_id)))
    cnx.commit()


def methode_depuis_note(note: Optional[str]) -> str:
    """Tickets enregistrés avant l'ajout de la colonne « methode » : on la retrouve dans la note du générateur."""
    n = str(note or "")
    if "rupture" in n.lower():
        return "Méthode rupture"
    if "audacieuse" in n.lower():
        return "Méthode audacieuse"
    if "Notre méthode" in n or "Méthode actuelle" in n:
        return "Méthode actuelle"
    return "Autre (favoris, pronostic, à la main)"


def ticket_depuis(r) -> Ticket:
    mx = r["max_num"] if "max_num" in r.keys() else None
    mu = (r["multiple"] if "multiple" in r.keys() else None) or 1
    pl = lire_nums(r["places"]) if "places" in r.keys() and r["places"] else []
    cp = r["complement"] if "complement" in r.keys() else None
    return Ticket(r["pari"], r["formule"], lire_nums(r["chevaux"]), bases=lire_nums(r["bases"]), canal=r["canal"],
                  flexi=int(r["flexi"] or 100), taille_multi=r["taille_multi"], max_num=mx, multiple=int(mu),
                  places=pl, complement=int(cp) if cp is not None else None)


def tickets(cnx: sqlite3.Connection, R: Regles) -> List[dict]:
    """Tous les tickets, du plus récent au plus ancien, avec gain (si les rapports sont connus)."""
    out = []
    for r in cnx.execute("SELECT * FROM tickets ORDER BY date_course DESC, id DESC").fetchall():
        t = ticket_depuis(r)
        c = cnx.execute("SELECT id, arrivee, option_max, hippodrome, reunion, course FROM courses WHERE date_course=? "
                        "AND (? IS NULL OR reunion=?) "
                        "AND (? IS NULL OR course=?) ORDER BY reunion LIMIT 1",
                        (r["date_course"], r["reunion"], r["reunion"], r["course"], r["course"])).fetchone()
        connu, gain, libs, sans_max = False, 0.0, [], 0.0
        tirage = coefs(c["option_max"]) if c is not None else {}
        if c is not None:
            rap = [dict(x) for x in cnx.execute("SELECT * FROM rapports WHERE course_id=?", (c["id"],))]
            if any(x["canal"] == t.canal and x["type_pari"] == t.pari for x in rap):
                np_ = [x[0] for x in cnx.execute("SELECT num FROM partants WHERE course_id=? AND non_partant=1", (c["id"],))]
                fav = [x[0] for x in cnx.execute("SELECT num FROM partants WHERE course_id=? AND non_partant=0 "
                                                 "ORDER BY cote_direct IS NULL, cote_direct, num", (c["id"],))]
                gain, libs = gain_ticket(t, rap, np_, R, favoris=fav, tirage_max=tirage)
                sans_max = gain_ticket(t, rap, np_, R, favoris=fav)[0] if t.avec_max() else gain
                connu = True
        resume = f"{R.nom_pari(t.pari)} {FORMULES.get(t.formule, t.formule).lower()}"
        if t.pari == "MULTI":
            resume = f"Multi en {t.taille_multi or len(t.chevaux) + len(t.bases)}"
        if t.formule == "unitaire":
            # un unitaire = les chevaux dans l'ordre écrit (même s'ils ont été tapés en « bases + associés »)
            resume += f" · {'-'.join(map(str, list(dict.fromkeys(t.bases + t.chevaux))))}"
        elif t.bases and t.pari == "SUPER_PICK5" and t.formule in ("champ_reduit", "champ_total"):
            resume += f" · {t.grille()} / {','.join(map(str, t.chevaux))}"
        elif t.bases:
            resume += f" · base(s) {'-'.join(map(str, t.bases))} + {'-'.join(map(str, t.chevaux))}"
        else:
            resume += f" · {'-'.join(map(str, t.chevaux))}"
        if t.complement is not None:
            resume += f" · complément {t.complement}"
        if t.flexi != 100:
            resume += f" · Flexi {t.flexi} %"
        if (t.multiple or 1) > 1:
            resume += f" · {t.multiple} mises"
        info_max = ""
        if t.avec_max():
            co = tirage.get(int(t.max_num)) if tirage else None
            info_max = (f"Max n°{t.max_num}" + (f" : tiré × {co:g}" if co else " : pas tiré" if tirage else "")
                        ).replace(".", ",")
            resume += f" · {info_max}"
        course = ""
        if c is not None:
            course = f"R{c['reunion']}C{c['course']} {c['hippodrome'] or ''}".strip()
        elif r["reunion"]:
            course = f"R{r['reunion']}C{r['course']}"
        out.append({"id": r["id"], "date": r["date_course"], "canal": t.canal, "pari": t.pari, "resume": resume,
                    "course": course, "max_num": t.max_num if t.avec_max() else None, "info_max": info_max,
                    "cout_max": t.cout_max(R) if t.avec_max() else 0.0, "gain_max": round(float(gain) - float(sans_max), 2),
                    "nb_combinaisons": r["nb_combinaisons"], "cout": float(r["cout"]), "gain": float(gain),
                    "connu": connu, "libelles": libs, "note": r["note"],
                    "methode": (r["methode"] if "methode" in r.keys() else None) or methode_depuis_note(r["note"])})
    return out
