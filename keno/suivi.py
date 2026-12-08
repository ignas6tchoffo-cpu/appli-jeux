"""Mes grilles jouées, bilan, budget et avertissements (sections 4.6 et 7)."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date

from .config import Regles
from .db import masque, texte_numeros, valider_grille

AVERTISSEMENTS = [
    "Les tirages sont indépendants : un filtre sur le passé décrit l'historique d'une grille, "
    "il ne change pas ses chances futures.",
    "Toutes les grilles de 10 numéros ont la même probabilité de gagner le jackpot : 1 chance sur 4 446 435.",
    "D'après le tableau officiel FDJ, une grille de 10 numéros rend en moyenne 47,2 % des mises "
    "sans Multiplicateur et environ 57,9 % avec.",
    "Fixez-vous un budget maximum par jour ou par mois (rubrique Mes grilles).",
]
AIDE = "Besoin d'aide ? Joueurs Info Service : 09 74 75 13 13 (appel non surtaxé), joueurs-info-service.fr"


@dataclass
class GrilleJouee:
    id: int
    date_tirage: date
    numeros: list[int]
    mise: float
    option_multiplicateur: bool
    cout: float
    resultat_connu: bool
    bons: int | None = None
    trouves: list[int] | None = None
    multiplicateur: int | None = None
    gain: float = 0.0


def ajouter_grille(cnx: sqlite3.Connection, regles: Regles, jour: date, numeros, mise: float = 1.0,
                   option_multiplicateur: bool = True, note: str | None = None) -> int:
    nums = valider_grille(numeros, regles.numeros_total)
    regles.cout(mise, option_multiplicateur)  # vérifie la mise
    with cnx:
        cur = cnx.execute(
            "INSERT INTO grilles_jouees(date_tirage, numeros, masque, nb_numeros, mise, option_multiplicateur, note)"
            " VALUES (?,?,?,?,?,?,?)",
            (jour.isoformat(), texte_numeros(nums), masque(nums), len(nums), mise, int(option_multiplicateur), note))
    return int(cur.lastrowid)


def supprimer_grille(cnx: sqlite3.Connection, ident: int) -> None:
    with cnx:
        cnx.execute("DELETE FROM grilles_jouees WHERE id = ?", (ident,))


def grilles(cnx: sqlite3.Connection, regles: Regles, debut: date | None = None,
            fin: date | None = None) -> list[GrilleJouee]:
    """Grilles jouées avec leur résultat, calculé automatiquement dès que le tirage est en base."""
    sql = ("SELECT g.*, t.masque AS t_masque, t.multiplicateur AS t_mult FROM grilles_jouees g"
           " LEFT JOIN tirages t ON t.date_tirage = g.date_tirage WHERE 1=1")
    args: list = []
    if debut:
        sql += " AND g.date_tirage >= ?"
        args.append(debut.isoformat())
    if fin:
        sql += " AND g.date_tirage <= ?"
        args.append(fin.isoformat())
    sql += " ORDER BY g.date_tirage DESC, g.id DESC"
    resultat = []
    for r in cnx.execute(sql, args):
        nums = [int(x) for x in r["numeros"].split(",")]
        option = bool(r["option_multiplicateur"])
        g = GrilleJouee(r["id"], date.fromisoformat(r["date_tirage"]), nums, r["mise"], option,
                        regles.cout(r["mise"], option), r["t_masque"] is not None)
        if g.resultat_connu:
            commun = int(r["t_masque"]) & int(r["masque"])
            g.trouves = [n for n in nums if commun >> n & 1]
            g.bons = len(g.trouves)
            g.multiplicateur = int(r["t_mult"])
            g.gain = regles.gain(len(nums), g.bons, r["mise"], g.multiplicateur if option else None)
        resultat.append(g)
    return resultat


def bilan(liste: list[GrilleJouee], par: str | None = None) -> list[dict]:
    """Total investi, gagné et solde ; par=None (global), "mois" ou "jour".
    Les grilles dont le tirage n'a pas encore eu lieu sont comptées à part (en attente)."""
    groupes: dict[str, dict] = {}
    for g in liste:
        cle = ("Total" if par is None else
               g.date_tirage.strftime("%Y-%m") if par == "mois" else g.date_tirage.isoformat())
        b = groupes.setdefault(cle, {"periode": cle, "grilles": 0, "investi": 0.0, "gagne": 0.0,
                                     "en_attente": 0, "investi_en_attente": 0.0})
        if g.resultat_connu:
            b["grilles"] += 1
            b["investi"] += g.cout
            b["gagne"] += g.gain
        else:
            b["en_attente"] += 1
            b["investi_en_attente"] += g.cout
    for b in groupes.values():
        b["solde"] = b["gagne"] - b["investi"]
    return sorted(groupes.values(), key=lambda b: b["periode"], reverse=True)


# --- budget -------------------------------------------------------------------

def lire_budget(cnx: sqlite3.Connection, regles: Regles) -> dict[str, float | None]:
    """Budget fixé par l'utilisateur (dans l'application, sinon dans regles.yaml)."""
    defaut = regles.brut.get("budget") or {}
    resultat = {}
    for cle in ("max_par_jour", "max_par_mois"):
        r = cnx.execute("SELECT valeur FROM parametres WHERE cle = ?", (cle,)).fetchone()
        valeur = r[0] if r else defaut.get(cle)
        resultat[cle] = float(valeur) if valeur not in (None, "") else None
    return resultat


def fixer_budget(cnx: sqlite3.Connection, max_par_jour: float | None, max_par_mois: float | None) -> None:
    with cnx:
        for cle, v in (("max_par_jour", max_par_jour), ("max_par_mois", max_par_mois)):
            cnx.execute("INSERT INTO parametres(cle, valeur) VALUES (?, ?) "
                        "ON CONFLICT(cle) DO UPDATE SET valeur = excluded.valeur",
                        (cle, None if v in (None, 0) else str(v)))


def depense(cnx: sqlite3.Connection, regles: Regles, jour: date) -> dict[str, float]:
    """Montant engagé le jour du tirage et sur son mois, tous jeux confondus (Keno, EuroDreams, EuroMillions, Loto) :
    le budget est commun à tous les jeux."""
    liste = grilles(cnx, regles)
    resultat = {
        "jour": sum(g.cout for g in liste if g.date_tirage == jour),
        "mois": sum(g.cout for g in liste if (g.date_tirage.year, g.date_tirage.month) == (jour.year, jour.month)),
    }
    existe = cnx.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ed_grilles_jouees'").fetchone()
    if existe:
        j = cnx.execute("SELECT COALESCE(SUM(mise), 0) FROM ed_grilles_jouees WHERE date_tirage = ?",
                        (jour.isoformat(),)).fetchone()[0]
        m = cnx.execute("SELECT COALESCE(SUM(mise), 0) FROM ed_grilles_jouees WHERE substr(date_tirage, 1, 7) = ?",
                        (jour.strftime("%Y-%m"),)).fetchone()[0]
        resultat["jour"] += float(j)
        resultat["mois"] += float(m)
    existe = cnx.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='em_grilles_jouees'").fetchone()
    if existe:      # EuroMillions : même budget commun aux trois jeux
        j = cnx.execute("SELECT COALESCE(SUM(mise), 0) FROM em_grilles_jouees WHERE date_tirage = ?",
                        (jour.isoformat(),)).fetchone()[0]
        m = cnx.execute("SELECT COALESCE(SUM(mise), 0) FROM em_grilles_jouees WHERE substr(date_tirage, 1, 7) = ?",
                        (jour.strftime("%Y-%m"),)).fetchone()[0]
        resultat["jour"] += float(j)
        resultat["mois"] += float(m)
    existe = cnx.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='loto_grilles_jouees'").fetchone()
    if existe:      # Loto : même budget commun à tous les jeux
        j = cnx.execute("SELECT COALESCE(SUM(mise), 0) FROM loto_grilles_jouees WHERE date_tirage = ?",
                        (jour.isoformat(),)).fetchone()[0]
        m = cnx.execute("SELECT COALESCE(SUM(mise), 0) FROM loto_grilles_jouees WHERE substr(date_tirage, 1, 7) = ?",
                        (jour.strftime("%Y-%m"),)).fetchone()[0]
        resultat["jour"] += float(j)
        resultat["mois"] += float(m)
    return resultat


def alertes_budget(cnx: sqlite3.Connection, regles: Regles, jour: date, cout_ajoute: float = 0.0) -> list[str]:
    """Messages si le budget du jour ou du mois est atteint (en comptant une grille qu'on s'apprête à ajouter)."""
    b = lire_budget(cnx, regles)
    d = depense(cnx, regles, jour)
    messages = []
    if b["max_par_jour"] is not None and d["jour"] + cout_ajoute >= b["max_par_jour"]:
        messages.append(f"Budget du jour atteint : {d['jour'] + cout_ajoute:.2f} € pour un maximum de "
                        f"{b['max_par_jour']:.2f} € le {jour:%d/%m/%Y}.")
    if b["max_par_mois"] is not None and d["mois"] + cout_ajoute >= b["max_par_mois"]:
        messages.append(f"Budget du mois atteint : {d['mois'] + cout_ajoute:.2f} € pour un maximum de "
                        f"{b['max_par_mois']:.2f} € en {jour:%m/%Y}.")
    return messages
