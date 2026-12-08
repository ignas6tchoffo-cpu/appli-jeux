"""Mes grilles jouées EuroDreams (6.6), bilan commun aux deux jeux et avertissements (section 9).
Le budget (par jour, par mois) est commun au Keno et à EuroDreams : il est lu et vérifié par keno.suivi."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date

from keno import suivi as SK
from keno.config import Regles as ReglesKeno

from .config import ReglesED
from .db import liste, texte
from .moteur import HistoriqueED, gains_historiques

AIDE = SK.AIDE


def avertissements(regles: ReglesED, nb_tirages: int, jour: date | None = None) -> list[str]:
    jour = jour or date.today()
    out = [
        "Les tirages sont indépendants : un filtre sur le passé décrit l'historique d'une grille, il ne change "
        "pas ses chances futures. Toutes les grilles ont la même probabilité de gagner : 1 chance sur "
        f"{regles.combinaisons:,} pour le rang le plus élevé.".replace(",", " "),
        f"Avec {nb_tirages} tirages seulement pour {regles.combinaisons:,} combinaisons possibles, la rareté "
        "historique est un critère de sélection, pas un indice sur le prochain tirage.".replace(",", " "),
        "Une combinaison « populaire » a les mêmes chances de sortir, mais en cas de gain elle est partagée entre "
        "plus de gagnants. L'indice de popularité est une estimation, jamais une certitude.",
    ]
    part = regles.part_mises_gagnants(jour)
    if part is None:
        out.append("Taux de retour aux joueurs : le règlement en vigueur depuis le 2 octobre 2025 n'a pas été "
                   "trouvé, le taux n'est donc pas affiché (règlement de 2023 : 52 % des mises reversés aux "
                   "gagnants).")
    else:
        out.append(f"D'après le règlement FDJ, {100 * part:.0f} % des mises sont reversés aux gagnants.")
    out.append("Fixez-vous un budget maximum par jour ou par mois (rubrique Mes grilles jouées) : "
               "il est commun au Keno, à EuroDreams, à EuroMillions et au Loto.")
    return out


@dataclass
class GrilleJoueeED:
    id: int
    date_tirage: date
    numeros: list[int]
    dreams: list[int]
    nb_grilles: int
    mise: float
    resultat_connu: bool
    bons: int | None = None
    dream_tire: int | None = None
    rangs: dict[int, int] = field(default_factory=dict)
    gain: float = 0.0
    rentes: list[tuple[int, float, int]] = field(default_factory=list)

    @property
    def multiple(self) -> bool:
        return self.nb_grilles > 1


def ajouter_grille(cnx: sqlite3.Connection, regles: ReglesED, jour: date, numeros, dreams,
                   note: str | None = None) -> int:
    nums = sorted({int(n) for n in numeros})
    drs = sorted({int(d) for d in dreams})
    if len(nums) != len(list(numeros)):
        raise ValueError("Un numéro est en double")
    if any(not 1 <= n <= regles.numeros_total for n in nums) or any(not 1 <= d <= regles.dreams_total for d in drs):
        raise ValueError("Numéro ou N°Dream hors limites")
    if not regles.est_jour_de_tirage(jour):
        raise ValueError("Les tirages EuroDreams ont lieu le lundi et le jeudi")
    prix = regles.prix(len(nums), len(drs))     # vérifie aussi les grilles multiples autorisées
    with cnx:
        cur = cnx.execute("INSERT INTO ed_grilles_jouees(date_tirage, numeros, dreams, nb_grilles, mise, note)"
                          " VALUES (?,?,?,?,?,?)",
                          (jour.isoformat(), texte(nums), texte(drs), regles.nb_grilles_simples(len(nums), len(drs)),
                           prix, note))
    return int(cur.lastrowid)


def supprimer_grille(cnx: sqlite3.Connection, ident: int) -> None:
    with cnx:
        cnx.execute("DELETE FROM ed_grilles_jouees WHERE id = ?", (ident,))


def grilles(cnx: sqlite3.Connection, regles: ReglesED, h: HistoriqueED,
            debut: date | None = None, fin: date | None = None) -> list[GrilleJoueeED]:
    """Grilles jouées avec leur résultat, vérifié automatiquement dès que le tirage est en base."""
    sql, args = "SELECT * FROM ed_grilles_jouees WHERE 1=1", []
    if debut:
        sql += " AND date_tirage >= ?"
        args.append(debut.isoformat())
    if fin:
        sql += " AND date_tirage <= ?"
        args.append(fin.isoformat())
    sql += " ORDER BY date_tirage DESC, id DESC"
    index = {d: i for i, d in enumerate(h.dates)}
    out = []
    for r in cnx.execute(sql, args):
        d = date.fromisoformat(r["date_tirage"])
        g = GrilleJoueeED(r["id"], d, liste(r["numeros"]), liste(r["dreams"]), r["nb_grilles"], r["mise"], d in index)
        if g.resultat_connu:
            i = index[d]
            b = gains_historiques(h, g.numeros, g.dreams, regles, [i])
            g.bons = len(set(g.numeros) & set(h.numeros(i)))
            g.dream_tire = int(h.dreams[i])
            if b.lignes:
                g.rangs, g.gain, g.rentes = b.lignes[0].rangs, b.lignes[0].gain, b.lignes[0].rentes
        out.append(g)
    return out


def bilan(liste_: list[GrilleJoueeED], par: str | None = None) -> list[dict]:
    """Total investi, gagné et solde ; par=None (global), "mois" ou "jour"."""
    groupes: dict[str, dict] = {}
    for g in liste_:
        cle = ("Total" if par is None else
               g.date_tirage.strftime("%Y-%m") if par == "mois" else g.date_tirage.isoformat())
        b = groupes.setdefault(cle, {"periode": cle, "grilles": 0, "investi": 0.0, "gagne": 0.0,
                                     "en_attente": 0, "investi_en_attente": 0.0})
        if g.resultat_connu:
            b["grilles"] += 1
            b["investi"] += g.mise
            b["gagne"] += g.gain
        else:
            b["en_attente"] += 1
            b["investi_en_attente"] += g.mise
    for b in groupes.values():
        b["solde"] = b["gagne"] - b["investi"]
    return sorted(groupes.values(), key=lambda b: b["periode"], reverse=True)


def bilan_tous_jeux(cnx: sqlite3.Connection, regles_keno: ReglesKeno, regles: ReglesED,
                    h: HistoriqueED) -> list[dict]:
    """Une ligne par jeu (colonne « jeu ») et une ligne de total."""
    k = SK.bilan(SK.grilles(cnx, regles_keno))
    e = bilan(grilles(cnx, regles, h))
    jeux = [("Keno", k), ("EuroDreams", e)]
    existe = cnx.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='em_grilles_jouees'").fetchone()
    if existe:      # rubrique EuroMillions installée : elle a sa ligne dans le bilan commun
        from euromillions import suivi as SEM
        jeux.append(("EuroMillions", SEM.bilan_rapide(cnx)))
    existe = cnx.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='loto_grilles_jouees'").fetchone()
    if existe:      # rubrique Loto installée : elle a sa ligne dans le bilan commun
        from loto import suivi as SLO
        jeux.append(("Loto", SLO.bilan_rapide(cnx)))
    lignes = []
    for nom, b in jeux:
        t = b[0] if b else {"grilles": 0, "investi": 0.0, "gagne": 0.0, "solde": 0.0, "en_attente": 0,
                            "investi_en_attente": 0.0}
        lignes.append({"jeu": nom, **{c: t[c] for c in ("grilles", "investi", "gagne", "solde", "en_attente",
                                                       "investi_en_attente")}})
    total = {"jeu": "Total"}
    for c in ("grilles", "investi", "gagne", "solde", "en_attente", "investi_en_attente"):
        total[c] = sum(l[c] for l in lignes)
    return lignes + [total]


def alertes_budget(cnx: sqlite3.Connection, regles_keno: ReglesKeno, jour: date, cout_ajoute: float = 0.0) -> list[str]:
    return SK.alertes_budget(cnx, regles_keno, jour, cout_ajoute)
