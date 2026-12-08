"""Mes grilles jouées EuroMillions, bilan et avertissements.
Le budget (par jour, par mois) est commun au Keno, à EuroDreams et à EuroMillions : il est lu et vérifié par
keno.suivi, qui compte aussi les grilles EuroMillions."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple

from keno import suivi as SK
from keno.config import Regles as ReglesKeno

from .config import ReglesEM
from .db import liste, texte
from .moteur import HistoriqueEM, charger_historique, gains_historiques

AIDE = SK.AIDE


def avertissements(regles: ReglesEM, nb_tirages: int) -> List[str]:
    c = regles.combinaisons()
    out = [
        "Les tirages sont indépendants : un filtre sur le passé décrit l'historique d'une grille, il ne change "
        f"pas ses chances futures. Toutes les grilles ont la même probabilité de gagner : 1 chance sur {c:,} "
        "pour le rang 1.".replace(",", " "),
        f"Avec {nb_tirages:,} tirages pour {c:,} combinaisons possibles (un tirage pour environ "
        f"{c // max(nb_tirages, 1):,} combinaisons), la rareté historique est un critère de sélection, pas un "
        "indice sur le prochain tirage.".replace(",", " "),
        "Une combinaison « populaire » a les mêmes chances de sortir, mais en cas de gain elle est partagée entre "
        "plus de gagnants, à tous les rangs, jackpot compris. L'indice de popularité est une estimation.",
        "Taux de retour aux joueurs : non affiché, car il n'a pas été trouvé dans le règlement en vigueur "
        "(l'application ne l'invente pas). Plafond du jackpot : à confirmer dans le règlement, non affiché.",
        "Fixez-vous un budget maximum par jour ou par mois (rubrique Mes grilles jouées) : il est commun au Keno, "
        "à EuroDreams, à EuroMillions et au Loto.",
    ]
    return out


@dataclass
class GrilleJoueeEM:
    id: int
    date_tirage: date
    numeros: List[int]
    etoiles: List[int]
    nb_grilles: int
    etoile_plus: bool
    mise: float
    resultat_connu: bool
    bons: Optional[int] = None
    bonnes_etoiles: Optional[int] = None
    combos: Dict[Tuple[int, int], int] = field(default_factory=dict)
    gain: float = 0.0
    gain_ep: float = 0.0
    note: Optional[str] = None

    @property
    def multiple(self) -> bool:
        return self.nb_grilles > 1

    @property
    def gain_total(self) -> float:
        return self.gain + self.gain_ep


def ajouter_grille(cnx: sqlite3.Connection, regles: ReglesEM, jour: date, numeros, etoiles,
                   etoile_plus: bool = False, note: Optional[str] = None) -> int:
    nums = sorted({int(n) for n in numeros})
    ets = sorted({int(e) for e in etoiles})
    if len(nums) != len(list(numeros)) or len(ets) != len(list(etoiles)):
        raise ValueError("Un numéro ou une étoile est en double")
    if any(not 1 <= n <= regles.numeros_total for n in nums) or any(not 1 <= e <= regles.etoiles_max for e in ets):
        raise ValueError("Numéro ou étoile hors limites")
    if not regles.est_jour_de_tirage(jour):
        raise ValueError("Les tirages EuroMillions ont lieu le mardi et le vendredi")
    prix = regles.prix(len(nums), len(ets), etoile_plus)      # vérifie aussi les grilles multiples autorisées
    with cnx:
        cur = cnx.execute("INSERT INTO em_grilles_jouees(date_tirage, numeros, etoiles, nb_grilles, etoile_plus, "
                          "mise, note) VALUES (?,?,?,?,?,?,?)",
                          (jour.isoformat(), texte(nums), texte(ets), regles.nb_grilles_simples(len(nums), len(ets)),
                           int(bool(etoile_plus)), prix, note))
    return int(cur.lastrowid)


def supprimer_grille(cnx: sqlite3.Connection, ident: int) -> None:
    with cnx:
        cnx.execute("DELETE FROM em_grilles_jouees WHERE id = ?", (ident,))


def grilles(cnx: sqlite3.Connection, regles: ReglesEM, h: HistoriqueEM,
            debut: Optional[date] = None, fin: Optional[date] = None) -> List[GrilleJoueeEM]:
    """Grilles jouées avec leur résultat, vérifié automatiquement dès que le tirage est en base (13 rangs + Étoile+)."""
    sql, args = "SELECT * FROM em_grilles_jouees WHERE 1=1", []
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
        g = GrilleJoueeEM(r["id"], d, liste(r["numeros"]), liste(r["etoiles"]), r["nb_grilles"],
                          bool(r["etoile_plus"]), r["mise"], d in index, note=r["note"])
        if g.resultat_connu:
            i = index[d]
            b = gains_historiques(h, g.numeros, g.etoiles, regles, g.etoile_plus, [i])
            g.bons = len(set(g.numeros) & set(h.numeros(i)))
            g.bonnes_etoiles = len(set(g.etoiles) & set(h.etoiles_de(i)))
            if b.lignes:
                g.combos, g.gain, g.gain_ep = b.lignes[0].combos, b.lignes[0].gain, b.lignes[0].gain_ep
        out.append(g)
    return out


def bilan(liste_: List[GrilleJoueeEM], par: Optional[str] = None) -> List[dict]:
    """Total investi, gagné et solde ; par=None (global), "mois" ou "jour"."""
    groupes: Dict[str, dict] = {}
    for g in liste_:
        cle = ("Total" if par is None else
               g.date_tirage.strftime("%Y-%m") if par == "mois" else g.date_tirage.isoformat())
        b = groupes.setdefault(cle, {"periode": cle, "grilles": 0, "investi": 0.0, "gagne": 0.0,
                                     "en_attente": 0, "investi_en_attente": 0.0})
        if g.resultat_connu:
            b["grilles"] += 1
            b["investi"] += g.mise
            b["gagne"] += g.gain_total
        else:
            b["en_attente"] += 1
            b["investi_en_attente"] += g.mise
    for b in groupes.values():
        b["solde"] = b["gagne"] - b["investi"]
    return sorted(groupes.values(), key=lambda b: b["periode"], reverse=True)


def bilan_rapide(cnx: sqlite3.Connection) -> List[dict]:
    """Bilan global EuroMillions, pour la ligne « EuroMillions » du bilan commun aux trois jeux."""
    from .config import charger_regles
    return bilan(grilles(cnx, charger_regles(), charger_historique(cnx)))


def bilan_tous_jeux(cnx: sqlite3.Connection, regles_keno: ReglesKeno) -> List[dict]:
    """Une ligne par jeu (colonne « jeu » : Keno, EuroDreams, EuroMillions) et une ligne de total."""
    from eurodreams import suivi as SED
    from eurodreams.config import charger_regles as regles_ed
    from eurodreams.db import SCHEMA as SCHEMA_ED
    from eurodreams.moteur import charger_historique as historique_ed
    cnx.executescript(SCHEMA_ED)       # tables EuroDreams créées si besoin (même base)
    return SED.bilan_tous_jeux(cnx, regles_keno, regles_ed(), historique_ed(cnx))


def alertes_budget(cnx: sqlite3.Connection, regles_keno: ReglesKeno, jour: date, cout_ajoute: float = 0.0) -> List[str]:
    return SK.alertes_budget(cnx, regles_keno, jour, cout_ajoute)
