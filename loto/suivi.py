"""Mes grilles jouées au Loto, bilan et avertissements.
Le budget (par jour, par mois) est commun au Keno, à EuroDreams, à EuroMillions et au Loto : il est lu et vérifié
par keno.suivi, qui compte aussi les grilles Loto."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple

from keno import suivi as SK
from keno.config import Regles as ReglesKeno

from .config import ReglesLoto
from .db import liste, texte
from .moteur import HistoriqueLoto, charger_historique, gains_historiques

AIDE = SK.AIDE


def avertissements(regles: ReglesLoto, nb_tirages: int) -> List[str]:
    c = regles.combinaisons()
    return [
        "Le Loto est un jeu de hasard. Chaque grille de 5 numéros + 1 Numéro Chance a exactement la même "
        f"probabilité de sortir : 1 sur {c:,} pour le rang 1.".replace(",", " "),
        "Les filtres de l'application écartent des grilles selon leur passé ; ils ne prédisent pas le prochain "
        "tirage et n'augmentent pas les chances de gagner. Ils servent à choisir une grille avec une méthode claire "
        "et vérifiable.",
        f"Avec {nb_tirages:,} tirages du format actuel pour {c:,} combinaisons possibles, la rareté historique est "
        "un critère de choix, pas un indice sur le prochain tirage.".replace(",", " "),
        f"Taux de retour aux joueurs : {regles.taux_retour():.2f} % (page historique FDJ). "
        "Plafond de la cagnotte et nombre maximum de grilles en ligne : à vérifier, non affichés.".replace(".", ",", 1),
        "Fixez-vous un budget maximum par jour ou par mois (rubrique Mes grilles jouées) : il est commun au Keno, "
        "à EuroDreams, à EuroMillions et au Loto.",
    ]


@dataclass
class GrilleJoueeLoto:
    id: int
    date_tirage: date
    numeros: List[int]
    chances: List[int]
    nb_grilles: int
    second: bool
    numero7: float
    mise: float
    origine: str
    resultat_connu: bool
    gain_manuel: Optional[float] = None
    bons: Optional[int] = None
    chance_trouvee: Optional[bool] = None
    bons_second: Optional[int] = None
    rang: Optional[int] = None
    combos: Dict[Tuple[int, int], int] = field(default_factory=dict)
    combos_second: Dict[int, int] = field(default_factory=dict)
    gain: float = 0.0
    gain_second: float = 0.0
    gain_reel: bool = True
    note: Optional[str] = None

    @property
    def multiple(self) -> bool:
        return self.nb_grilles > 1

    @property
    def gain_total(self) -> float:
        if self.gain_manuel is not None:
            return float(self.gain_manuel)
        return self.gain + self.gain_second

    @property
    def gain_disponible(self) -> bool:
        """Faux si un rang est gagné mais que le fichier FDJ n'a pas encore le montant (et rien de saisi à la main)."""
        return self.gain_manuel is not None or self.gain_reel


def ajouter_grille(cnx: sqlite3.Connection, regles: ReglesLoto, jour: date, numeros, chances,
                   second: bool = False, numero7: float = 0.0, origine: str = "saisie",
                   note: Optional[str] = None) -> int:
    nums = sorted({int(n) for n in numeros})
    chs = sorted({int(c) for c in (chances if isinstance(chances, (list, tuple, set)) else [chances])})
    if len(nums) != len(list(numeros)):
        raise ValueError("Un numéro est en double")
    if any(not 1 <= n <= regles.numeros_total for n in nums) or any(not 1 <= c <= regles.chance_total for c in chs):
        raise ValueError("Numéro ou Numéro Chance hors limites")
    if not regles.est_jour_de_tirage(jour):
        raise ValueError("Les tirages du Loto ont lieu le lundi, le mercredi et le samedi")
    if float(numero7 or 0) not in [0.0] + regles.prix_numero7:
        raise ValueError("Numéro7 : 0, " + " ou ".join(f"{x:g} €" for x in regles.prix_numero7))
    prix = regles.prix(len(nums), len(chs), second, numero7)       # vérifie aussi la grille multiple
    with cnx:
        cur = cnx.execute(
            "INSERT INTO loto_grilles_jouees(date_tirage, numeros, chances, nb_grilles, second, numero7, mise, "
            "origine, note) VALUES (?,?,?,?,?,?,?,?,?)",
            (jour.isoformat(), texte(nums), texte(chs), regles.nb_grilles_simples(len(nums), len(chs)),
             int(bool(second)), float(numero7 or 0), prix, origine, note))
    return int(cur.lastrowid)


def supprimer_grille(cnx: sqlite3.Connection, ident: int) -> None:
    with cnx:
        cnx.execute("DELETE FROM loto_grilles_jouees WHERE id = ?", (ident,))


def saisir_gain(cnx: sqlite3.Connection, ident: int, montant: Optional[float]) -> None:
    """Gain saisi à la main (None pour revenir au gain calculé depuis le fichier FDJ)."""
    with cnx:
        cnx.execute("UPDATE loto_grilles_jouees SET gain_manuel = ? WHERE id = ?",
                    (None if montant is None else float(montant), ident))


def grilles(cnx: sqlite3.Connection, regles: ReglesLoto, h: HistoriqueLoto,
            debut: Optional[date] = None, fin: Optional[date] = None) -> List[GrilleJoueeLoto]:
    """Grilles jouées avec leur résultat, vérifié dès que le tirage (normal) est en base : rang du tirage principal
    (table des rangs de config/loto.yaml) et 2nd tirage contrôlé à part sur 5 numéros."""
    sql, args = "SELECT * FROM loto_grilles_jouees WHERE 1=1", []
    if debut:
        sql += " AND date_tirage >= ?"
        args.append(debut.isoformat())
    if fin:
        sql += " AND date_tirage <= ?"
        args.append(fin.isoformat())
    sql += " ORDER BY date_tirage DESC, id DESC"
    index = {d: i for i, d in enumerate(h.dates) if h.types[i] == "normal"}
    out = []
    for r in cnx.execute(sql, args):
        d = date.fromisoformat(r["date_tirage"])
        g = GrilleJoueeLoto(r["id"], d, liste(r["numeros"]), liste(r["chances"]), r["nb_grilles"], bool(r["second"]),
                            float(r["numero7"] or 0), r["mise"], r["origine"], d in index, r["gain_manuel"],
                            note=r["note"])
        if g.resultat_connu:
            i = index[d]
            b = gains_historiques(h, g.numeros, g.chances, regles, g.second, [i])
            g.bons = len(set(g.numeros) & set(h.numeros(i)))
            g.chance_trouvee = h.chance(i) in g.chances
            if h.second[i].any():
                g.bons_second = len(set(g.numeros) & set(h.second_de(i)))
            if not g.multiple:
                g.rang = regles.rang(g.bons, int(g.chance_trouvee), d)
            if b.lignes:
                l = b.lignes[0]
                g.combos, g.gain, g.gain_second, g.combos_second, g.gain_reel = (l.combos, l.gain, l.gain_second,
                                                                                l.combos_second, l.reel)
        out.append(g)
    return out


def bilan(liste_: List[GrilleJoueeLoto], par: Optional[str] = None) -> List[dict]:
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
    """Bilan global du Loto, pour la ligne « Loto » du bilan commun à tous les jeux."""
    from .config import charger_regles
    R = charger_regles()
    return bilan(grilles(cnx, R, charger_historique(cnx, R)))


def bilan_tous_jeux(cnx: sqlite3.Connection, regles_keno: ReglesKeno) -> List[dict]:
    """Une ligne par jeu (Keno, EuroDreams, EuroMillions, Loto) et une ligne de total."""
    from eurodreams import suivi as SED
    from eurodreams.config import charger_regles as regles_ed
    from eurodreams.db import SCHEMA as SCHEMA_ED
    from eurodreams.moteur import charger_historique as historique_ed
    cnx.executescript(SCHEMA_ED)
    return SED.bilan_tous_jeux(cnx, regles_keno, regles_ed(), historique_ed(cnx))


def alertes_budget(cnx: sqlite3.Connection, regles_keno: ReglesKeno, jour: date, cout_ajoute: float = 0.0) -> List[str]:
    return SK.alertes_budget(cnx, regles_keno, jour, cout_ajoute)
