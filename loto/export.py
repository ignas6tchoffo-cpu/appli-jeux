"""Exports Excel et CSV du Loto : analyse d'une grille (preuves), rétro-test, grilles générées, tableaux."""
from __future__ import annotations

from typing import Dict, List, Tuple

from eurodreams.export import vers_csv, vers_excel      # mêmes formats que pour les autres jeux  # noqa: F401

from .config import ReglesLoto, court
from .moteur import AnalyseLoto, LigneRetro

Feuille = Tuple[List[str], List[list]]


def _txt(nums) -> str:
    return " ".join(str(n) for n in nums)


def feuilles_analyse(a: AnalyseLoto, regles: ReglesLoto) -> Dict[str, Feuille]:
    entete = [["Grille", f"{_txt(a.numeros)} + Chance {a.chance}"],
              ["Tirage visé", f"{a.reference:%d/%m/%Y}"],
              ["Verdict", "Acceptée" if a.valide else "Rejetée", a.raison()],
              ["Tirages utilisés", a.nb_tirages,
               f"du {a.premier:%d/%m/%Y} au {a.dernier:%d/%m/%Y}" if a.premier and a.dernier else ""],
              ["Règles appliquées", " ; ".join(a.methode.resume(a.reference))],
              ["Fenêtre tronquée", "oui : résultat moins sûr" if a.tronquee else "non"],
              ["Tirages à exactement 3 éléments", a.nb_trois],
              ["Plus récent tirage à 3 éléments", f"{a.age_trois} jours" if a.age_trois >= 0 else "aucun"],
              ["Triplets déjà sortis", a.triplets], ["Cumul des paires", a.paires]]
    preuves = [[s.texte, len(s.dates), " ; ".join(f"{d:%d/%m/%Y}" for d in s.dates),
                " ; ".join("+".join(f) or "aucune" for f in s.fenetres), "accepté" if s.accepte else "rejet",
                s.explication] for s in a.sous_ensembles]
    lignes = []
    for k in range(6, -1, -1):
        for c in a.par_niveau[k]:
            lignes.append([k, court(*c.combo), c.date_tirage.strftime("%d/%m/%Y"), c.age, _txt(c.communs),
                           "oui" if c.chance_commune else "non", "+".join(c.fenetres)])
        lignes.append([k, "", f"TOTAL : {len(a.par_niveau[k])} tirage(s)", "", "", "", ""])
    b = a.bilan
    gains = [[regles.libelle_rang(k, c), v["fois"], v["tirages"]] for (k, c), v in
             sorted(b.par_combo().items(), key=lambda kv: (-kv[0][0], -kv[0][1]))]
    gains += [[], ["Mises", f"{b.nb_tirages} tirages × {b.prix:.2f} €", round(b.investi, 2)],
              ["Gains", "", round(b.gagne, 2)], ["Solde", "", round(b.solde, 2)]]
    return {"Résumé": (["Élément", "Valeur", "Détail"], entete),
            "Preuves (sous-ensembles de 4)": (["Sous-ensemble", "Sorties", "Dates", "Fenêtres", "Verdict",
                                               "Explication"], preuves),
            "Éléments communs": (["Éléments communs", "Combinaison", "Date", "Âge (jours)", "Numéros communs",
                                  "Chance commune", "Fenêtres"], lignes),
            "Gains sur l'historique": (["Rang", "Grilles gagnantes", "Tirages"], gains)}


def feuilles_retro(lignes_: List[LigneRetro], taux_hasard: float = None) -> Dict[str, Feuille]:
    rows = [[l.date_tirage.strftime("%d/%m/%Y"), _txt(l.numeros), l.chance, l.nb_avant,
             "accepté" if l.valide else "rejeté", l.max_communs, l.raison, l.nb_trois,
             "oui" if l.tronquee else ""] for l in lignes_]
    ok = sum(1 for l in lignes_ if l.valide)
    rows += [[], ["Résumé", f"{ok} tirage(s) accepté(s) sur {len(lignes_)}"]]
    if taux_hasard is not None:
        rows.append(["Grilles au hasard acceptées", f"{100 * taux_hasard:.1f} %"])
    return {"Rétro-test": (["Date", "Numéros", "Chance", "Tirages avant", "Verdict", "Max éléments communs",
                            "Raison", "Tirages à 3 éléments", "Fenêtre tronquée"], rows)}


def feuilles_grilles(grilles: List[dict]) -> Dict[str, Feuille]:
    rows = [[n, _txt(g["numeros"]), g["chance"], g["verdict"], g["triplets"], g["paires"], g["nb_trois"],
             g["sous_ensembles"]] for n, g in enumerate(grilles, 1)]
    return {"Grilles générées": (["N°", "Numéros", "Chance", "Verdict", "Triplets déjà sortis", "Cumul des paires",
                                  "Tirages à 3 éléments", "Sous-ensembles de 4 (dates, fenêtres)"], rows)}


def tableau(entetes: List[str], lignes: List[list], nom: str = "Tableau") -> Dict[str, Feuille]:
    return {nom: (entetes, lignes)}
