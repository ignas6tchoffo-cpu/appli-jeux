"""Exports Excel et CSV EuroMillions : analyse d'une grille, rétro-test, grilles générées, tableaux."""
from __future__ import annotations

from typing import Dict, List, Tuple

from eurodreams.export import vers_csv, vers_excel      # mêmes formats que pour EuroDreams  # noqa: F401

from .config import ReglesEM
from .moteur import AnalyseEM, LigneRetro

Feuille = Tuple[List[str], List[list]]


def _txt(nums) -> str:
    return " ".join(str(n) for n in nums)


def feuilles_analyse(a: AnalyseEM, regles: ReglesEM) -> Dict[str, Feuille]:
    s = a.regles_rarete.seuils
    entete = [["Grille", f"{_txt(a.numeros)} + étoiles {_txt(a.etoiles)}"],
              ["Verdict", "Valide" if a.valide else "Rejetée", a.raison()],
              ["Tirages utilisés", a.nb_tirages,
               f"du {a.premier:%d/%m/%Y} au {a.dernier:%d/%m/%Y}" if a.premier else ""],
              ["Date de référence", f"{a.reference:%d/%m/%Y}"],
              ["Seuils", f"T4 = {s.t4} jours", f"T5 = {s.t5} jours"],
              ["Règles appliquées", " ; ".join(a.regles_rarete.resume())],
              ["Triplets déjà sortis", a.triplets], ["Cumul des paires", a.paires],
              ["Paire d'étoiles déjà sortie", a.paire_etoiles]]
    lignes = []
    for k in range(7, -1, -1):
        for c in a.par_niveau[k]:
            lignes.append([k, c.date_tirage.strftime("%d/%m/%Y"), c.age, _txt(c.communs), _txt(c.etoiles_communes),
                           "bloquant" if c.bloquant else "accepté"])
        lignes.append([k, f"TOTAL : {len(a.par_niveau[k])} tirage(s)", "", "", "", ""])
    b = a.bilan
    gains = [[regles.libelle_rang(k, s_), v["fois"], v["tirages"]] for (k, s_), v in
             sorted(b.par_combo().items(), key=lambda kv: (-kv[0][0], -kv[0][1]))]
    gains += [[], ["Mises", f"{b.nb_tirages} tirages × {b.prix:.2f} €", round(b.investi, 2)],
              ["Gains EuroMillions", "", round(b.gagne_em, 2)]]
    if b.etoile_plus:
        gains.append(["Gains Étoile+", "", round(b.gagne_ep, 2)])
    gains.append(["Solde", "", round(b.solde, 2)])
    return {"Résumé": (["Élément", "Valeur", "Détail"], entete),
            "Bons éléments": (["Bons éléments", "Date", "Âge (jours)", "Numéros communs", "Étoiles communes",
                                  "Statut"], lignes),
            "Gains sur l'historique": (["Rang", "Grilles gagnantes", "Tirages"], gains)}


def feuilles_retro(lignes_: List[LigneRetro], hasard: Dict = None) -> Dict[str, Feuille]:
    hasard = hasard or {}
    rows = [[l.date_tirage.strftime("%d/%m/%Y"), _txt(l.numeros), _txt(l.etoiles), l.nb_avant, l.seuils.t4,
             l.seuils.t5, "valide" if l.valide else "rejeté", l.max_communs,
             " ; ".join(f"{d:%d/%m/%Y} ({k} él., {a} j)" for d, k, a in l.bloquants), l.nb_3,
             (f"{100 * hasard[l.date_tirage]:.1f} %" if l.date_tirage in hasard else "")] for l in lignes_]
    ok = sum(1 for l in lignes_ if l.valide)
    rows += [[], ["Résumé", f"{ok} tirage(s) valide(s) sur {len(lignes_)}"]]
    return {"Rétro-test": (["Date", "Numéros", "Étoiles", "Tirages avant", "T4", "T5", "Verdict",
                            "Max bons éléments", "Tirages bloquants", "Tirages à 3 bons éléments",
                            "Grilles au hasard valides"], rows)}


def feuilles_grilles(grilles: List[dict]) -> Dict[str, Feuille]:
    rows = [[n, _txt(g["numeros"]), _txt(g["etoiles"]), g["verdict"], g["triplets"], g["paires"],
             g["paire_etoiles"], g["popularite"], g["max_communs"], g["proche"]] for n, g in enumerate(grilles, 1)]
    return {"Grilles générées": (["N°", "Numéros", "Étoiles", "Verdict", "Triplets déjà sortis", "Cumul des paires",
                                  "Paire d'étoiles déjà sortie", "Popularité estimée", "Max bons éléments",
                                  "Correspondances les plus proches"], rows)}


def tableau(entetes: List[str], lignes: List[list], nom: str = "Tableau") -> Dict[str, Feuille]:
    return {nom: (entetes, lignes)}
