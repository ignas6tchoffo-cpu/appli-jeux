"""Exports Excel et CSV EuroDreams (section 7) : analyse d'une grille, rétro-test, grilles générées."""
from __future__ import annotations

import csv
import io

from .moteur import AnalyseED, LigneRetro

Feuille = tuple[list[str], list[list]]     # (en-têtes, lignes)


def _txt(nums) -> str:
    return " ".join(str(n) for n in nums)


def feuilles_analyse(a: AnalyseED) -> dict[str, Feuille]:
    s = a.regles_rarete.seuils
    entete = [["Grille", f"{_txt(a.numeros)} + N°Dream {a.dream}"],
              ["Verdict", "Valide" if a.valide else "Rejetée", a.raison()],
              ["Tirages utilisés", a.nb_tirages,
               f"du {a.premier:%d/%m/%Y} au {a.dernier:%d/%m/%Y}" if a.premier else ""],
              ["Date de référence", f"{a.reference:%d/%m/%Y}"],
              ["Seuils", f"T4 = {s.t4} jours", f"T5 = {s.t5} jours"],
              ["Règles appliquées", " ; ".join(a.regles_rarete.resume())],
              ["Triplets déjà sortis", a.triplets], ["Cumul des paires", a.paires]]
    lignes = []
    for k in range(7, -1, -1):
        for c in a.par_niveau[k]:
            lignes.append([k, c.date_tirage.strftime("%d/%m/%Y"), c.age, _txt(c.communs),
                           "oui" if c.dream_identique else "non", "bloquant" if c.bloquant else "accepté"])
        lignes.append([k, f"TOTAL : {len(a.par_niveau[k])} tirage(s)", "", "", "", ""])
    b = a.bilan
    gains = [[f"Rang {r}", v["fois"], v["tirages"]] for r, v in b.par_rang().items()]
    gains += [[], ["Mises", f"{b.nb_tirages} tirages × {b.prix:.2f} €", round(b.investi, 2)],
              ["Gains", "", round(b.gagne, 2)], ["Solde", "", round(b.solde, 2)]]
    return {"Résumé": (["Élément", "Valeur", "Détail"], entete),
            "Bons éléments": (["Bons éléments", "Date", "Âge (jours)", "Bons numéros",
                                  "N°Dream identique", "Statut"], lignes),
            "Gains sur l'historique": (["Rang", "Grilles gagnantes", "Tirages"], gains)}


def feuilles_retro(lignes_: list[LigneRetro]) -> dict[str, Feuille]:
    rows = [[l.date_tirage.strftime("%d/%m/%Y"), _txt(l.numeros), l.dream, l.nb_avant, l.seuils.t4, l.seuils.t5,
             "valide" if l.valide else "rejeté", l.max_communs,
             " ; ".join(f"{d:%d/%m/%Y} ({k} él., {a} j)" for d, k, a in l.bloquants), l.nb_3] for l in lignes_]
    ok = sum(1 for l in lignes_ if l.valide)
    rows += [[], ["Résumé", f"{ok} tirage(s) valide(s) sur {len(lignes_)}"]]
    return {"Rétro-test": (["Date", "Numéros", "N°Dream", "Tirages avant", "T4", "T5", "Verdict",
                            "Max bons éléments", "Tirages bloquants", "Tirages à 3 bons éléments"], rows)}


def feuilles_grilles(grilles: list[dict]) -> dict[str, Feuille]:
    rows = [[n, _txt(g["numeros"]), g["dream"], g["verdict"], g["triplets"], g["paires"], g["popularite"],
             g["max_communs"], g["proche"]] for n, g in enumerate(grilles, 1)]
    return {"Grilles générées": (["N°", "Numéros", "N°Dream", "Verdict", "Triplets déjà sortis",
                                  "Cumul des paires", "Popularité estimée", "Max bons éléments",
                                  "Correspondances les plus proches"], rows)}


def tableau(entetes: list[str], lignes: list[list], nom: str = "Tableau") -> dict[str, Feuille]:
    return {nom: (entetes, lignes)}


def vers_csv(feuilles: dict[str, Feuille]) -> bytes:
    tampon = io.StringIO()
    w = csv.writer(tampon, delimiter=";")
    for n, (nom, (entetes, lignes)) in enumerate(feuilles.items()):
        if n:
            w.writerow([])
        w.writerow([nom])
        w.writerow(entetes)
        for l in lignes:
            w.writerow([str(x).replace(".", ",") if isinstance(x, float) else x for x in l])
    return tampon.getvalue().encode("utf-8-sig")


def vers_excel(feuilles: dict[str, Feuille]) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Font

    wb = Workbook()
    wb.remove(wb.active)
    for nom, (entetes, lignes) in feuilles.items():
        ws = wb.create_sheet(nom[:31])
        ws.append(entetes)
        for c in ws[1]:
            c.font = Font(bold=True)
        for l in lignes:
            ws.append(l)
            if l and isinstance(l[1] if len(l) > 1 else None, str) and str(l[1]).startswith("TOTAL"):
                for c in ws[ws.max_row]:
                    c.font = Font(bold=True)
        for i, _ in enumerate(entetes):
            ws.column_dimensions[chr(65 + i)].width = 22 if i else 16
    tampon = io.BytesIO()
    wb.save(tampon)
    return tampon.getvalue()
