"""Export des résultats en CSV ou Excel (section 5 du cahier des charges)."""
from __future__ import annotations

import csv
import io

from .moteur import AnalyseGrille

COLONNES = ["Bons numéros", "Date", "Numéros trouvés", "Multiplicateur",
            "Gain sans multiplicateur (€)", "Gain avec multiplicateur (€)"]


def lignes_analyse(a: AnalyseGrille) -> list[list]:
    """Un bloc par nombre de bons numéros (10 à 0), chacun suivi de sa ligne de total, puis le bilan."""
    lignes = []
    for k in sorted(a.par_bons, reverse=True):
        for l in a.par_bons[k]:
            lignes.append([k, l.date_tirage.strftime("%d/%m/%Y"), " ".join(map(str, l.trouves)),
                           f"x{l.multiplicateur}", l.gain_sans, l.gain_avec])
        lignes.append([k, f"TOTAL {k} bons numéros : {a.nombre(k)} tirage(s)", "", "",
                       a.total_sans(k), a.total_avec(k)])
    lignes.append([])
    lignes.append(["Bilan", f"{a.nb_tirages} tirages", "", "", "Sans multiplicateur", "Avec multiplicateur"])
    lignes.append(["", "Montant investi", "", "", a.investi_sans, a.investi_avec])
    lignes.append(["", "Montant gagné", "", "", a.total_sans(), a.total_avec()])
    lignes.append(["", "Solde", "", "", a.solde_sans, a.solde_avec])
    return lignes


def entete(a: AnalyseGrille) -> list[str]:
    return [f"Grille : {' '.join(map(str, a.numeros))} — mise {a.mise:g} €"]


def vers_csv(a: AnalyseGrille) -> bytes:
    tampon = io.StringIO()
    w = csv.writer(tampon, delimiter=";")
    w.writerow(entete(a))
    w.writerow(COLONNES)
    for l in lignes_analyse(a):
        w.writerow([str(x).replace(".", ",") if isinstance(x, float) else x for x in l])
    return tampon.getvalue().encode("utf-8-sig")  # lisible directement par Excel


def vers_excel(a: AnalyseGrille) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Font

    wb = Workbook()
    ws = wb.active
    ws.title = "Analyse"
    ws.append(entete(a))
    ws["A1"].font = Font(bold=True)
    ws.append(COLONNES)
    for c in ws[2]:
        c.font = Font(bold=True)
    for l in lignes_analyse(a):
        ws.append(l)
        if l and isinstance(l[1], str) and (l[1].startswith("TOTAL") or l[0] == "Bilan"):
            for c in ws[ws.max_row]:
                c.font = Font(bold=True)
    for col, largeur in zip("ABCDEF", (13, 34, 32, 15, 28, 28)):
        ws.column_dimensions[col].width = largeur
    tampon = io.BytesIO()
    wb.save(tampon)
    return tampon.getvalue()
