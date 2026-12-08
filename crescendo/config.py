"""Règles du Crescendo FDJ (vérifiées sur fdj.fr le 05/12/2026).

10 numéros à cocher parmi 25, 10 numéros tirés. Une lettre (S, A, M, E, D, I) est donnée au hasard à chaque prise
de jeu (le joueur ne la choisit pas). 1 € par grille et par tirage. 7 tirages chaque samedi, de 13h à 19h.
Lots fixes, doublés avec la bonne lettre. Jackpot (10 bons) : 100 000 € à 13h, +100 000 € à chaque tirage sans
gagnant, au plus 700 000 € à 19h ; s'il n'est pas gagné à 19h, il est partagé entre les gagnants des rangs 2 à 10.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from math import comb
from typing import Dict, List, Optional, Tuple

NB_NUMEROS = 25
TAILLE = 10
NB_COMBINAISONS = comb(NB_NUMEROS, TAILLE)      # 3 268 760
LETTRES = ("S", "A", "M", "E", "D", "I")
HEURES = (13, 14, 15, 16, 17, 18, 19)
PRIX = 1.0
DEBUT = date(2025, 11, 8)                        # premier tirage
JACKPOT_DEPART = 100_000
JACKPOT_PAS = 100_000
JACKPOT_MAX = 700_000
TRJ_ANNONCE = 0.675
COUPURE_DEBUT = time(19, 0)                     # prises de jeu suspendues de 19h00 à 19h05
COUPURE_FIN = time(19, 5)

URL_HISTORIQUE = ("https://www.sto.api.fdj.fr/anonymous/service-draw-info/v3/documentations/"
                  "1a2b3c4d-9876-4562-b3fc-2c963f66afa7")
PAGE_HISTORIQUE = "https://www.fdj.fr/jeux-de-tirage/crescendo/historique"
PAGE_RESULTATS = "https://www.fdj.fr/jeux-de-tirage/crescendo/resultats"
PAGE_REGLES = "https://www.fdj.fr/jeux-de-tirage/crescendo/comment-jouer"

# rang -> (bons numéros, avec lettre, lot fixe en €) ; rang 1 = jackpot (montant variable, partagé)
RANGS: Dict[int, Tuple[str, bool, float]] = {
    1: ("10", False, 0.0),
    2: ("9", True, 1000.0),
    3: ("9", False, 500.0),
    4: ("8", True, 100.0),
    5: ("8", False, 50.0),
    6: ("7", True, 14.0),
    7: ("7", False, 7.0),
    8: ("6", True, 2.0),
    9: ("6", False, 1.0),
    10: ("0 à 5", True, 1.0),
}


def nom_rang(r: int) -> str:
    b, l, _ = RANGS[r]
    if r == 1:
        return "10 bons (jackpot)"
    return f"{b} bons" + (" + lettre" if l else "")


def rang(bons: int, lettre_ok: bool) -> Optional[int]:
    """Rang obtenu (1 à 10) ou None si perdu. Les rangs ne se cumulent pas."""
    if bons == 10:
        return 1
    if bons == 9:
        return 2 if lettre_ok else 3
    if bons == 8:
        return 4 if lettre_ok else 5
    if bons == 7:
        return 6 if lettre_ok else 7
    if bons == 6:
        return 8 if lettre_ok else 9
    return 10 if lettre_ok else None


def lot_fixe(bons: int, lettre_ok: bool) -> float:
    r = rang(bons, lettre_ok)
    return RANGS[r][2] if r else 0.0


def proba_bons(k: int) -> float:
    """Probabilité qu'une grille ait exactement k bons numéros sur un tirage."""
    return comb(TAILLE, k) * comb(NB_NUMEROS - TAILLE, TAILLE - k) / NB_COMBINAISONS


def jackpot_du_tirage(heure: int, gagne_avant: List[bool]) -> int:
    """Montant du jackpot d'un tirage, d'après les tirages précédents du même samedi (gagne_avant : un booléen par
    tirage déjà passé, dans l'ordre 13h, 14h...)."""
    j = JACKPOT_DEPART
    for g in gagne_avant:
        j = JACKPOT_DEPART if g else min(j + JACKPOT_PAS, JACKPOT_MAX)
    return j


def prochain_tirage(maintenant: Optional[datetime] = None) -> datetime:
    """Date et heure du prochain tirage (le samedi, à heure pile, de 13h à 19h)."""
    m = maintenant or datetime.now()
    j = m.date()
    for _ in range(8):
        if j.weekday() == 5:
            for h in HEURES:
                d = datetime.combine(j, time(h))
                if d > m:
                    return d
        j += timedelta(days=1)
        m = datetime.combine(j, time(0))
    return datetime.combine(j, time(13))


def dernier_tirage_attendu(maintenant: Optional[datetime] = None) -> Optional[datetime]:
    """Dernier tirage dont le résultat devrait être connu (10 minutes après l'heure pile)."""
    m = (maintenant or datetime.now()) - timedelta(minutes=10)
    j = m.date()
    for _ in range(8):
        if j.weekday() == 5:
            for h in reversed(HEURES):
                d = datetime.combine(j, time(h))
                if d <= m:
                    return d
        j -= timedelta(days=1)
        m = datetime.combine(j, time(23, 59))
    return None


def samedi_suivant(j: Optional[date] = None) -> date:
    j = j or date.today()
    return j + timedelta(days=(5 - j.weekday()) % 7)


def euros(x: float, dec: int = 2) -> str:
    s = f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")
    return f"{s} €"
