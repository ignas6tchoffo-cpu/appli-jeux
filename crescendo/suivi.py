"""Mes grilles jouées (Crescendo) : enregistrement, résultats tirage par tirage et gains réels.
Une prise de jeu peut couvrir plusieurs heures (13h à 19h) et 1 à 3 samedis : 1 € par grille et par tirage."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import List, Optional

from . import config as CF
from .db import liste, texte
from .moteur import Historique, ResultatTirage, resultat

AIDE = ("Le Crescendo est un jeu de hasard : aucune grille n'a plus de chances qu'une autre. Joue seulement ce que "
        "tu acceptes de perdre. Besoin d'aide : joueurs-info-service.fr, 09 74 75 13 13.")


@dataclass
class GrilleJouee:
    id: int
    date_tirage: date
    heures: List[int]
    nb_samedis: int
    numeros: List[int]
    lettre: Optional[str]
    mise: float
    origine: str
    note: Optional[str]
    gain_manuel: Optional[float]
    resultats: List[ResultatTirage] = field(default_factory=list)
    attendus: int = 0

    @property
    def tirages(self) -> List[tuple]:
        return [(self.date_tirage + timedelta(days=7 * s), h) for s in range(self.nb_samedis) for h in self.heures]

    @property
    def resultat_connu(self) -> bool:
        return len(self.resultats) >= self.attendus

    @property
    def gain(self) -> float:
        if self.gain_manuel is not None:
            return float(self.gain_manuel)
        return float(sum(r.gain for r in self.resultats))

    @property
    def gagnante(self) -> bool:
        return self.gain > 0

    @property
    def meilleur(self) -> int:
        return max((r.bons for r in self.resultats), default=0)


def mise(heures: List[int], nb_samedis: int, nb_grilles: int = 1) -> float:
    return CF.PRIX * len(heures) * nb_samedis * nb_grilles


def ajouter(cnx: sqlite3.Connection, jour: date, heures: List[int], numeros: List[int], nb_samedis: int = 1,
            lettre: Optional[str] = None, origine: str = "saisie", note: Optional[str] = None) -> int:
    nums = sorted(int(n) for n in numeros)
    if len(set(nums)) != 10 or not all(1 <= n <= 25 for n in nums):
        raise ValueError("Il faut 10 numéros différents entre 1 et 25.")
    hs = sorted(set(int(x) for x in heures))
    if not hs or not all(x in CF.HEURES for x in hs):
        raise ValueError("Choisis au moins une heure entre 13h et 19h.")
    if jour.weekday() != 5:
        raise ValueError("Les tirages Crescendo ont lieu le samedi.")
    cur = cnx.execute("INSERT INTO cr_grilles_jouees (date_tirage, heures, nb_samedis, numeros, lettre, mise, origine, "
                      "note) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                      (jour.isoformat(), ",".join(map(str, hs)), int(nb_samedis), texte(nums), lettre or None,
                       mise(hs, nb_samedis), origine, note))
    cnx.commit()
    return int(cur.lastrowid)


def supprimer(cnx: sqlite3.Connection, ident: int) -> None:
    cnx.execute("DELETE FROM cr_grilles_jouees WHERE id=?", (ident,))
    cnx.commit()


def modifier_lettre(cnx: sqlite3.Connection, ident: int, lettre: Optional[str]) -> None:
    cnx.execute("UPDATE cr_grilles_jouees SET lettre=? WHERE id=?", (lettre or None, ident))
    cnx.commit()


def modifier_gain(cnx: sqlite3.Connection, ident: int, gain: Optional[float]) -> None:
    cnx.execute("UPDATE cr_grilles_jouees SET gain_manuel=? WHERE id=?", (gain, ident))
    cnx.commit()


def grilles(cnx: sqlite3.Connection, h: Historique) -> List[GrilleJouee]:
    rows = cnx.execute("SELECT * FROM cr_grilles_jouees ORDER BY date_tirage DESC, id DESC").fetchall()
    index = {(d, int(hh)): i for i, (d, hh) in enumerate(zip(h.dates, h.heures))}
    out = []
    for r in rows:
        g = GrilleJouee(int(r["id"]), date.fromisoformat(r["date_tirage"]), liste(r["heures"]), int(r["nb_samedis"]),
                        liste(r["numeros"]), r["lettre"], float(r["mise"]), r["origine"], r["note"], r["gain_manuel"])
        g.attendus = len(g.tirages)
        for d, hh in g.tirages:
            i = index.get((d, hh))
            if i is not None:
                g.resultats.append(resultat(h, i, g.numeros, g.lettre))
        out.append(g)
    return out
