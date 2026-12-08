"""Bases du Super Pick5 : même structure que quinte.db (courses, partants, rapports, tickets, suivi...), fichiers à part
pour ne jamais mélanger avec le Quinté+."""
from __future__ import annotations

from pathlib import Path

from quinte.config import DONNEES
from quinte.db import connecter as _connecter

FICHIER_SP5 = DONNEES / "superpick5.db"
FICHIER_PICK5 = DONNEES / "pick5.db"     # ancien Pick5 (2013 → 04/11/2026), désordre seulement


def connecter(chemin=None, delai: float = 30.0):
    return _connecter(Path(chemin) if chemin and str(chemin) != ":memory:" else (chemin or FICHIER_SP5), delai)


def connecter_pick5(chemin=None, delai: float = 30.0):
    return _connecter(Path(chemin) if chemin and str(chemin) != ":memory:" else (chemin or FICHIER_PICK5), delai)
