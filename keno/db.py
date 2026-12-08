"""Base de données locale SQLite.

Chaque grille ou tirage est aussi stocké sous forme de « masque » : un entier
dont le bit n vaut 1 si le numéro n est présent. Compter les bons numéros
revient alors à compter les bits communs, ce qui rend les calculs très rapides.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .config import RACINE

FICHIER_BASE = RACINE / "donnees" / "keno.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS tirages (
    date_tirage     TEXT PRIMARY KEY,              -- AAAA-MM-JJ, un seul tirage par jour
    numero_tirage   INTEGER,                       -- numéro FDJ (annee_numero_de_tirage)
    numeros         TEXT NOT NULL,                 -- 16 numéros triés, séparés par des virgules
    masque          INTEGER NOT NULL,              -- bit n = numéro n
    multiplicateur  INTEGER NOT NULL CHECK (multiplicateur IN (2, 3, 5)),
    numero7         TEXT,
    source          TEXT NOT NULL,                 -- fichier FDJ, saisie manuelle, ...
    importe_le      TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS grilles_jouees (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    date_tirage           TEXT NOT NULL,
    numeros               TEXT NOT NULL,
    masque                INTEGER NOT NULL,
    nb_numeros            INTEGER NOT NULL CHECK (nb_numeros BETWEEN 4 AND 10),
    mise                  REAL NOT NULL CHECK (mise IN (1, 2, 3, 5, 10)),
    option_multiplicateur INTEGER NOT NULL CHECK (option_multiplicateur IN (0, 1)),
    note                  TEXT,
    cree_le               TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_grilles_date ON grilles_jouees(date_tirage);

CREATE TABLE IF NOT EXISTS imports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    lance_le    TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    source      TEXT NOT NULL,
    nb_ajoutes  INTEGER NOT NULL DEFAULT 0,
    statut      TEXT NOT NULL,                     -- ok, avertissement, erreur
    message     TEXT
);

CREATE TABLE IF NOT EXISTS parametres (
    cle     TEXT PRIMARY KEY,
    valeur  TEXT
);
"""


def masque(numeros) -> int:
    m = 0
    for n in numeros:
        m |= 1 << int(n)
    return m


def numeros_depuis_masque(m: int) -> list[int]:
    return [n for n in range(1, 64) if m >> n & 1]


def texte_numeros(numeros) -> str:
    return ",".join(str(n) for n in sorted(int(x) for x in numeros))


def valider_grille(numeros, total: int = 56, mini: int = 4, maxi: int = 10) -> list[int]:
    nums = [int(n) for n in numeros]
    if len(set(nums)) != len(nums):
        raise ValueError("Un numéro est en double")
    if not mini <= len(nums) <= maxi:
        raise ValueError(f"Une grille contient de {mini} à {maxi} numéros")
    if any(not 1 <= n <= total for n in nums):
        raise ValueError(f"Les numéros vont de 1 à {total}")
    return sorted(nums)


def valider_tirage(numeros, total: int = 56, tires: int = 16) -> list[int]:
    nums = [int(n) for n in numeros]
    if len(nums) != tires or len(set(nums)) != tires:
        raise ValueError(f"Un tirage doit contenir {tires} numéros distincts")
    if any(not 1 <= n <= total for n in nums):
        raise ValueError(f"Les numéros vont de 1 à {total}")
    return sorted(nums)


def connecter(chemin: Path | str = FICHIER_BASE) -> sqlite3.Connection:
    chemin = Path(chemin)
    if str(chemin) != ":memory:":
        chemin.parent.mkdir(parents=True, exist_ok=True)
    cnx = sqlite3.connect(chemin)
    cnx.row_factory = sqlite3.Row
    cnx.execute("PRAGMA foreign_keys = ON")
    cnx.executescript(SCHEMA)
    return cnx
