"""Tables EuroDreams, dans la même base locale que le Keno (donnees/keno.db).

Les tables EuroDreams commencent par « ed_ » : elles ne touchent jamais aux tables du Keno.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from keno.db import FICHIER_BASE, connecter as connecter_keno

SCHEMA = """
CREATE TABLE IF NOT EXISTS ed_tirages (
    date_tirage     TEXT PRIMARY KEY,              -- AAAA-MM-JJ
    numero_tirage   INTEGER,
    numeros         TEXT NOT NULL,                 -- 6 numéros triés, séparés par des virgules
    masque          INTEGER NOT NULL,              -- bit n = numéro n
    dream           INTEGER NOT NULL CHECK (dream BETWEEN 1 AND 5),
    -- gains réels (fichier FDJ) : gagnants en France, en Europe, rapport en euros (rangs 1 et 2 : mensualité)
    g1_fr INTEGER, g1_eu INTEGER, r1 REAL,
    g2_fr INTEGER, g2_eu INTEGER, r2 REAL,
    g3_fr INTEGER, g3_eu INTEGER, r3 REAL,
    g4_fr INTEGER, g4_eu INTEGER, r4 REAL,
    g5_fr INTEGER, g5_eu INTEGER, r5 REAL,
    g6_fr INTEGER, g6_eu INTEGER, r6 REAL,
    codes_gagnants INTEGER, rapport_codes REAL,
    source          TEXT NOT NULL,
    importe_le      TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS ed_grilles_jouees (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    date_tirage     TEXT NOT NULL,
    numeros         TEXT NOT NULL,                 -- 6 à 10 numéros
    dreams          TEXT NOT NULL,                 -- 1 à 5 N°Dream
    nb_grilles      INTEGER NOT NULL,              -- grilles simples contenues
    mise            REAL NOT NULL,                 -- prix payé pour ce tirage
    note            TEXT,
    cree_le         TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_ed_grilles_date ON ed_grilles_jouees(date_tirage);

-- tirages des autres jeux FDJ, utilisés seulement par le filtre « corrélation avec les tirages précédents »
CREATE TABLE IF NOT EXISTS ed_loto (
    date_tirage     TEXT PRIMARY KEY,              -- AAAA-MM-JJ
    numeros         TEXT NOT NULL,                 -- 5 numéros du tirage principal (1 à 49)
    chance          INTEGER NOT NULL,              -- numéro Chance (1 à 10)
    second          TEXT NOT NULL DEFAULT '',      -- 5 numéros du second tirage (vide si absent)
    source          TEXT NOT NULL,
    importe_le      TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS ed_euromillions (
    date_tirage     TEXT PRIMARY KEY,
    numeros         TEXT NOT NULL,                 -- 5 numéros (1 à 50)
    etoiles         TEXT NOT NULL,                 -- 2 étoiles (1 à 12)
    source          TEXT NOT NULL,
    importe_le      TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS ed_imports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    lance_le    TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    source      TEXT NOT NULL,
    nb_ajoutes  INTEGER NOT NULL DEFAULT 0,
    statut      TEXT NOT NULL,                     -- ok, avertissement, erreur
    message     TEXT
);
"""

COLONNES_GAINS = [c for r in range(1, 7) for c in (f"g{r}_fr", f"g{r}_eu", f"r{r}")] + \
    ["codes_gagnants", "rapport_codes"]


def masque(numeros) -> int:
    m = 0
    for n in numeros:
        m |= 1 << int(n)
    return m


def texte(numeros) -> str:
    return ",".join(str(n) for n in sorted(int(x) for x in numeros))


def liste(txt: str) -> list[int]:
    return [int(x) for x in str(txt).split(",") if x.strip()]


def connecter(chemin: Path | str = FICHIER_BASE) -> sqlite3.Connection:
    """Ouvre la base commune et crée les tables EuroDreams si besoin."""
    cnx = connecter_keno(chemin)
    cnx.executescript(SCHEMA)
    return cnx
