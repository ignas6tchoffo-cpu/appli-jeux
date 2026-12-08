"""Tables du Crescendo, dans la base commune donnees/keno.db. Elles commencent toutes par « cr_ » et ne touchent
jamais aux tables des autres jeux. Un tirage = une ligne, clé = numéro FDJ du tirage (annee_numero_de_tirage)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from keno.db import FICHIER_BASE, connecter as connecter_keno

_rangs = ",\n    ".join(f"g{r} INTEGER, r{r} REAL" for r in range(1, 11))

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS cr_tirages (
    id_fdj      INTEGER PRIMARY KEY,               -- annee_numero_de_tirage (ex. 26342)
    date_tirage TEXT NOT NULL,                     -- AAAA-MM-JJ (un samedi)
    heure       INTEGER NOT NULL,                  -- 13 à 19
    numeros     TEXT NOT NULL,                     -- 10 numéros triés, séparés par des virgules
    ordre       TEXT,                              -- ordre de sortie des boules
    lettre      TEXT NOT NULL,
    {_rangs},
    source      TEXT NOT NULL,
    importe_le  TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    UNIQUE (date_tirage, heure)
);

CREATE TABLE IF NOT EXISTS cr_grilles_jouees (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    date_tirage TEXT NOT NULL,                     -- premier samedi joué
    heures      TEXT NOT NULL,                     -- heures jouées, ex. « 19 » ou « 13,14,15,16,17,18,19 »
    nb_samedis  INTEGER NOT NULL DEFAULT 1,        -- 1 à 3 samedis consécutifs
    numeros     TEXT NOT NULL,                     -- 10 numéros
    lettre      TEXT,                              -- lettre imprimée sur le reçu (vide si inconnue)
    mise        REAL NOT NULL,
    origine     TEXT NOT NULL DEFAULT 'saisie',    -- generateur ou saisie
    gain_manuel REAL,
    note        TEXT,
    cree_le     TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS cr_imports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    lance_le    TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    source      TEXT NOT NULL,
    nb_ajoutes  INTEGER NOT NULL DEFAULT 0,
    statut      TEXT NOT NULL,
    message     TEXT
);

CREATE TABLE IF NOT EXISTS cr_cache (
    cle         TEXT PRIMARY KEY,
    version     TEXT NOT NULL,                     -- dernier tirage connu au moment du calcul
    contenu     TEXT NOT NULL                      -- JSON
);
"""


def connecter(chemin: Path | str = FICHIER_BASE) -> sqlite3.Connection:
    cnx = connecter_keno(chemin)
    cnx.executescript(SCHEMA)
    return cnx


def texte(numeros) -> str:
    return ",".join(str(n) for n in sorted(int(x) for x in numeros))


def liste(txt) -> list:
    return [int(x) for x in str(txt or "").split(",") if x.strip()]
