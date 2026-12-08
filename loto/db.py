"""Tables du Loto, dans la même base locale que le Keno, EuroDreams et EuroMillions (donnees/keno.db).

Les tables du Loto commencent par « loto_ » : elles ne touchent jamais aux autres tables.
Un tirage = une ligne, clé unique (date, type, numéro du tirage dans la journée) : un ré-import ne crée pas
de doublon. Types : normal (format actuel 5/49 + Chance), super (Super Loto), grand (Grand Loto),
ancien (6/49 + complémentaire, 1976-2008 ; deux tirages certains jours, d'où le numéro du tirage).
Les gains sont rangés par numéro de rang (1 à 9) : leur sens (bons numéros + Chance) dépend de la date,
voir config/loto.yaml (6 rangs avant le 06/03/2017, 9 depuis).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from keno.db import FICHIER_BASE, connecter as connecter_keno

RANGS = range(1, 10)
RANGS_SECOND = range(1, 5)
COLONNES_GAINS = [c for r in RANGS for c in (f"g{r}", f"r{r}")] + \
    [c for r in RANGS_SECOND for c in (f"s{r}_g", f"s{r}_r")]

_gains_sql = ",\n    ".join([f"g{r} INTEGER, r{r} REAL" for r in RANGS] +
                            [f"s{r}_g INTEGER, s{r}_r REAL" for r in RANGS_SECOND])

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS loto_tirages (
    date_tirage     TEXT NOT NULL,                 -- AAAA-MM-JJ
    type            TEXT NOT NULL DEFAULT 'normal',-- normal, super, grand, ancien
    rang_tirage     INTEGER NOT NULL DEFAULT 1,    -- 1er ou 2e tirage du jour (ancien format)
    format          TEXT NOT NULL DEFAULT '5/49',  -- 5/49 (+ Chance) ou 6/49 (+ complémentaire)
    numeros         TEXT NOT NULL,                 -- numéros triés, séparés par des virgules (5 ou 6)
    chance          INTEGER,                       -- Numéro Chance (format actuel)
    complementaire  INTEGER,                       -- numéro complémentaire (ancien format)
    second          TEXT,                          -- 5 numéros du 2nd tirage (depuis le 04/11/2019)
    identifiant_fdj TEXT,
    {_gains_sql},
    source          TEXT NOT NULL,
    importe_le      TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    PRIMARY KEY (date_tirage, type, rang_tirage)
);

CREATE TABLE IF NOT EXISTS loto_grilles_jouees (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    date_tirage     TEXT NOT NULL,
    numeros         TEXT NOT NULL,                 -- 5 numéros (5 à 9 pour une grille multiple)
    chances         TEXT NOT NULL,                 -- 1 Numéro Chance (plusieurs pour une grille multiple)
    nb_grilles      INTEGER NOT NULL,
    second          INTEGER NOT NULL DEFAULT 0,    -- option 2nd tirage
    numero7         REAL NOT NULL DEFAULT 0,       -- option Numéro7 : 0, 1 ou 2 €
    mise            REAL NOT NULL,                 -- prix payé pour ce tirage
    origine         TEXT NOT NULL DEFAULT 'saisie',-- generateur ou saisie
    gain_manuel     REAL,                          -- gain saisi à la main (si le fichier FDJ n'a pas le montant)
    note            TEXT,
    cree_le         TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_loto_grilles_date ON loto_grilles_jouees(date_tirage);

CREATE TABLE IF NOT EXISTS loto_imports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    lance_le    TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    source      TEXT NOT NULL,
    nb_ajoutes  INTEGER NOT NULL DEFAULT 0,
    statut      TEXT NOT NULL,                     -- ok, avertissement, erreur
    message     TEXT
);

CREATE TABLE IF NOT EXISTS loto_reperes (
    cle         TEXT PRIMARY KEY,                  -- « reperes » : dernier calcul des repères
    calcule_le  TEXT NOT NULL,
    contenu     TEXT NOT NULL                      -- JSON
);
"""


def texte(numeros) -> str:
    return ",".join(str(n) for n in sorted(int(x) for x in numeros))


def liste(txt) -> list:
    return [int(x) for x in str(txt or "").split(",") if x.strip()]


def connecter(chemin: Path | str = FICHIER_BASE) -> sqlite3.Connection:
    """Ouvre la base commune et crée les tables du Loto si besoin (création idempotente)."""
    cnx = connecter_keno(chemin)
    cnx.executescript(SCHEMA)
    return cnx
