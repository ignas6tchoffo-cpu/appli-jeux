"""Tables EuroMillions, dans la même base locale que le Keno et EuroDreams (donnees/keno.db).

Les tables EuroMillions commencent par « em_ » : elles ne touchent jamais aux autres tables.
Les gains sont rangés par combinaison (bons numéros + bonnes étoiles), pas par numéro de rang,
car la FDJ a changé la numérotation des rangs en 2011 et en 2016.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from keno.db import FICHIER_BASE, connecter as connecter_keno

# 13 combinaisons gagnantes EuroMillions (toutes périodes) et 10 combinaisons Étoile+
COMBOS_EM = ["52", "51", "50", "42", "41", "32", "40", "22", "31", "30", "12", "21", "20"]
COMBOS_EP = ["51", "42", "41", "32", "22", "31", "12", "02", "21", "01"]

COLONNES_GAINS = [c for k in COMBOS_EM for c in (f"g{k}_fr", f"g{k}_eu", f"r{k}")] + \
    [c for k in COMBOS_EP for c in (f"e{k}_g", f"e{k}_r")]

_gains_sql = ",\n    ".join(
    [f"g{k}_fr INTEGER, g{k}_eu INTEGER, r{k} REAL" for k in COMBOS_EM] +
    [f"e{k}_g INTEGER, e{k}_r REAL" for k in COMBOS_EP])

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS em_tirages (
    date_tirage     TEXT PRIMARY KEY,              -- AAAA-MM-JJ
    numero_tirage   INTEGER,
    numeros         TEXT NOT NULL,                 -- 5 numéros triés, séparés par des virgules
    masque          INTEGER NOT NULL,              -- bit n = numéro n
    etoiles         TEXT NOT NULL,                 -- 2 étoiles triées
    nb_etoiles      INTEGER NOT NULL,              -- étoiles en jeu à cette date (9, 11 ou 12)
    my_million      TEXT,
    -- gains réels (fichier FDJ) par combinaison : gagnants en France, en Europe, rapport en euros
    {_gains_sql},
    source          TEXT NOT NULL,
    importe_le      TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS em_grilles_jouees (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    date_tirage     TEXT NOT NULL,
    numeros         TEXT NOT NULL,                 -- 5 à 10 numéros
    etoiles         TEXT NOT NULL,                 -- 2 à 12 étoiles
    nb_grilles      INTEGER NOT NULL,              -- grilles simples contenues
    etoile_plus     INTEGER NOT NULL DEFAULT 0,    -- option Étoile+ (1 € de plus par grille simple)
    mise            REAL NOT NULL,                 -- prix payé pour ce tirage
    note            TEXT,
    cree_le         TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_em_grilles_date ON em_grilles_jouees(date_tirage);

CREATE TABLE IF NOT EXISTS em_imports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    lance_le    TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    source      TEXT NOT NULL,
    nb_ajoutes  INTEGER NOT NULL DEFAULT 0,
    statut      TEXT NOT NULL,                     -- ok, avertissement, erreur
    message     TEXT
);
"""


def masque(numeros) -> int:
    m = 0
    for n in numeros:
        m |= 1 << int(n)
    return m


def texte(numeros) -> str:
    return ",".join(str(n) for n in sorted(int(x) for x in numeros))


def liste(txt: str) -> list:
    return [int(x) for x in str(txt).split(",") if x.strip()]


def connecter(chemin: Path | str = FICHIER_BASE) -> sqlite3.Connection:
    """Ouvre la base commune et crée les tables EuroMillions si besoin."""
    cnx = connecter_keno(chemin)
    cnx.executescript(SCHEMA)
    return cnx
