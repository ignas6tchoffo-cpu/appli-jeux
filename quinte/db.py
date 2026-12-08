"""Base SQLite du Quinté+ : donnees/quinte.db (séparée de keno.db pour que l'import, long, ne gêne pas les autres jeux)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .config import DONNEES

FICHIER_BASE = DONNEES / "quinte.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS courses (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    date_course         TEXT NOT NULL,          -- AAAA-MM-JJ
    reunion             INTEGER NOT NULL,
    course              INTEGER NOT NULL,
    hippodrome_code     TEXT,
    hippodrome          TEXT,
    libelle             TEXT,
    discipline          TEXT,                   -- ATTELE, MONTE, PLAT, HAIE, STEEPLECHASE, CROSS
    specialite          TEXT,
    distance            INTEGER,
    corde               TEXT,
    parcours            TEXT,
    categorie           TEXT,                   -- categorieParticularite (ex. EUROPEENNE_AUTOSTART, HANDICAP...)
    autostart           INTEGER,                -- 1 si départ à l'autostart
    nb_declares         INTEGER,
    nb_partants         INTEGER,                -- déclarés moins non-partants
    allocation          INTEGER,                -- euros
    heure_depart        TEXT,                   -- AAAA-MM-JJTHH:MM (heure de Paris)
    depart_ms           INTEGER,
    statut              TEXT,
    meteo               TEXT,
    conditions          TEXT,
    duree_course_ms     INTEGER,
    arrivee             TEXT,                   -- « 4-12-6-11-8 » (ex aequo : « 4-12=6-... »)
    e_paris             INTEGER,
    cagnotte_quinte     REAL,                   -- euros (point de vente)
    cagnotte_quinte_internet REAL,
    cagnottes           TEXT,                   -- toutes les cagnottes de la course, texte lisible
    option_max          TEXT,                   -- infos « option Max » du Quinté+ (JSON)
    maj_le              TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    UNIQUE (date_course, reunion, course)
);
CREATE INDEX IF NOT EXISTS idx_courses_date ON courses(date_course);

CREATE TABLE IF NOT EXISTS partants (
    course_id           INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    num                 INTEGER NOT NULL,
    nom                 TEXT,
    id_cheval           TEXT,
    statut              TEXT,                   -- PARTANT, NON_PARTANT
    non_partant         INTEGER NOT NULL DEFAULT 0,
    disqualifie         INTEGER NOT NULL DEFAULT 0,
    incident            TEXT,
    ordre_arrivee       INTEGER,                -- 1 = gagnant ; NULL = non classé
    cote_direct         REAL,                   -- dernière cote (rapport probable pour 1 €)
    cote_reference      REAL,                   -- cote de référence (le matin)
    favori              INTEGER,
    driver              TEXT,                   -- driver (trot attelé) ou jockey
    driver_change       INTEGER,
    entraineur          TEXT,
    proprietaire        TEXT,
    eleveur             TEXT,
    age                 INTEGER,
    sexe                TEXT,
    race                TEXT,
    musique             TEXT,
    deferre             TEXT,
    oeilleres           TEXT,
    handicap_distance   INTEGER,
    poids               REAL,                   -- kg (galop)
    place_corde         INTEGER,
    gains_carriere      INTEGER,                -- euros
    gains_victoires     INTEGER,
    gains_place         INTEGER,
    gains_annee         INTEGER,
    gains_annee_prec    INTEGER,
    nb_courses          INTEGER,
    nb_victoires        INTEGER,
    nb_places           INTEGER,
    supplement          INTEGER,
    temps_obtenu        INTEGER,
    reduction_km        INTEGER,
    avis_entraineur     TEXT,
    inedit              INTEGER,
    pere                TEXT,
    mere                TEXT,
    PRIMARY KEY (course_id, num)
);
CREATE INDEX IF NOT EXISTS idx_partants_nom ON partants(nom);

CREATE TABLE IF NOT EXISTS rapports (
    course_id           INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    canal               TEXT NOT NULL,          -- pdv (point de vente) ou internet
    type_pari           TEXT NOT NULL,          -- QUINTE_PLUS, QUARTE_PLUS, ... (sans le « E_ »)
    libelle             TEXT NOT NULL,          -- « Quinté+ Ordre », « Bonus 4sur5 », « Ordre + Tirelire »...
    combinaison         TEXT NOT NULL,
    dividende_1e        REAL,                   -- euros pour 1 € misé
    dividende_base      REAL,                   -- euros pour une mise de base
    mise_base           REAL,                   -- euros
    nb_gagnants         REAL,
    rembourse           INTEGER,
    PRIMARY KEY (course_id, canal, type_pari, libelle, combinaison)
);

CREATE TABLE IF NOT EXISTS pronostics (
    course_id           INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    source              TEXT NOT NULL,          -- PMU, SYNTHESE_FAVORIS, SYNTHESE_OUTSIDERS, PRESSE
    auteur              TEXT NOT NULL DEFAULT '',
    rang                INTEGER NOT NULL,
    num                 INTEGER NOT NULL,
    info                TEXT,                   -- cote probable, points, commentaire
    PRIMARY KEY (course_id, source, auteur, rang)
);

CREATE TABLE IF NOT EXISTS cotes_snapshots (
    course_id           INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    num                 INTEGER NOT NULL,
    horodatage          TEXT NOT NULL,          -- AAAA-MM-JJ HH:MM:SS
    cote_direct         REAL,
    cote_reference      REAL,
    statut              TEXT,
    PRIMARY KEY (course_id, num, horodatage)
);

CREATE TABLE IF NOT EXISTS imports (
    date_course         TEXT PRIMARY KEY,
    statut              TEXT NOT NULL,          -- ok, pas_de_quinte, vide, erreur, incomplet
    message             TEXT,
    le                  TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS journal (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    le                  TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    niveau              TEXT NOT NULL,
    message             TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS parametres (
    cle     TEXT PRIMARY KEY,
    valeur  TEXT
);

CREATE TABLE IF NOT EXISTS alertes (
    cle     TEXT PRIMARY KEY,                   -- une alerte n'est envoyée qu'une fois
    le      TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    texte   TEXT
);

CREATE TABLE IF NOT EXISTS tickets (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    date_course         TEXT NOT NULL,
    reunion             INTEGER,
    course              INTEGER,
    canal               TEXT NOT NULL CHECK (canal IN ('internet', 'pdv')),
    pari                TEXT NOT NULL,          -- QUINTE_PLUS, SIMPLE_GAGNANT...
    formule             TEXT NOT NULL,          -- unitaire, combine, champ_reduit, multi
    bases               TEXT NOT NULL DEFAULT '',
    chevaux             TEXT NOT NULL,          -- numéros séparés par des virgules (hors bases)
    taille_multi        INTEGER,
    flexi               INTEGER NOT NULL DEFAULT 100,   -- % de la mise de base
    nb_combinaisons     INTEGER NOT NULL,
    cout                REAL NOT NULL,
    note                TEXT,
    cree_le             TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_tickets_date ON tickets(date_course);

CREATE TABLE IF NOT EXISTS suivi_blanc (
    course_id           INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    strategie           TEXT NOT NULL,          -- « Notre méthode n°1 », « Favori de la cote »
    num                 INTEGER NOT NULL,
    cote                REAL,                   -- cote au moment du choix
    minutes_avant       REAL,                   -- minutes avant le départ au moment du choix
    pris_le             TEXT NOT NULL,
    PRIMARY KEY (course_id, strategie)
);

-- suivi à blanc d'un TICKET entier (méthode rupture) : les chevaux dans l'ordre écrit, vus ~15 min avant le départ
CREATE TABLE IF NOT EXISTS suivi_blanc_tickets (
    course_id           INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    strategie           TEXT NOT NULL,
    chevaux             TEXT NOT NULL,          -- « 3-8-11-2-14-6-9 » : classement de la méthode (7 premiers)
    cotes               TEXT,                   -- cotes de ces chevaux au moment du choix
    ouverte             INTEGER,                -- course « ouverte » (1) ou non (0)
    minutes_avant       REAL,
    pris_le             TEXT NOT NULL,
    PRIMARY KEY (course_id, strategie)
);
"""

# colonnes ajoutées après la première version (bases déjà créées)
MIGRATIONS = [("courses", "evenements", "TEXT"),        # cagnottes détaillées (garanti...) et paris « événement »
              ("tickets", "max_num", "INTEGER"),        # option Max : numéro choisi (1 à 30), NULL = sans option
              ("tickets", "methode", "TEXT"),           # méthode qui a proposé le ticket (actuelle, audacieuse...)
              ("tickets", "multiple", "INTEGER"),       # nombre de mises de base par combinaison (NULL = 1)
              ("tickets", "places", "TEXT"),            # Super Pick5 : place de chaque base (« 1,2,4 »), vide = 1, 2, 3...
              ("tickets", "complement", "INTEGER")]     # Super Pick5 : cheval de complément (NULL = aucun)


def connecter(chemin: Path | str = FICHIER_BASE, delai: float = 30.0) -> sqlite3.Connection:
    chemin = Path(chemin) if str(chemin) != ":memory:" else chemin
    if str(chemin) != ":memory:":
        Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    cnx = sqlite3.connect(str(chemin), timeout=delai)
    cnx.row_factory = sqlite3.Row
    cnx.execute("PRAGMA foreign_keys = ON")
    if str(chemin) != ":memory:":
        cnx.execute("PRAGMA journal_mode = WAL")      # l'appli peut lire pendant que l'import écrit
    cnx.executescript(SCHEMA)
    for table, col, typ in MIGRATIONS:
        if col not in {r[1] for r in cnx.execute(f"PRAGMA table_info({table})")}:
            cnx.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
    return cnx


def parametre(cnx: sqlite3.Connection, cle: str, defaut=None):
    r = cnx.execute("SELECT valeur FROM parametres WHERE cle=?", (cle,)).fetchone()
    return r[0] if r else defaut


def poser_parametre(cnx: sqlite3.Connection, cle: str, valeur) -> None:
    cnx.execute("INSERT INTO parametres(cle, valeur) VALUES (?, ?) ON CONFLICT(cle) DO UPDATE SET valeur=excluded.valeur",
                (cle, None if valeur is None else str(valeur)))


def noter(cnx: sqlite3.Connection, niveau: str, message: str) -> None:
    cnx.execute("INSERT INTO journal(niveau, message) VALUES (?, ?)", (niveau, message[:2000]))
