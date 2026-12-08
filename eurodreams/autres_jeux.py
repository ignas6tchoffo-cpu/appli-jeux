"""Historiques du Loto et de l'EuroMillions (FDJ), pour le filtre « corrélation avec les tirages précédents ».

Sources : les fichiers zip officiels de la FDJ (adresses dans config/eurodreams.yaml, section correlation),
ou les fichiers fournis avec l'application (donnees_initiales/) quand la base est vide.
Mise à jour automatique : à l'ouverture de l'application, dès qu'un tirage Loto ou EuroMillions
devrait être publié et n'est pas encore en base (même principe que pour EuroDreams).

En ligne de commande (depuis le dossier application) :
  python3 -m eurodreams.autres_jeux              mise à jour si un tirage est attendu
  python3 -m eurodreams.autres_jeux --forcer     téléchargement immédiat
"""
from __future__ import annotations

import csv
import io
import sqlite3
import sys
import zipfile
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from .config import RACINE, charger_regles
from .db import connecter, liste, texte
from .historique import Rapport, _journaliser, telecharger

INITIAL = {"loto": RACINE / "donnees_initiales" / "loto_fdj_initial.csv",
           "euromillions": RACINE / "donnees_initiales" / "euromillions_fdj_initial.csv"}
NOMS = {"loto": "Loto", "euromillions": "EuroMillions"}


@dataclass(frozen=True)
class TirageLoto:
    date_tirage: date
    numeros: tuple[int, ...]          # 5 numéros du tirage principal
    chance: int
    second: tuple[int, ...] = ()      # 5 numéros du second tirage (vide si absent)


@dataclass(frozen=True)
class TirageEM:
    date_tirage: date
    numeros: tuple[int, ...]          # 5 numéros
    etoiles: tuple[int, ...]          # 2 étoiles


@dataclass
class AutresJeux:
    loto: list[TirageLoto] = field(default_factory=list)       # triés par date
    em: list[TirageEM] = field(default_factory=list)

    def __post_init__(self):
        self.loto.sort(key=lambda t: t.date_tirage)
        self.em.sort(key=lambda t: t.date_tirage)
        self._dl = [t.date_tirage for t in self.loto]
        self._de = [t.date_tirage for t in self.em]

    def loto_avant(self, jour: date) -> TirageLoto | None:
        """Dernier tirage du Loto strictement avant ce jour (jamais celui du même jour)."""
        i = bisect_left(self._dl, jour)
        return self.loto[i - 1] if i else None

    def em_avant(self, jour: date) -> TirageEM | None:
        i = bisect_left(self._de, jour)
        return self.em[i - 1] if i else None

    def info(self) -> str:
        def un(nom, lst):
            return f"{nom} : {len(lst)} tirages" + (f" (dernier le {lst[-1].date_tirage:%d/%m/%Y})" if lst else "")
        return un("Loto", self.loto) + " · " + un("EuroMillions", self.em)


# --- lecture des fichiers FDJ -----------------------------------------------------------------

def _date(txt: str) -> date:
    txt = txt.strip()
    if "/" in txt:
        j, m, a = txt.split("/")
        a = int(a)
        return date(a + 2000 if a < 100 else a, int(m), int(j))
    if "-" in txt:
        return date.fromisoformat(txt[:10])
    return date(int(txt[:4]), int(txt[4:6]), int(txt[6:8]))


def _textes(contenu: bytes) -> list[str]:
    if zipfile.is_zipfile(io.BytesIO(contenu)):
        with zipfile.ZipFile(io.BytesIO(contenu)) as z:
            return [z.read(n).decode("utf-8-sig", errors="replace") for n in z.namelist() if n.lower().endswith(".csv")]
    return [contenu.decode("utf-8-sig", errors="replace")]


def _lignes(txt: str):
    lecteur = csv.DictReader(io.StringIO(txt), delimiter=";")
    for ligne in lecteur:
        yield {(k or "").strip().lower(): (v or "").strip() for k, v in ligne.items()}


def lire_loto(contenu: bytes, rapport: Rapport) -> list[TirageLoto]:
    out = []
    for txt in _textes(contenu):
        for n, l in enumerate(_lignes(txt), 2):
            try:
                nums = tuple(int(l[f"boule_{k}"]) for k in range(1, 6))
                second = tuple(int(l[f"boule_{k}_second_tirage"]) for k in range(1, 6)) \
                    if l.get("boule_1_second_tirage") else ()
                t = TirageLoto(_date(l["date_de_tirage"]), nums, int(l["numero_chance"]), second)
            except (KeyError, ValueError) as e:
                rapport.avertissements.append(f"Loto, ligne {n} illisible ({e})")
                continue
            if len(set(nums)) != 5 or not all(1 <= x <= 49 for x in nums + second) or not 1 <= t.chance <= 10:
                rapport.avertissements.append(f"Loto du {t.date_tirage:%d/%m/%Y} : numéros hors limites")
                continue
            out.append(t)
    return out


def lire_em(contenu: bytes, rapport: Rapport) -> list[TirageEM]:
    out = []
    for txt in _textes(contenu):
        for n, l in enumerate(_lignes(txt), 2):
            try:
                nums = tuple(int(l[f"boule_{k}"]) for k in range(1, 6))
                et = tuple(int(l[f"etoile_{k}"]) for k in (1, 2))
                t = TirageEM(_date(l["date_de_tirage"]), nums, et)
            except (KeyError, ValueError) as e:
                rapport.avertissements.append(f"EuroMillions, ligne {n} illisible ({e})")
                continue
            if len(set(nums)) != 5 or not all(1 <= x <= 50 for x in nums) or not all(1 <= x <= 12 for x in et):
                rapport.avertissements.append(f"EuroMillions du {t.date_tirage:%d/%m/%Y} : numéros hors limites")
                continue
            out.append(t)
    return out


# --- base ----------------------------------------------------------------------------------------

def enregistrer(cnx: sqlite3.Connection, jeu: str, tirages: list, source: str) -> int:
    """Ajoute les tirages absents (une date déjà en base n'est jamais modifiée). Renvoie le nombre ajouté."""
    table = "ed_loto" if jeu == "loto" else "ed_euromillions"
    deja = {r[0] for r in cnx.execute(f"SELECT date_tirage FROM {table}")}
    ajoutes = 0
    with cnx:
        for t in tirages:
            cle = t.date_tirage.isoformat()
            if cle in deja:
                continue
            deja.add(cle)
            if jeu == "loto":
                cnx.execute("INSERT INTO ed_loto (date_tirage, numeros, chance, second, source) VALUES (?,?,?,?,?)",
                            (cle, texte(t.numeros), t.chance, texte(t.second) if t.second else "", source))
            else:
                cnx.execute("INSERT INTO ed_euromillions (date_tirage, numeros, etoiles, source) VALUES (?,?,?,?)",
                            (cle, texte(t.numeros), texte(t.etoiles), source))
            ajoutes += 1
    return ajoutes


def importer_contenu(cnx: sqlite3.Connection, jeu: str, contenu: bytes, source: str) -> Rapport:
    rapport = Rapport(f"{NOMS[jeu]} · {source}")
    tirages = (lire_loto if jeu == "loto" else lire_em)(contenu, rapport)
    rapport.lus = len(tirages)
    if not tirages:
        rapport.erreurs.append("Aucun tirage lisible dans le fichier")
    rapport.ajoutes = enregistrer(cnx, jeu, tirages, source) if tirages else 0
    rapport.deja_presents = len(tirages) - rapport.ajoutes
    _journaliser(cnx, rapport)
    return rapport


def charger(cnx: sqlite3.Connection | None = None) -> AutresJeux:
    cnx = cnx or connecter()
    loto = [TirageLoto(date.fromisoformat(r["date_tirage"]), tuple(liste(r["numeros"])), int(r["chance"]),
                       tuple(liste(r["second"])) if r["second"] else ())
            for r in cnx.execute(f"SELECT date_tirage, numeros, chance, second FROM {table_loto(cnx)}"
                                 + (" WHERE type = 'normal' AND format = '5/49'" if historique_loto_complet(cnx) else ""))]
    table = "em_tirages" if historique_em_complet(cnx) else "ed_euromillions"
    em = [TirageEM(date.fromisoformat(r["date_tirage"]), tuple(liste(r["numeros"])), tuple(liste(r["etoiles"])))
          for r in cnx.execute(f"SELECT date_tirage, numeros, etoiles FROM {table}")]
    return AutresJeux(loto, em)


def historique_em_complet(cnx: sqlite3.Connection) -> bool:
    """Vrai quand la rubrique EuroMillions a chargé son historique complet (table em_tirages) :
    il devient la seule source EuroMillions, y compris pour le filtre de corrélation d'EuroDreams."""
    try:
        return cnx.execute("SELECT COUNT(*) FROM em_tirages").fetchone()[0] > 0
    except sqlite3.Error:
        return False


def historique_loto_complet(cnx: sqlite3.Connection) -> bool:
    """Vrai quand la rubrique Loto a chargé son historique complet (table loto_tirages, format actuel) :
    il remplace alors l'historique de 496 tirages pour le filtre de corrélation."""
    try:
        return cnx.execute("SELECT COUNT(*) FROM loto_tirages WHERE type = 'normal' AND format = '5/49'"
                           ).fetchone()[0] > 0
    except sqlite3.Error:
        return False


def table_loto(cnx: sqlite3.Connection) -> str:
    return "loto_tirages" if historique_loto_complet(cnx) else "ed_loto"


# --- mise à jour automatique -------------------------------------------------------------------

def dernier(cnx: sqlite3.Connection, jeu: str) -> date | None:
    table = table_loto(cnx) if jeu == "loto" else ("em_tirages" if historique_em_complet(cnx) else "ed_euromillions")
    r = cnx.execute(f"SELECT MAX(date_tirage) FROM {table}").fetchone()[0]
    return date.fromisoformat(r) if r else None


def tirage_attendu(jeu: str, maintenant: datetime, conf: dict | None = None) -> date:
    """Date du dernier tirage de ce jeu dont les résultats devraient être en ligne."""
    conf = conf or charger_regles().brut["correlation"]
    jours = conf[jeu]["jours_tirage"]
    j = maintenant.date()
    if not (j.weekday() in jours and maintenant.time() >= time.fromisoformat(conf["heure_resultats"])):
        j -= timedelta(days=1)
        while j.weekday() not in jours:
            j -= timedelta(days=1)
    return j


def mettre_a_jour(cnx: sqlite3.Connection | None = None, forcer: bool = False,
                  maintenant: datetime | None = None) -> list[Rapport]:
    """Base vide : charge les fichiers fournis avec l'application. Puis télécharge le fichier FDJ de chaque
    jeu dont un tirage manque (ou de tous si forcer). Renvoie les rapports (liste vide si rien à faire)."""
    cnx = cnx or connecter()
    conf = charger_regles().brut["correlation"]
    maintenant = maintenant or datetime.now()
    rapports = []
    for jeu in ("loto", "euromillions"):
        if jeu == "euromillions" and historique_em_complet(cnx):
            continue        # historique complet tenu à jour par la rubrique EuroMillions
        if jeu == "loto" and historique_loto_complet(cnx):
            continue        # historique complet tenu à jour par la rubrique Loto
        if dernier(cnx, jeu) is None and INITIAL[jeu].exists():
            importer_contenu(cnx, jeu, INITIAL[jeu].read_bytes(), "fichier fourni avec l'application")
        d = dernier(cnx, jeu)
        if not forcer and d is not None and d >= tirage_attendu(jeu, maintenant, conf):
            continue
        try:
            contenu = telecharger(conf[jeu]["url_zip"])
        except Exception as e:  # réseau coupé, site FDJ indisponible, adresse changée...
            r = Rapport(f"{NOMS[jeu]} · téléchargement FDJ")
            r.erreurs.append(f"Téléchargement impossible ({e}). Le fichier peut être importé à la main depuis "
                             f"{conf[jeu]['page']}.")
            _journaliser(cnx, r)
            rapports.append(r)
            continue
        rapports.append(importer_contenu(cnx, jeu, contenu, "téléchargement FDJ"))
    return rapports


def main(args: list[str]) -> int:
    cnx = connecter()
    rapports = mettre_a_jour(cnx, forcer="--forcer" in args)
    for r in rapports:
        print(r.resume())
    print(charger(cnx).info())
    return 1 if any(r.statut == "erreur" for r in rapports) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
