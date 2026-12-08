"""Import de l'historique officiel FDJ du Crescendo et mise à jour automatique.

Fichier FDJ : un zip contenant un CSV séparé par « ; » (annee_numero_de_tirage, date_de_tirage, heure_de_tirage,
boule1..boule10, lettre, nombre_de_gagnant_au_rang1..10, rapport_du_rang1..10). Le même fichier est remis à jour
par la FDJ après chaque tirage : on le relit en entier, les tirages déjà connus sont ignorés.
Mise à jour : à l'ouverture de la rubrique, si un tirage du samedi devrait être publié et manque (10 minutes après
chaque heure pile, de 13h à 19h).
"""
from __future__ import annotations

import csv
import io
import sqlite3
import sys
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional

from keno.config import RACINE

from . import config as CF
from .db import connecter, texte

FICHIER_INITIAL = RACINE / "donnees_initiales" / "crescendo_fdj_202512.zip"
AGENT = "Mozilla/5.0 (Macintosh) application-perso-crescendo"


@dataclass
class Tirage:
    id_fdj: int
    date_tirage: date
    heure: int
    numeros: List[int]
    ordre: List[int]
    lettre: str
    gagnants: List[int]
    rapports: List[float]


@dataclass
class Rapport:
    source: str
    lus: int = 0
    ajoutes: int = 0
    erreurs: List[str] = field(default_factory=list)
    avertissements: List[str] = field(default_factory=list)

    @property
    def statut(self) -> str:
        return "erreur" if self.erreurs else "avertissement" if self.avertissements else "ok"

    def resume(self) -> str:
        t = f"{self.source} : {self.lus} tirage(s) lu(s), {self.ajoutes} ajouté(s)"
        if self.erreurs:
            t += " · ERREUR : " + " ; ".join(self.erreurs[:3])
        if self.avertissements:
            t += " · " + " ; ".join(self.avertissements[:3])
        return t


def _nombre(x: str) -> float:
    x = (x or "").strip().replace(" ", "").replace(",", ".")
    return float(x) if x else 0.0


def _decoder(b: bytes) -> str:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode("utf-8", "replace")


def lire_csv(txt: str, rapport: Rapport) -> List[Tirage]:
    out: List[Tirage] = []
    lecteur = csv.reader(io.StringIO(txt), delimiter=";")
    entete = None
    for ligne in lecteur:
        if not ligne or not any(c.strip() for c in ligne):
            continue
        if entete is None:
            entete = [c.strip().lower() for c in ligne]
            if "boule1" not in entete:
                rapport.erreurs.append("Ce fichier n'est pas un historique Crescendo (colonne boule1 absente).")
                return []
            continue
        d = dict(zip(entete, ligne))
        try:
            ordre = [int(d[f"boule{i}"]) for i in range(1, 11)]
            jj, mm, aa = (int(x) for x in d["date_de_tirage"].strip().split("/"))
            t = Tirage(id_fdj=int(d["annee_numero_de_tirage"]), date_tirage=date(aa, mm, jj),
                       heure=int(d["heure_de_tirage"].strip()[:2]), numeros=sorted(ordre), ordre=ordre,
                       lettre=d["lettre"].strip().upper(),
                       gagnants=[int(_nombre(d.get(f"nombre_de_gagnant_au_rang{r}", "0"))) for r in range(1, 11)],
                       rapports=[_nombre(d.get(f"rapport_du_rang{r}", "0")) for r in range(1, 11)])
        except (KeyError, ValueError) as e:
            rapport.avertissements.append(f"ligne ignorée ({e})")
            continue
        if (len(set(t.numeros)) != 10 or not all(1 <= n <= 25 for n in t.numeros) or t.lettre not in CF.LETTRES
                or t.heure not in CF.HEURES):
            rapport.avertissements.append(f"tirage {t.id_fdj} ignoré (valeurs incohérentes)")
            continue
        out.append(t)
    rapport.lus = len(out)
    return out


def lire_contenu(contenu: bytes, rapport: Rapport) -> List[Tirage]:
    if contenu[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(contenu)) as z:
            noms = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not noms:
                rapport.erreurs.append("Le zip ne contient aucun fichier CSV.")
                return []
            return lire_csv(_decoder(z.read(noms[0])), rapport)
    return lire_csv(_decoder(contenu), rapport)


def _journaliser(cnx: sqlite3.Connection, r: Rapport) -> None:
    cnx.execute("INSERT INTO cr_imports (source, nb_ajoutes, statut, message) VALUES (?, ?, ?, ?)",
                (r.source, r.ajoutes, r.statut, r.resume()))
    cnx.commit()


def enregistrer(cnx: sqlite3.Connection, tirages: List[Tirage], r: Rapport) -> None:
    avant = cnx.total_changes
    for t in tirages:
        if t.id_fdj > 0:      # le tirage officiel remplace une saisie manuelle du même samedi et de la même heure
            cnx.execute("DELETE FROM cr_tirages WHERE id_fdj < 0 AND date_tirage=? AND heure=?",
                        (t.date_tirage.isoformat(), t.heure))
        vals = [t.id_fdj, t.date_tirage.isoformat(), t.heure, texte(t.numeros), ",".join(map(str, t.ordre)), t.lettre]
        for g, x in zip(t.gagnants, t.rapports):
            vals += [g, x]
        vals.append(r.source)
        place = ",".join("?" * len(vals))
        cols = "id_fdj, date_tirage, heure, numeros, ordre, lettre, " + ", ".join(
            f"g{k}, r{k}" for k in range(1, 11)) + ", source"
        # un tirage déjà connu est remis à jour (les rapports peuvent arriver après les numéros)
        cnx.execute(f"INSERT INTO cr_tirages ({cols}) VALUES ({place}) ON CONFLICT(id_fdj) DO UPDATE SET "
                    + ", ".join(f"g{k}=excluded.g{k}, r{k}=excluded.r{k}" for k in range(1, 11))
                    + " WHERE cr_tirages.r2 IS NULL OR cr_tirages.r2 = 0", vals)
    cnx.commit()
    connus = cnx.total_changes - avant
    r.ajoutes = connus


def nb_tirages(cnx: sqlite3.Connection) -> int:
    return int(cnx.execute("SELECT COUNT(*) FROM cr_tirages").fetchone()[0])


def importer_contenu(cnx: sqlite3.Connection, contenu: bytes, source: str) -> Rapport:
    r = Rapport(source)
    avant = nb_tirages(cnx)
    t = lire_contenu(contenu, r)
    if t:
        enregistrer(cnx, t, r)
    r.ajoutes = nb_tirages(cnx) - avant
    _journaliser(cnx, r)
    return r


def telecharger(url: str = CF.URL_HISTORIQUE, delai: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=delai) as rep:
        return rep.read()


def importer_depuis_fdj(cnx: sqlite3.Connection) -> Rapport:
    try:
        contenu = telecharger()
    except Exception as e:  # réseau coupé, adresse changée...
        r = Rapport("téléchargement FDJ")
        r.erreurs.append(f"Téléchargement impossible ({e}). Tu peux importer le zip à la main depuis "
                         f"{CF.PAGE_HISTORIQUE}.")
        _journaliser(cnx, r)
        return r
    return importer_contenu(cnx, contenu, "téléchargement FDJ")


def dernier(cnx: sqlite3.Connection) -> Optional[datetime]:
    row = cnx.execute("SELECT date_tirage, heure FROM cr_tirages ORDER BY date_tirage DESC, heure DESC LIMIT 1"
                      ).fetchone()
    if not row:
        return None
    return datetime.fromisoformat(row[0]).replace(hour=int(row[1]))


def mise_a_jour_necessaire(cnx: sqlite3.Connection, maintenant: Optional[datetime] = None) -> bool:
    d = dernier(cnx)
    attendu = CF.dernier_tirage_attendu(maintenant)
    return d is None or (attendu is not None and d < attendu)


def mettre_a_jour(cnx: Optional[sqlite3.Connection] = None, forcer: bool = False,
                  maintenant: Optional[datetime] = None) -> List[Rapport]:
    cnx = cnx or connecter()
    out: List[Rapport] = []
    if dernier(cnx) is None and FICHIER_INITIAL.exists():
        out.append(importer_contenu(cnx, FICHIER_INITIAL.read_bytes(), f"fichier fourni {FICHIER_INITIAL.name}"))
    if forcer or mise_a_jour_necessaire(cnx, maintenant):
        out.append(importer_depuis_fdj(cnx))
    return out


def saisir_tirage(cnx: sqlite3.Connection, jour: date, heure: int, numeros, lettre: str) -> Rapport:
    """Saisie à la main d'un tirage (si le fichier FDJ tarde). Les rapports restent vides : les lots fixes
    seront utilisés jusqu'à la prochaine mise à jour."""
    r = Rapport("saisie manuelle")
    nums = sorted(int(n) for n in numeros)
    if len(set(nums)) != 10 or not all(1 <= n <= 25 for n in nums) or lettre not in CF.LETTRES:
        r.erreurs.append("Il faut 10 numéros différents entre 1 et 25 et une lettre S, A, M, E, D ou I.")
        _journaliser(cnx, r)
        return r
    row = cnx.execute("SELECT 1 FROM cr_tirages WHERE date_tirage=? AND heure=?", (jour.isoformat(), heure)).fetchone()
    if row:
        r.avertissements.append("Ce tirage est déjà en base.")
        _journaliser(cnx, r)
        return r
    ident = -int(jour.strftime("%Y%m%d")) * 100 - heure       # identifiant provisoire (négatif)
    t = Tirage(ident, jour, heure, nums, nums, lettre, [0] * 10, [0.0] * 10)
    r.lus = 1
    enregistrer(cnx, [t], r)
    r.ajoutes = 1
    _journaliser(cnx, r)
    return r


def nettoyer_saisies(cnx: sqlite3.Connection) -> None:
    """Supprime une saisie manuelle quand le tirage officiel du même samedi et de la même heure est arrivé."""
    cnx.execute("DELETE FROM cr_tirages WHERE id_fdj < 0 AND EXISTS (SELECT 1 FROM cr_tirages t2 WHERE t2.id_fdj > 0 "
                "AND t2.date_tirage = cr_tirages.date_tirage AND t2.heure = cr_tirages.heure)")
    cnx.commit()


def journal(cnx: sqlite3.Connection, limite: int = 30) -> list:
    return cnx.execute("SELECT * FROM cr_imports ORDER BY id DESC LIMIT ?", (limite,)).fetchall()


def main(args: List[str]) -> int:
    cnx = connecter()
    if "--fichier" in args:
        p = Path(args[args.index("--fichier") + 1])
        rapports = [importer_contenu(cnx, p.read_bytes(), f"fichier {p.name}")]
    else:
        rapports = mettre_a_jour(cnx, forcer="--forcer" in args)
    for r in rapports:
        print(r.resume())
    d = dernier(cnx)
    print(f"Dernier tirage en base : {d:%d/%m/%Y %Hh}" if d else "Base vide")
    return 1 if any(r.statut == "erreur" for r in rapports) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
