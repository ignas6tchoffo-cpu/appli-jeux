"""Import de l'historique des tirages et mise à jour automatique.

Sources possibles :
  - le fichier zip officiel de la FDJ (téléchargé automatiquement, adresse dans config/regles.yaml) ;
  - un fichier zip ou CSV FDJ choisi par l'utilisateur ;
  - une saisie manuelle d'un tirage.

Utilisation en ligne de commande (depuis le dossier application) :
  python3 -m keno.historique              mise à jour si un nouveau tirage est attendu
  python3 -m keno.historique --forcer     téléchargement immédiat
  python3 -m keno.historique --fichier chemin/vers/fichier.zip
"""
from __future__ import annotations

import csv
import io
import sqlite3
import sys
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path

from .config import RACINE, Regles, charger_regles
from .db import connecter, masque, texte_numeros, valider_tirage

FICHIER_INITIAL = RACINE / "donnees_initiales" / "keno_fdj_202511.zip"
AGENT = "Mozilla/5.0 (Macintosh) AppliKenoPerso/1.0"


@dataclass
class Tirage:
    date_tirage: date
    numeros: list[int]
    multiplicateur: int
    numero_tirage: int | None = None
    numero7: str | None = None


@dataclass
class Rapport:
    source: str
    lus: int = 0
    ajoutes: int = 0
    deja_presents: int = 0
    avertissements: list[str] = field(default_factory=list)
    erreurs: list[str] = field(default_factory=list)

    @property
    def statut(self) -> str:
        if self.erreurs:
            return "erreur"
        return "avertissement" if self.avertissements else "ok"

    def resume(self) -> str:
        lignes = [f"Source : {self.source}",
                  f"Tirages lus : {self.lus}, ajoutés : {self.ajoutes}, déjà présents : {self.deja_presents}"]
        lignes += [f"Avertissement : {a}" for a in self.avertissements]
        lignes += [f"Erreur : {e}" for e in self.erreurs]
        return "\n".join(lignes)


# --- lecture des fichiers FDJ ---------------------------------------------

def _date_fdj(texte: str) -> date:
    texte = texte.strip()
    for fmt in ("%d/%m/%Y", "%Y%m%d", "%Y-%m-%d", "%d/%m/%y"):
        try:
            return datetime.strptime(texte, fmt).date()
        except ValueError:
            pass
    raise ValueError(f"Date illisible : {texte!r}")


def lire_csv(texte: str, regles: Regles, rapport: Rapport) -> list[Tirage]:
    """Lit un CSV FDJ (séparateur ;) et garde les tirages de la formule 56 numéros."""
    debut = date.fromisoformat(regles.date_debut)
    tires = regles.numeros_tires
    lecteur = csv.DictReader(io.StringIO(texte), delimiter=";")
    colonnes = lecteur.fieldnames or []
    attendues = ["date_de_tirage", "multiplicateur"] + [f"boule{i}" for i in range(1, tires + 1)]
    manquantes = [c for c in attendues if c not in colonnes]
    if manquantes:
        rapport.erreurs.append(f"Colonnes absentes du fichier FDJ : {', '.join(manquantes)}")
        return []
    tirages = []
    for n_ligne, ligne in enumerate(lecteur, start=2):
        try:
            d = _date_fdj(ligne["date_de_tirage"])
            if d < debut:
                continue
            nums = valider_tirage([ligne[f"boule{i}"] for i in range(1, tires + 1)],
                                  regles.numeros_total, tires)
            mult = int(ligne["multiplicateur"])
            if mult not in regles.valeurs_multiplicateur:
                raise ValueError(f"multiplicateur {mult} inconnu")
            num = ligne.get("annee_numero_de_tirage")
            tirages.append(Tirage(d, nums, mult, int(num) if num and num.strip().isdigit() else None,
                                  (ligne.get("numero_7") or "").strip() or None))
        except (ValueError, KeyError, TypeError) as e:
            rapport.erreurs.append(f"Ligne {n_ligne} rejetée : {e}")
    return tirages


def lire_fichier(contenu: bytes, nom: str, regles: Regles, rapport: Rapport) -> list[Tirage]:
    """Accepte un zip FDJ (un ou plusieurs CSV) ou un CSV seul."""
    if zipfile.is_zipfile(io.BytesIO(contenu)):
        tirages = []
        with zipfile.ZipFile(io.BytesIO(contenu)) as z:
            noms = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not noms:
                rapport.erreurs.append(f"Aucun fichier CSV dans {nom}")
            for n in noms:
                tirages += lire_csv(z.read(n).decode("utf-8-sig", errors="replace"), regles, rapport)
        return tirages
    return lire_csv(contenu.decode("utf-8-sig", errors="replace"), regles, rapport)


# --- enregistrement --------------------------------------------------------

def enregistrer(cnx: sqlite3.Connection, tirages: list[Tirage], rapport: Rapport) -> None:
    vus: dict[date, Tirage] = {}
    for t in tirages:
        rapport.lus += 1
        if t.date_tirage in vus:
            if vus[t.date_tirage].numeros != t.numeros:
                rapport.erreurs.append(f"Deux tirages différents pour le {t.date_tirage:%d/%m/%Y}")
            continue
        vus[t.date_tirage] = t
        existant = cnx.execute("SELECT numeros, multiplicateur FROM tirages WHERE date_tirage = ?",
                               (t.date_tirage.isoformat(),)).fetchone()
        if existant:
            rapport.deja_presents += 1
            if existant["numeros"] != texte_numeros(t.numeros) or existant["multiplicateur"] != t.multiplicateur:
                rapport.avertissements.append(
                    f"Le tirage du {t.date_tirage:%d/%m/%Y} déjà en base diffère du fichier : base conservée")
            continue
        cnx.execute(
            "INSERT INTO tirages(date_tirage, numero_tirage, numeros, masque, multiplicateur, numero7, source)"
            " VALUES (?,?,?,?,?,?,?)",
            (t.date_tirage.isoformat(), t.numero_tirage, texte_numeros(t.numeros), masque(t.numeros),
             t.multiplicateur, t.numero7, rapport.source))
        rapport.ajoutes += 1


def dates_manquantes(cnx: sqlite3.Connection, regles: Regles) -> list[date]:
    """Jours sans tirage entre le début de la formule et le dernier tirage connu."""
    dates = {date.fromisoformat(r[0]) for r in cnx.execute("SELECT date_tirage FROM tirages")}
    if not dates:
        return []
    jour, fin, manquants = date.fromisoformat(regles.date_debut), max(dates), []
    while jour <= fin:
        if jour not in dates:
            manquants.append(jour)
        jour += timedelta(days=1)
    return manquants


def _journaliser(cnx: sqlite3.Connection, rapport: Rapport) -> None:
    message = "\n".join(rapport.avertissements + rapport.erreurs)[:4000] or None
    cnx.execute("INSERT INTO imports(source, nb_ajoutes, statut, message) VALUES (?,?,?,?)",
                (rapport.source, rapport.ajoutes, rapport.statut, message))


def importer_contenu(cnx: sqlite3.Connection, contenu: bytes, source: str,
                     regles: Regles | None = None) -> Rapport:
    regles = regles or charger_regles()
    rapport = Rapport(source)
    tirages = lire_fichier(contenu, source, regles, rapport)
    with cnx:
        enregistrer(cnx, tirages, rapport)
        manquants = dates_manquantes(cnx, regles)
        if manquants:
            liste = ", ".join(f"{d:%d/%m/%Y}" for d in manquants[:10])
            suite = "..." if len(manquants) > 10 else ""
            # Un tirage peut être reporté ou supprimé (règlement art. 7.4 et 9.4) : on avertit sans bloquer.
            rapport.avertissements.append(f"{len(manquants)} jour(s) sans tirage en base : {liste}{suite}")
        _journaliser(cnx, rapport)
    return rapport


def importer_fichier(cnx: sqlite3.Connection, chemin: Path | str,
                     regles: Regles | None = None) -> Rapport:
    chemin = Path(chemin)
    return importer_contenu(cnx, chemin.read_bytes(), f"fichier {chemin.name}", regles)


def telecharger(url: str, delai: int = 30) -> bytes:
    requete = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(requete, timeout=delai) as reponse:
        return reponse.read()


def importer_depuis_fdj(cnx: sqlite3.Connection, regles: Regles | None = None) -> Rapport:
    regles = regles or charger_regles()
    url = regles.brut["historique"]["url_zip"]
    try:
        contenu = telecharger(url)
    except Exception as e:  # réseau coupé, site FDJ indisponible, adresse changée...
        rapport = Rapport("téléchargement FDJ")
        rapport.erreurs.append(
            f"Téléchargement impossible ({e}). Vous pouvez importer le fichier à la main "
            f"depuis {regles.brut['historique']['page']}")
        with cnx:
            _journaliser(cnx, rapport)
        return rapport
    return importer_contenu(cnx, contenu, "téléchargement FDJ", regles)


def saisir_tirage(cnx: sqlite3.Connection, jour: date, numeros, multiplicateur: int,
                  regles: Regles | None = None) -> Rapport:
    """Saisie manuelle d'un tirage (si le téléchargement ne marche pas)."""
    regles = regles or charger_regles()
    rapport = Rapport("saisie manuelle")
    try:
        nums = valider_tirage(numeros, regles.numeros_total, regles.numeros_tires)
        if multiplicateur not in regles.valeurs_multiplicateur:
            raise ValueError(f"Multiplicateur {multiplicateur} inconnu")
    except ValueError as e:
        rapport.erreurs.append(str(e))
        return rapport
    with cnx:
        enregistrer(cnx, [Tirage(jour, nums, multiplicateur)], rapport)
        _journaliser(cnx, rapport)
    return rapport


# --- mise à jour automatique -----------------------------------------------

def dernier_tirage(cnx: sqlite3.Connection) -> date | None:
    r = cnx.execute("SELECT MAX(date_tirage) FROM tirages").fetchone()[0]
    return date.fromisoformat(r) if r else None


def tirage_attendu(maintenant: datetime, regles: Regles) -> date:
    """Date du dernier tirage dont les résultats devraient être publiés."""
    h = time.fromisoformat(regles.heure_resultats)
    return maintenant.date() if maintenant.time() >= h else maintenant.date() - timedelta(days=1)


def mise_a_jour_necessaire(cnx: sqlite3.Connection, regles: Regles,
                           maintenant: datetime | None = None) -> bool:
    dernier = dernier_tirage(cnx)
    return dernier is None or dernier < tirage_attendu(maintenant or datetime.now(), regles)


def mettre_a_jour(cnx: sqlite3.Connection | None = None, forcer: bool = False,
                  maintenant: datetime | None = None) -> Rapport | None:
    """À appeler à l'ouverture de l'application ou chaque soir après 21h.

    Base vide : charge d'abord le fichier fourni avec l'application, puis télécharge la suite.
    Retourne None si rien n'était à faire.
    """
    regles = charger_regles()
    cnx = cnx or connecter()
    if dernier_tirage(cnx) is None and FICHIER_INITIAL.exists():
        importer_fichier(cnx, FICHIER_INITIAL, regles)
    if not forcer and not mise_a_jour_necessaire(cnx, regles, maintenant):
        return None
    return importer_depuis_fdj(cnx, regles)


def main(args: list[str]) -> int:
    cnx = connecter()
    if "--fichier" in args:
        rapport = importer_fichier(cnx, args[args.index("--fichier") + 1])
    else:
        rapport = mettre_a_jour(cnx, forcer="--forcer" in args)
    if rapport is None:
        print(f"Déjà à jour (dernier tirage : {dernier_tirage(cnx):%d/%m/%Y}).")
        return 0
    print(rapport.resume())
    print(f"Dernier tirage en base : {dernier_tirage(cnx):%d/%m/%Y}" if dernier_tirage(cnx) else "Base vide")
    return 1 if rapport.statut == "erreur" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
