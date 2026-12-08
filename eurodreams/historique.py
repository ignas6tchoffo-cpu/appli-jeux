"""Import de l'historique EuroDreams, contrôles et mise à jour automatique.

Sources :
  - le fichier zip officiel de la FDJ (téléchargé automatiquement, adresse dans config/eurodreams.yaml) ;
  - un fichier zip ou CSV FDJ choisi par l'utilisateur ;
  - un fichier texte « AAAA-MM-JJ n1 n2 n3 n4 n5 n6 dream » (amorçage ou recoupement) ;
  - la saisie manuelle d'un tirage.

Contrôles (section 4 du cahier des charges) : 6 numéros distincts de 1 à 40, un N°Dream de 1 à 5,
une seule ligne par date, uniquement des lundis et des jeudis, aucune date manquante.
Si un contrôle échoue, l'import est refusé en entier (rien n'est enregistré).

En ligne de commande (depuis le dossier application) :
  python3 -m eurodreams.historique              mise à jour si un nouveau tirage est attendu
  python3 -m eurodreams.historique --forcer     téléchargement immédiat
  python3 -m eurodreams.historique --fichier chemin/vers/fichier.zip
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

from .config import RACINE, ReglesED, charger_regles
from .db import COLONNES_GAINS, connecter, masque, texte

FICHIER_INITIAL = RACINE / "donnees_initiales" / "eurodreams_fdj_202311.zip"
AGENT = "Mozilla/5.0 (Macintosh) AppliKenoPerso/1.0"
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


@dataclass
class TirageED:
    date_tirage: date
    numeros: list[int]
    dream: int
    numero_tirage: int | None = None
    gains: dict[str, float | int | None] = field(default_factory=dict)


@dataclass
class Rapport:
    source: str
    lus: int = 0
    ajoutes: int = 0
    deja_presents: int = 0
    corriges: int = 0
    gains_completes: int = 0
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
        if self.corriges:
            lignes.append(f"Tirages corrigés d'après le fichier FDJ : {self.corriges}")
        if self.gains_completes:
            lignes.append(f"Gains complétés : {self.gains_completes} tirage(s)")
        if self.erreurs:
            lignes.append("Import refusé : rien n'a été enregistré.")
        lignes += [f"Avertissement : {a}" for a in self.avertissements]
        lignes += [f"Erreur : {e}" for e in self.erreurs[:20]]
        if len(self.erreurs) > 20:
            lignes.append(f"... et {len(self.erreurs) - 20} autre(s) erreur(s)")
        return "\n".join(lignes)


# --- lecture ---------------------------------------------------------------------

def _date(txt: str) -> date:
    txt = txt.strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%Y%m%d", "%d/%m/%y"):
        try:
            return datetime.strptime(txt, fmt).date()
        except ValueError:
            pass
    raise ValueError(f"date illisible {txt!r}")


def _nombre(txt) -> float | None:
    txt = (txt or "").strip().replace(" ", "").replace(" ", "")
    if not txt:
        return None
    return float(txt.replace(",", "."))


def _entier(txt) -> int | None:
    v = _nombre(txt)
    return None if v is None else int(v)


def lire_csv(txt: str, rapport: Rapport) -> list[TirageED]:
    lecteur = csv.DictReader(io.StringIO(txt), delimiter=";")
    colonnes = lecteur.fieldnames or []
    attendues = ["date_de_tirage", "numero_dream"] + [f"boule_{i}" for i in range(1, 7)]
    manquantes = [c for c in attendues if c not in colonnes]
    if manquantes:
        rapport.erreurs.append(f"Colonnes absentes du fichier FDJ : {', '.join(manquantes)}")
        return []
    tirages = []
    for n_ligne, l in enumerate(lecteur, start=2):
        try:
            d = _date(l["date_de_tirage"])
            nums = [int(l[f"boule_{i}"]) for i in range(1, 7)]
            dream = int(l["numero_dream"])
            gains: dict[str, float | int | None] = {}
            for r in range(1, 7):
                base = f"Euro_Dreams"
                gains[f"g{r}_fr"] = _entier(l.get(f"nombre_de_gagnant_au_rang{r}_{base}_en_france"))
                gains[f"g{r}_eu"] = _entier(l.get(f"nombre_de_gagnant_au_rang{r}_{base}_en_europe"))
                gains[f"r{r}"] = _nombre(l.get(f"rapport_du_rang{r}_{base}"))
            gains["codes_gagnants"] = _entier(l.get("nombre_de_codes_gagnants"))
            gains["rapport_codes"] = _nombre(l.get("rapport_codes_gagnants"))
            num = (l.get("annee_numero_de_tirage") or "").strip()
            tirages.append(TirageED(d, nums, dream, int(num) if num.isdigit() else None, gains))
        except (ValueError, KeyError, TypeError) as e:
            rapport.erreurs.append(f"Ligne {n_ligne} illisible : {e}")
    return tirages


def lire_texte(txt: str, rapport: Rapport) -> list[TirageED]:
    """Format « AAAA-MM-JJ n1 n2 n3 n4 n5 n6 dream », une ligne par tirage."""
    tirages = []
    for n_ligne, l in enumerate(txt.splitlines(), start=1):
        l = l.strip()
        if not l or l.startswith("#"):
            continue
        p = l.replace(";", " ").replace(",", " ").split()
        try:
            if len(p) != 8:
                raise ValueError("8 valeurs attendues (date, 6 numéros, N°Dream)")
            tirages.append(TirageED(_date(p[0]), [int(x) for x in p[1:7]], int(p[7])))
        except ValueError as e:
            rapport.erreurs.append(f"Ligne {n_ligne} illisible : {e}")
    return tirages


def lire_fichier(contenu: bytes, nom: str, rapport: Rapport) -> list[TirageED]:
    """Zip FDJ, CSV FDJ ou fichier texte d'amorçage."""
    if zipfile.is_zipfile(io.BytesIO(contenu)):
        tirages = []
        with zipfile.ZipFile(io.BytesIO(contenu)) as z:
            noms = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not noms:
                rapport.erreurs.append(f"Aucun fichier CSV dans {nom}")
            for n in noms:
                tirages += lire_csv(z.read(n).decode("utf-8-sig", errors="replace"), rapport)
        return tirages
    txt = contenu.decode("utf-8-sig", errors="replace")
    premiere = txt.lstrip().split("\n", 1)[0]
    if "date_de_tirage" in premiere:
        return lire_csv(txt, rapport)
    return lire_texte(txt, rapport)


# --- contrôles ----------------------------------------------------------------------

def controler(tirages: list[TirageED], regles: ReglesED, rapport: Rapport,
              existantes: set[date] | None = None, verifier_trous: bool = True) -> None:
    """Ajoute une erreur au rapport pour chaque contrôle qui échoue."""
    vus: dict[date, TirageED] = {}
    for t in tirages:
        d = t.date_tirage
        lib = f"{d:%d/%m/%Y}"
        if len(t.numeros) != regles.numeros_tires or len(set(t.numeros)) != regles.numeros_tires:
            rapport.erreurs.append(f"{lib} : il faut {regles.numeros_tires} numéros distincts ({t.numeros})")
        elif any(not 1 <= n <= regles.numeros_total for n in t.numeros):
            rapport.erreurs.append(f"{lib} : numéro hors de 1 à {regles.numeros_total} ({t.numeros})")
        if not 1 <= t.dream <= regles.dreams_total:
            rapport.erreurs.append(f"{lib} : N°Dream {t.dream} hors de 1 à {regles.dreams_total}")
        if not regles.est_jour_de_tirage(d):
            rapport.erreurs.append(f"{lib} : un {JOURS[d.weekday()]} n'est pas un jour de tirage")
        if d < regles.date_debut:
            rapport.erreurs.append(f"{lib} : avant le premier tirage du {regles.date_debut:%d/%m/%Y}")
        if d in vus:
            rapport.erreurs.append(f"{lib} : plusieurs lignes pour la même date")
        vus[d] = t
    if verifier_trous and (vus or existantes):
        toutes = set(vus) | (existantes or set())
        attendues = regles.jours_de_tirage(regles.date_debut, max(toutes))
        manquantes = [d for d in attendues if d not in toutes]
        if manquantes:
            liste = ", ".join(f"{d:%d/%m/%Y}" for d in manquantes[:10])
            rapport.erreurs.append(f"{len(manquantes)} date(s) de tirage manquante(s) : {liste}"
                                   + ("..." if len(manquantes) > 10 else ""))


# --- enregistrement --------------------------------------------------------------------

def _dates_en_base(cnx: sqlite3.Connection) -> set[date]:
    return {date.fromisoformat(r[0]) for r in cnx.execute("SELECT date_tirage FROM ed_tirages")}


def _journaliser(cnx: sqlite3.Connection, rapport: Rapport) -> None:
    message = "\n".join(rapport.avertissements + rapport.erreurs)[:4000] or None
    with cnx:
        cnx.execute("INSERT INTO ed_imports(source, nb_ajoutes, statut, message) VALUES (?,?,?,?)",
                    (rapport.source, rapport.ajoutes, rapport.statut, message))


def enregistrer(cnx: sqlite3.Connection, tirages: list[TirageED], rapport: Rapport,
                officiel: bool = True) -> None:
    """Enregistre des tirages déjà contrôlés. Un fichier FDJ (officiel) corrige la base en cas de
    différence ; un autre fichier ne la modifie jamais (simple avertissement)."""
    cols = ", ".join(COLONNES_GAINS)
    trous = ", ".join("?" for _ in COLONNES_GAINS)
    for t in tirages:
        rapport.lus += 1
        cle = t.date_tirage.isoformat()
        g = [t.gains.get(c) for c in COLONNES_GAINS]
        ex = cnx.execute("SELECT numeros, dream, r3, g1_fr FROM ed_tirages WHERE date_tirage = ?",
                         (cle,)).fetchone()
        if ex is None:
            cnx.execute(f"INSERT INTO ed_tirages(date_tirage, numero_tirage, numeros, masque, dream, {cols}, "
                        f"source) VALUES (?,?,?,?,?,{trous},?)",
                        (cle, t.numero_tirage, texte(t.numeros), masque(t.numeros), t.dream, *g, rapport.source))
            rapport.ajoutes += 1
            continue
        rapport.deja_presents += 1
        different = ex["numeros"] != texte(t.numeros) or ex["dream"] != t.dream
        if different:
            if officiel:
                cnx.execute("UPDATE ed_tirages SET numeros=?, masque=?, dream=?, source=? WHERE date_tirage=?",
                            (texte(t.numeros), masque(t.numeros), t.dream, rapport.source, cle))
                rapport.corriges += 1
                rapport.avertissements.append(
                    f"Le tirage du {t.date_tirage:%d/%m/%Y} en base différait du fichier FDJ : corrigé")
            else:
                rapport.avertissements.append(
                    f"Le tirage du {t.date_tirage:%d/%m/%Y} en base diffère de ce fichier : base conservée")
        # gains manquants en base (tirage saisi à la main, fichier sans gagnants en France...) : on complète
        if officiel and any(v is not None for v in g):
            sets = ", ".join(f"{c} = COALESCE(?, {c})" for c in COLONNES_GAINS)
            cnx.execute(f"UPDATE ed_tirages SET {sets} WHERE date_tirage = ?", (*g, cle))
            if ex["r3"] is None or (ex["g1_fr"] is None and t.gains.get("g1_fr") is not None):
                rapport.gains_completes += 1


def importer_tirages(cnx: sqlite3.Connection, tirages: list[TirageED], rapport: Rapport,
                     regles: ReglesED | None = None, officiel: bool = True) -> Rapport:
    regles = regles or charger_regles()
    if not rapport.erreurs:
        if not tirages:
            rapport.erreurs.append("Aucun tirage trouvé dans le fichier")
        else:
            controler(tirages, regles, rapport, _dates_en_base(cnx))
    if not rapport.erreurs:
        try:
            with cnx:
                enregistrer(cnx, tirages, rapport, officiel)
        except sqlite3.Error as e:
            rapport.erreurs.append(f"Erreur de la base : {e}")
            rapport.ajoutes = 0
    _journaliser(cnx, rapport)
    return rapport


def importer_contenu(cnx: sqlite3.Connection, contenu: bytes, source: str,
                     regles: ReglesED | None = None) -> Rapport:
    rapport = Rapport(source)
    tirages = lire_fichier(contenu, source, rapport)
    officiel = zipfile.is_zipfile(io.BytesIO(contenu)) or b"date_de_tirage" in contenu[:2000]
    return importer_tirages(cnx, tirages, rapport, regles, officiel)


def importer_fichier(cnx: sqlite3.Connection, chemin: Path | str, regles: ReglesED | None = None) -> Rapport:
    chemin = Path(chemin)
    return importer_contenu(cnx, chemin.read_bytes(), f"fichier {chemin.name}", regles)


def telecharger(url: str, delai: int = 30) -> bytes:
    requete = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(requete, timeout=delai) as reponse:
        return reponse.read()


def importer_depuis_fdj(cnx: sqlite3.Connection, regles: ReglesED | None = None) -> Rapport:
    regles = regles or charger_regles()
    url = regles.brut["historique"]["url_zip"]
    try:
        contenu = telecharger(url)
    except Exception as e:  # réseau coupé, site FDJ indisponible, adresse changée...
        rapport = Rapport("téléchargement FDJ")
        rapport.erreurs.append(
            f"Téléchargement impossible ({e}). Vous pouvez importer le fichier à la main depuis "
            f"{regles.brut['historique']['page']} ou saisir le tirage.")
        _journaliser(cnx, rapport)
        return rapport
    return importer_contenu(cnx, contenu, "téléchargement FDJ", regles)


def saisir_tirage(cnx: sqlite3.Connection, jour: date, numeros, dream: int,
                  regles: ReglesED | None = None) -> Rapport:
    """Saisie manuelle d'un tirage (si le téléchargement ne marche pas)."""
    regles = regles or charger_regles()
    rapport = Rapport("saisie manuelle")
    try:
        t = TirageED(jour, [int(n) for n in numeros], int(dream))
    except (TypeError, ValueError) as e:
        rapport.erreurs.append(str(e))
        _journaliser(cnx, rapport)
        return rapport
    if jour.isoformat() in {d.isoformat() for d in _dates_en_base(cnx)}:
        rapport.erreurs.append(f"Le tirage du {jour:%d/%m/%Y} est déjà en base")
        _journaliser(cnx, rapport)
        return rapport
    return importer_tirages(cnx, [t], rapport, regles, officiel=False)


def comparer(cnx: sqlite3.Connection, contenu: bytes, nom: str) -> dict:
    """Compare ligne à ligne un fichier (amorçage ou recoupement) avec les tirages en base,
    qui viennent du fichier FDJ. Rien n'est modifié."""
    rapport = Rapport(nom)
    tirages = lire_fichier(contenu, nom, rapport)
    base = {r["date_tirage"]: (r["numeros"], r["dream"])
            for r in cnx.execute("SELECT date_tirage, numeros, dream FROM ed_tirages")}
    differences, absents_base = [], []
    fichier = set()
    for t in tirages:
        cle = t.date_tirage.isoformat()
        fichier.add(cle)
        if cle not in base:
            absents_base.append(t.date_tirage)
        elif base[cle] != (texte(t.numeros), t.dream):
            differences.append((t.date_tirage, base[cle], (texte(t.numeros), t.dream)))
    absents_fichier = sorted(date.fromisoformat(d) for d in set(base) - fichier)
    return {"lus": len(tirages), "identiques": len(tirages) - len(differences) - len(absents_base),
            "differences": differences, "absents_base": absents_base, "absents_fichier": absents_fichier,
            "erreurs": rapport.erreurs}


# --- mise à jour automatique -------------------------------------------------------------

def dernier_tirage(cnx: sqlite3.Connection) -> date | None:
    r = cnx.execute("SELECT MAX(date_tirage) FROM ed_tirages").fetchone()[0]
    return date.fromisoformat(r) if r else None


def tirage_attendu(maintenant: datetime, regles: ReglesED) -> date:
    """Date du dernier tirage dont les résultats devraient être publiés (lundi ou jeudi, après 22h)."""
    h = time.fromisoformat(regles.heure_resultats)
    j = maintenant.date()
    if not (regles.est_jour_de_tirage(j) and maintenant.time() >= h):
        j -= timedelta(days=1)
        while not regles.est_jour_de_tirage(j):
            j -= timedelta(days=1)
    return j


def mise_a_jour_necessaire(cnx: sqlite3.Connection, regles: ReglesED,
                           maintenant: datetime | None = None) -> bool:
    dernier = dernier_tirage(cnx)
    return dernier is None or dernier < tirage_attendu(maintenant or datetime.now(), regles)


def mettre_a_jour(cnx: sqlite3.Connection | None = None, forcer: bool = False,
                  maintenant: datetime | None = None) -> Rapport | None:
    """À l'ouverture de l'application, ou les lundis et jeudis après 22h.
    Base vide : charge d'abord le fichier fourni avec l'application. None si rien à faire."""
    regles = charger_regles()
    cnx = cnx or connecter()
    if dernier_tirage(cnx) is None and FICHIER_INITIAL.exists():
        importer_fichier(cnx, FICHIER_INITIAL, regles)
    if not forcer and not mise_a_jour_necessaire(cnx, regles, maintenant):
        return None
    return importer_depuis_fdj(cnx, regles)


def journal(cnx: sqlite3.Connection, limite: int = 30) -> list[sqlite3.Row]:
    return cnx.execute("SELECT * FROM ed_imports ORDER BY id DESC LIMIT ?", (limite,)).fetchall()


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
    d = dernier_tirage(cnx)
    print(f"Dernier tirage en base : {d:%d/%m/%Y}" if d else "Base vide")
    return 1 if rapport.statut == "erreur" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
