"""Import de l'historique du Loto, contrôles et mise à jour automatique.

Sources :
  - les fichiers zip officiels de la FDJ (adresses dans config/loto.yaml) : 4 fichiers pour le format actuel
    (06/10/2008 à aujourd'hui), 1 pour l'ancien format (1976-2008), et les archives Super Loto et Grand Loto ;
    le dernier fichier est remis à jour par la FDJ après chaque tirage ;
  - un fichier zip ou CSV FDJ choisi par l'utilisateur ;
  - le fichier fourni avec l'application (donnees_initiales/loto_tirages_2008_2026.csv), chargé quand la base
    est vide, puis recoupé avec les fichiers FDJ (la FDJ fait foi en cas de différence) ;
  - la saisie manuelle d'un tirage.

Les colonnes changent d'un fichier FDJ à l'autre (6 rangs avant mars 2017, 9 rangs ensuite, colonnes du
2nd tirage depuis novembre 2019, 6 numéros + complémentaire avant octobre 2008, dates JJ/MM/AAAA ou AAAAMMJJ) :
l'import les cherche par leur nom et refuse un format qu'il ne reconnaît pas.

Contrôles (section 3 du cahier des charges) : 5 numéros distincts de 1 à 49, Chance de 1 à 10, une seule ligne
par date et par type. Un numéro hors limites fait refuser l'import en entier (rien n'est enregistré).
Le calendrier (lundi, mercredi, samedi) et les dates manquantes sont vérifiés : les exceptions sont LISTÉES
dans le rapport, pas corrigées.

En ligne de commande (depuis le dossier application) :
  python3 -m loto.historique              mise à jour si un nouveau tirage est attendu
  python3 -m loto.historique --forcer     téléchargement immédiat du dernier fichier
  python3 -m loto.historique --complet    téléchargement de tous les fichiers FDJ
  python3 -m loto.historique --fichier chemin/vers/fichier.zip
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
from typing import Dict, List, Optional

from .config import RACINE, ReglesLoto, charger_regles
from .db import COLONNES_GAINS, RANGS, RANGS_SECOND, connecter, texte

FICHIER_INITIAL = RACINE / "donnees_initiales" / "loto_tirages_2008_2026.csv"
AGENT = "Mozilla/5.0 (Macintosh) AppliKenoPerso/1.0"
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
TYPES = {"normal": "Loto", "super": "Super Loto", "grand": "Grand Loto", "ancien": "Loto ancien format (6/49)"}


@dataclass
class TirageLoto:
    date_tirage: date
    numeros: List[int]
    chance: Optional[int] = None
    type: str = "normal"
    rang_tirage: int = 1
    complementaire: Optional[int] = None
    second: List[int] = field(default_factory=list)
    identifiant: Optional[str] = None
    gains: Dict[str, Optional[float]] = field(default_factory=dict)

    @property
    def format(self) -> str:
        return "6/49" if len(self.numeros) == 6 else "5/49"

    @property
    def cle(self) -> tuple:
        return (self.date_tirage.isoformat(), self.type, self.rang_tirage)


@dataclass
class Rapport:
    source: str
    lus: int = 0
    ajoutes: int = 0
    deja_presents: int = 0
    corriges: int = 0
    gains_completes: int = 0
    avertissements: List[str] = field(default_factory=list)
    erreurs: List[str] = field(default_factory=list)
    exceptions_calendrier: List[str] = field(default_factory=list)

    @property
    def statut(self) -> str:
        if self.erreurs:
            return "erreur"
        return "avertissement" if (self.avertissements or self.exceptions_calendrier) else "ok"

    def resume(self) -> str:
        lignes = [f"Source : {self.source}",
                  f"Tirages lus : {self.lus}, ajoutés : {self.ajoutes}, déjà présents : {self.deja_presents}"]
        if self.corriges:
            lignes.append(f"Tirages corrigés d'après le fichier FDJ : {self.corriges}")
        if self.gains_completes:
            lignes.append(f"Gains complétés : {self.gains_completes} tirage(s)")
        if self.erreurs:
            lignes.append("Import refusé : rien n'a été enregistré.")
        lignes += [f"Calendrier : {a}" for a in self.exceptions_calendrier[:15]]
        if len(self.exceptions_calendrier) > 15:
            lignes.append(f"... et {len(self.exceptions_calendrier) - 15} autre(s) exception(s) de calendrier")
        lignes += [f"Avertissement : {a}" for a in self.avertissements[:20]]
        if len(self.avertissements) > 20:
            lignes.append(f"... et {len(self.avertissements) - 20} autre(s) avertissement(s)")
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


def _nombre(txt) -> Optional[float]:
    txt = (txt or "").strip().replace(" ", "").replace(" ", "").replace(" ", "")
    if not txt:
        return None
    try:
        return float(txt.replace(",", "."))
    except ValueError:
        return None


def _entier(txt) -> Optional[int]:
    v = _nombre(txt)
    return None if v is None else int(v)


def _decoder(contenu: bytes) -> str:
    try:
        return contenu.decode("utf-8-sig")
    except UnicodeDecodeError:
        return contenu.decode("latin-1")


def lire_csv(txt: str, rapport: Rapport, type_fichier: Optional[str] = None) -> List[TirageLoto]:
    """Fichier CSV FDJ (« ; »). type_fichier : normal, super, grand, ancien ; None = deviné (6 numéros → ancien,
    sinon normal)."""
    lecteur = csv.DictReader(io.StringIO(txt), delimiter=";")
    colonnes = [(c or "").strip().lower() for c in (lecteur.fieldnames or [])]
    attendues = ["date_de_tirage"] + [f"boule_{i}" for i in range(1, 6)]
    manquantes = [c for c in attendues if c not in colonnes]
    six = "boule_6" in colonnes
    if not manquantes and not six and "numero_chance" not in colonnes:
        manquantes.append("numero_chance")
    if manquantes:
        rapport.erreurs.append("Format de fichier non reconnu : colonnes absentes "
                               f"({', '.join(manquantes)}). Ce n'est pas un fichier Loto FDJ.")
        return []
    typ = type_fichier or ("ancien" if six else "normal")
    if six and typ == "normal":
        typ = "ancien"
    tirages = []
    for n_ligne, brute in enumerate(lecteur, start=2):
        l = {(k or "").strip().lower(): (v or "").strip() for k, v in brute.items() if k is not None}
        if not any(l.values()):
            continue
        try:
            d = _date(l["date_de_tirage"])
            if six:
                nums = [int(l[f"boule_{i}"]) for i in range(1, 7)]
                comp = _entier(l.get("boule_complementaire"))
                ch = None
                rt = _entier(l.get("1er_ou_2eme_tirage")) or 1
            else:
                nums = [int(l[f"boule_{i}"]) for i in range(1, 6)]
                ch = int(l["numero_chance"])
                comp, rt = None, 1
            second = []
            if l.get("boule_1_second_tirage"):
                second = [int(l[f"boule_{i}_second_tirage"]) for i in range(1, 6)]
            gains: Dict[str, Optional[float]] = {}
            for r in RANGS:
                g, rap = l.get(f"nombre_de_gagnant_au_rang{r}"), l.get(f"rapport_du_rang{r}")
                if g is not None or rap is not None:
                    gains[f"g{r}"], gains[f"r{r}"] = _entier(g), _nombre(rap)
            for r in RANGS_SECOND:
                g = l.get(f"nombre_de_gagnant_au_rang_{r}_second_tirage") or l.get(
                    f"nombre_de_gagnant_au_rang{r}_second_tirage")
                rap = l.get(f"rapport_du_rang{r}_second_tirage")
                if g is not None or rap is not None:
                    gains[f"s{r}_g"], gains[f"s{r}_r"] = _entier(g), _nombre(rap)
            ident = (l.get("annee_numero_de_tirage") or "").strip() or None
            tirages.append(TirageLoto(d, sorted(nums), ch, typ, rt, comp, sorted(second), ident, gains))
        except (ValueError, KeyError, TypeError) as e:
            rapport.erreurs.append(f"Ligne {n_ligne} illisible : {e}")
    return tirages


def lire_texte(txt: str, rapport: Rapport) -> List[TirageLoto]:
    """Fichier fourni avec l'application : « date;n1,n2,n3,n4,n5;chance;s1,s2,s3,s4,s5 » (2nd tirage facultatif),
    ou « AAAA-MM-JJ n1 n2 n3 n4 n5 chance »."""
    tirages = []
    for n_ligne, l in enumerate(txt.splitlines(), start=1):
        l = l.strip()
        if not l or l.startswith("#") or l.lower().startswith("date"):
            continue
        try:
            if ";" in l:
                p = l.split(";")
                nums = [int(x) for x in p[1].replace(" ", ",").split(",") if x.strip()]
                second = [int(x) for x in p[3].replace(" ", ",").split(",") if x.strip()] if len(p) > 3 else []
                tirages.append(TirageLoto(_date(p[0]), sorted(nums), int(p[2]), second=sorted(second)))
            else:
                p = l.replace(",", " ").split()
                if len(p) != 7:
                    raise ValueError("7 valeurs attendues (date, 5 numéros, Chance)")
                tirages.append(TirageLoto(_date(p[0]), sorted(int(x) for x in p[1:6]), int(p[6])))
        except (ValueError, IndexError) as e:
            rapport.erreurs.append(f"Ligne {n_ligne} illisible : {e}")
    return tirages


def lire_fichier(contenu: bytes, nom: str, rapport: Rapport, type_fichier: Optional[str] = None) -> List[TirageLoto]:
    """Zip FDJ, CSV FDJ ou fichier texte."""
    if zipfile.is_zipfile(io.BytesIO(contenu)):
        tirages = []
        with zipfile.ZipFile(io.BytesIO(contenu)) as z:
            noms = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not noms:
                rapport.erreurs.append(f"Aucun fichier CSV dans {nom}")
            for n in noms:
                tirages += lire_csv(_decoder(z.read(n)), rapport, type_fichier)
        return tirages
    txt = _decoder(contenu)
    premiere = txt.lstrip().split("\n", 1)[0].lower()
    if "date_de_tirage" in premiere:
        return lire_csv(txt, rapport, type_fichier)
    return lire_texte(txt, rapport)


def est_officiel(contenu: bytes) -> bool:
    """Fichier FDJ (zip ou CSV avec colonnes de gains) : il fait foi en cas de différence."""
    if zipfile.is_zipfile(io.BytesIO(contenu)):
        return True
    debut = contenu[:3000].lower()
    return b"date_de_tirage" in debut and b"rapport_du_rang" in debut


# --- contrôles ----------------------------------------------------------------------

def controler(tirages: List[TirageLoto], regles: ReglesLoto, rapport: Rapport,
              existantes: Optional[set] = None, verifier_calendrier: bool = True) -> None:
    """Erreurs bloquantes : numéros invalides, doublons contradictoires. Exceptions de calendrier (jour
    inhabituel, date manquante) : listées dans le rapport, sans bloquer l'import."""
    vus: Dict[tuple, TirageLoto] = {}
    for t in tirages:
        lib = f"{t.date_tirage:%d/%m/%Y}" + ("" if t.type == "normal" else f" ({TYPES.get(t.type, t.type)})")
        nb = 6 if t.type == "ancien" else 5
        if len(t.numeros) != nb or len(set(t.numeros)) != nb:
            rapport.erreurs.append(f"{lib} : il faut {nb} numéros distincts ({t.numeros})")
        elif any(not 1 <= n <= regles.numeros_total for n in t.numeros):
            rapport.erreurs.append(f"{lib} : numéro hors de 1 à {regles.numeros_total} ({t.numeros})")
        if t.type != "ancien":
            if t.chance is None or not 1 <= t.chance <= regles.chance_total:
                rapport.erreurs.append(f"{lib} : Numéro Chance hors de 1 à {regles.chance_total} ({t.chance})")
        if t.second and (len(set(t.second)) != 5 or any(not 1 <= n <= regles.numeros_total for n in t.second)):
            rapport.erreurs.append(f"{lib} : 2nd tirage invalide ({t.second})")
        if t.cle in vus:
            ancien = vus[t.cle]
            if ancien.numeros != t.numeros or ancien.chance != t.chance:
                rapport.erreurs.append(f"{lib} : plusieurs lignes différentes pour la même date")
            continue
        vus[t.cle] = t
        if t.type == "normal":
            if t.date_tirage < regles.date_debut:
                rapport.erreurs.append(f"{lib} : avant le format actuel (06/10/2008), ce n'est pas un tirage "
                                       "5 numéros + Chance")
            elif verifier_calendrier and t.date_tirage.weekday() not in regles.jours_tirage:
                rapport.exceptions_calendrier.append(
                    f"tirage du {lib}, un {JOURS[t.date_tirage.weekday()]} (hors lundi, mercredi, samedi)")
    if verifier_calendrier:
        normales = {t.date_tirage for t in vus.values() if t.type == "normal"}
        toutes = normales | (existantes or set())
        if normales:
            debut, fin = min(normales), max(normales)
            manquantes = [d for d in regles.jours_de_tirage(debut, fin) if d not in toutes]
            if manquantes:
                liste = ", ".join(f"{d:%d/%m/%Y}" for d in manquantes[:10])
                rapport.exceptions_calendrier.append(
                    f"{len(manquantes)} lundi/mercredi/samedi sans tirage entre le {debut:%d/%m/%Y} et le "
                    f"{fin:%d/%m/%Y} : {liste}" + ("..." if len(manquantes) > 10 else ""))


# --- enregistrement --------------------------------------------------------------------

def _dates_normales(cnx: sqlite3.Connection) -> set:
    return {date.fromisoformat(r[0]) for r in cnx.execute(
        "SELECT date_tirage FROM loto_tirages WHERE type = 'normal'")}


def _journaliser(cnx: sqlite3.Connection, rapport: Rapport) -> None:
    message = "\n".join(rapport.exceptions_calendrier + rapport.avertissements + rapport.erreurs)[:4000] or None
    with cnx:
        cnx.execute("INSERT INTO loto_imports(source, nb_ajoutes, statut, message) VALUES (?,?,?,?)",
                    (rapport.source, rapport.ajoutes, rapport.statut, message))


def enregistrer(cnx: sqlite3.Connection, tirages: List[TirageLoto], rapport: Rapport, officiel: bool = True) -> None:
    """Enregistre des tirages déjà contrôlés. Un fichier FDJ (officiel) corrige la base en cas de différence et
    le signale ; un autre fichier ne la modifie jamais (simple avertissement)."""
    cols = ", ".join(COLONNES_GAINS)
    trous = ", ".join("?" for _ in COLONNES_GAINS)
    vus = set()
    for t in tirages:
        if t.cle in vus:
            continue
        vus.add(t.cle)
        rapport.lus += 1
        g = [t.gains.get(c) for c in COLONNES_GAINS]
        ex = cnx.execute("SELECT numeros, chance, second, r1, r2 FROM loto_tirages WHERE date_tirage = ? AND type = ? "
                         "AND rang_tirage = ?", t.cle).fetchone()
        sec = texte(t.second) if t.second else None
        if ex is None:
            cnx.execute(f"INSERT INTO loto_tirages(date_tirage, type, rang_tirage, format, numeros, chance, "
                        f"complementaire, second, identifiant_fdj, {cols}, source) "
                        f"VALUES (?,?,?,?,?,?,?,?,?,{trous},?)",
                        (*t.cle, t.format, texte(t.numeros), t.chance, t.complementaire, sec, t.identifiant,
                         *g, rapport.source))
            rapport.ajoutes += 1
            continue
        rapport.deja_presents += 1
        different = ex["numeros"] != texte(t.numeros) or ex["chance"] != t.chance
        if different:
            if officiel:
                cnx.execute("UPDATE loto_tirages SET numeros=?, chance=?, complementaire=?, format=?, source=? "
                            "WHERE date_tirage=? AND type=? AND rang_tirage=?",
                            (texte(t.numeros), t.chance, t.complementaire, t.format, rapport.source, *t.cle))
                rapport.corriges += 1
                rapport.avertissements.append(
                    f"Le tirage du {t.date_tirage:%d/%m/%Y} en base ({ex['numeros']} + Chance {ex['chance']}) "
                    f"différait du fichier FDJ ({texte(t.numeros)} + Chance {t.chance}) : corrigé d'après la FDJ")
            else:
                rapport.avertissements.append(
                    f"Le tirage du {t.date_tirage:%d/%m/%Y} en base diffère de ce fichier : base conservée")
        if officiel:
            sets = ", ".join(f"{c} = COALESCE(?, {c})" for c in COLONNES_GAINS)
            cnx.execute(f"UPDATE loto_tirages SET {sets}, second = COALESCE(?, second), "
                        f"identifiant_fdj = COALESCE(?, identifiant_fdj) "
                        f"WHERE date_tirage = ? AND type = ? AND rang_tirage = ?",
                        (*g, sec, t.identifiant, *t.cle))
            if ex["r2"] is None and t.gains.get("r2") is not None:
                rapport.gains_completes += 1
        elif sec and not ex["second"]:
            cnx.execute("UPDATE loto_tirages SET second = ? WHERE date_tirage = ? AND type = ? AND rang_tirage = ?",
                        (sec, *t.cle))


def importer_tirages(cnx: sqlite3.Connection, tirages: List[TirageLoto], rapport: Rapport,
                     regles: Optional[ReglesLoto] = None, officiel: bool = True) -> Rapport:
    regles = regles or charger_regles()
    if not rapport.erreurs:
        if not tirages:
            rapport.erreurs.append("Aucun tirage trouvé dans le fichier")
        else:
            controler(tirages, regles, rapport, _dates_normales(cnx))
    if not rapport.erreurs:
        try:
            with cnx:
                enregistrer(cnx, tirages, rapport, officiel)
        except sqlite3.Error as e:
            rapport.erreurs.append(f"Erreur de la base : {e}")
            rapport.ajoutes = 0
    _journaliser(cnx, rapport)
    return rapport


def importer_contenu(cnx: sqlite3.Connection, contenu: bytes, source: str, regles: Optional[ReglesLoto] = None,
                     type_fichier: Optional[str] = None) -> Rapport:
    regles = regles or charger_regles()
    rapport = Rapport(source)
    tirages = lire_fichier(contenu, source, rapport, type_fichier)
    return importer_tirages(cnx, tirages, rapport, regles, est_officiel(contenu))


def importer_fichier(cnx: sqlite3.Connection, chemin: Path | str, regles: Optional[ReglesLoto] = None,
                     type_fichier: Optional[str] = None) -> Rapport:
    chemin = Path(chemin)
    return importer_contenu(cnx, chemin.read_bytes(), f"fichier {chemin.name}", regles, type_fichier)


def telecharger(url: str, delai: int = 60) -> bytes:
    requete = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(requete, timeout=delai) as reponse:
        return reponse.read()


def url_fichier(regles: ReglesLoto, code: str) -> str:
    return regles.brut["historique"]["base_url"] + code


def importer_depuis_fdj(cnx: sqlite3.Connection, regles: Optional[ReglesLoto] = None,
                        codes: Optional[List[str]] = None) -> List[Rapport]:
    """Télécharge et importe les fichiers FDJ demandés (par défaut : le dernier, remis à jour après chaque tirage)."""
    regles = regles or charger_regles()
    h = regles.brut["historique"]
    codes = codes or [h["dernier"]]
    infos = {f["code"]: f for f in h["fichiers"]}
    rapports = []
    for code in codes:
        f = infos.get(code, {"periode": code, "type": "normal"})
        source = f"téléchargement FDJ ({f['periode']})"
        try:
            contenu = telecharger(url_fichier(regles, code))
        except Exception as e:  # réseau coupé, site FDJ indisponible, adresse changée...
            rapport = Rapport(source)
            rapport.erreurs.append(
                f"Téléchargement impossible ({e}). Vous pouvez importer le fichier à la main depuis "
                f"{h['page']} ou saisir le tirage.")
            _journaliser(cnx, rapport)
            rapports.append(rapport)
            continue
        rapports.append(importer_contenu(cnx, contenu, source, regles, f.get("type")))
    return rapports


def saisir_tirage(cnx: sqlite3.Connection, jour: date, numeros, chance: int, second=(),
                  regles: Optional[ReglesLoto] = None) -> Rapport:
    """Saisie manuelle d'un tirage normal (si le téléchargement ne marche pas)."""
    regles = regles or charger_regles()
    rapport = Rapport("saisie manuelle")
    try:
        t = TirageLoto(jour, sorted(int(n) for n in numeros), int(chance), second=sorted(int(n) for n in second))
    except (TypeError, ValueError) as e:
        rapport.erreurs.append(str(e))
        _journaliser(cnx, rapport)
        return rapport
    if jour in _dates_normales(cnx):
        rapport.erreurs.append(f"Le tirage du {jour:%d/%m/%Y} est déjà en base")
        _journaliser(cnx, rapport)
        return rapport
    return importer_tirages(cnx, [t], rapport, regles, officiel=False)


def comparer(cnx: sqlite3.Connection, contenu: bytes, nom: str) -> dict:
    """Compare ligne à ligne un fichier avec les tirages normaux en base. Rien n'est modifié."""
    rapport = Rapport(nom)
    tirages = [t for t in lire_fichier(contenu, nom, rapport) if t.type == "normal"]
    base = {r["date_tirage"]: (r["numeros"], r["chance"])
            for r in cnx.execute("SELECT date_tirage, numeros, chance FROM loto_tirages WHERE type = 'normal'")}
    differences, absents_base = [], []
    fichier = set()
    for t in tirages:
        cle = t.date_tirage.isoformat()
        fichier.add(cle)
        if cle not in base:
            absents_base.append(t.date_tirage)
        elif base[cle] != (texte(t.numeros), t.chance):
            differences.append((t.date_tirage, base[cle], (texte(t.numeros), t.chance)))
    absents_fichier = sorted(date.fromisoformat(d) for d in set(base) - fichier)
    return {"lus": len(tirages), "identiques": len(tirages) - len(differences) - len(absents_base),
            "differences": differences, "absents_base": absents_base, "absents_fichier": absents_fichier,
            "erreurs": rapport.erreurs}


# --- contrôle de qualité de la base -----------------------------------------------------------------

def controle_qualite(cnx: sqlite3.Connection, regles: Optional[ReglesLoto] = None) -> dict:
    """Bilan de l'historique du format actuel : nombre de tirages, grilles en double, tirages invalides, dates
    manquantes et jours inhabituels (listés, jamais corrigés), tirages par année."""
    regles = regles or charger_regles()
    lignes = cnx.execute("SELECT date_tirage, numeros, chance FROM loto_tirages WHERE type = 'normal' "
                         "ORDER BY date_tirage").fetchall()
    dates = [date.fromisoformat(r["date_tirage"]) for r in lignes]
    combis: Dict[tuple, List[date]] = {}
    invalides = []
    for r, d in zip(lignes, dates):
        nums = [int(x) for x in r["numeros"].split(",")]
        if len(set(nums)) != 5 or any(not 1 <= n <= 49 for n in nums) or not 1 <= int(r["chance"] or 0) <= 10:
            invalides.append(d)
        combis.setdefault((r["numeros"], r["chance"]), []).append(d)
    doublons = [(k, v) for k, v in combis.items() if len(v) > 1]
    manquantes = [d for d in regles.jours_de_tirage(dates[0], dates[-1]) if d not in set(dates)] if dates else []
    hors = [d for d in dates if d.weekday() not in regles.jours_tirage]
    par_annee: Dict[int, int] = {}
    for d in dates:
        par_annee[d.year] = par_annee.get(d.year, 0) + 1
    return {"tirages": len(dates), "premier": dates[0] if dates else None, "dernier": dates[-1] if dates else None,
            "doublons": doublons, "invalides": invalides, "manquantes": manquantes, "hors_calendrier": hors,
            "par_annee": par_annee}


# --- mise à jour automatique -------------------------------------------------------------

def dernier_tirage(cnx: sqlite3.Connection) -> Optional[date]:
    r = cnx.execute("SELECT MAX(date_tirage) FROM loto_tirages WHERE type = 'normal'").fetchone()[0]
    return date.fromisoformat(r) if r else None


def gains_importes(cnx: sqlite3.Connection) -> int:
    """Nombre de tirages normaux qui ont leurs gains réels (fichiers FDJ importés)."""
    return int(cnx.execute("SELECT COUNT(*) FROM loto_tirages WHERE type = 'normal' AND r2 IS NOT NULL"
                           ).fetchone()[0])


def tirage_attendu(maintenant: datetime, regles: ReglesLoto) -> date:
    """Date du dernier tirage dont les résultats devraient être publiés (lundi, mercredi, samedi après 20h45)."""
    h = time.fromisoformat(regles.heure_resultats)
    j = maintenant.date()
    if not (regles.est_jour_de_tirage(j) and maintenant.time() >= h):
        j -= timedelta(days=1)
        while not regles.est_jour_de_tirage(j):
            j -= timedelta(days=1)
    return j


def mise_a_jour_necessaire(cnx: sqlite3.Connection, regles: ReglesLoto,
                           maintenant: Optional[datetime] = None) -> bool:
    dernier = dernier_tirage(cnx)
    return dernier is None or dernier < tirage_attendu(maintenant or datetime.now(), regles)


def mettre_a_jour(cnx: Optional[sqlite3.Connection] = None, forcer: bool = False, complet: bool = False,
                  maintenant: Optional[datetime] = None) -> List[Rapport]:
    """À l'ouverture de l'application, ou les lundis, mercredis et samedis après 20h45.
    Base vide : charge d'abord les tirages fournis avec l'application, puis télécharge tous les fichiers FDJ
    (gains réels, recoupement, ancien format, Super Loto, Grand Loto). Ensuite, seul le dernier fichier FDJ est
    relu quand un tirage manque. Renvoie la liste des rapports (vide si rien à faire)."""
    regles = charger_regles()
    cnx = cnx or connecter()
    rapports: List[Rapport] = []
    if dernier_tirage(cnx) is None and FICHIER_INITIAL.exists():
        rapports.append(importer_fichier(cnx, FICHIER_INITIAL, regles, "normal"))
    if complet or gains_importes(cnx) == 0:
        codes = [f["code"] for f in regles.brut["historique"]["fichiers"]]
        return rapports + importer_depuis_fdj(cnx, regles, codes)
    if not forcer and not mise_a_jour_necessaire(cnx, regles, maintenant):
        return rapports
    codes = [regles.brut["historique"]["dernier"]]
    if regles.brut["historique"].get("dernier_super"):
        codes.append(regles.brut["historique"]["dernier_super"])     # Super Loto et Grand Loto récents
    return rapports + importer_depuis_fdj(cnx, regles, codes)


def journal(cnx: sqlite3.Connection, limite: int = 30) -> list:
    return cnx.execute("SELECT * FROM loto_imports ORDER BY id DESC LIMIT ?", (limite,)).fetchall()


def main(args: List[str]) -> int:
    cnx = connecter()
    if "--fichier" in args:
        rapports = [importer_fichier(cnx, args[args.index("--fichier") + 1])]
    else:
        rapports = mettre_a_jour(cnx, forcer="--forcer" in args, complet="--complet" in args)
    if not rapports:
        print(f"Déjà à jour (dernier tirage : {dernier_tirage(cnx):%d/%m/%Y}).")
        return 0
    for r in rapports:
        print(r.resume())
    d = dernier_tirage(cnx)
    print(f"Dernier tirage en base : {d:%d/%m/%Y}" if d else "Base vide")
    return 1 if any(r.statut == "erreur" for r in rapports) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
