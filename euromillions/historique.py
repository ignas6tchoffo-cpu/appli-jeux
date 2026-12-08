"""Import de l'historique EuroMillions, contrôles et mise à jour automatique.

Sources :
  - les 6 fichiers zip officiels de la FDJ (février 2004 à aujourd'hui, adresses dans config/euromillions.yaml),
    téléchargés automatiquement ; le dernier est remis à jour par la FDJ après chaque tirage ;
  - un fichier zip ou CSV FDJ choisi par l'utilisateur (n'importe lequel des 6 formats) ;
  - un fichier texte « AAAA-MM-JJ n1 n2 n3 n4 n5 e1 e2 » (amorçage ou recoupement) ;
  - la saisie manuelle d'un tirage.

Les colonnes changent d'un fichier FDJ à l'autre (12 rangs avant mai 2011, noms « _Euro_Millions » et
colonnes Étoile+ depuis septembre 2016, dates AAAAMMJJ, JJ/MM/AAAA ou JJ/MM/AA) : l'import les cherche
par leur nom et refuse un format qu'il ne reconnaît pas. Le numéro d'un rang est traduit en
(bons numéros + bonnes étoiles) d'après la période du tirage.

Contrôles (section 5 du cahier des charges) : 5 numéros distincts de 1 à 50, 2 étoiles distinctes de 1 au
maximum en vigueur à la date (9, 11 ou 12), une seule ligne par date, uniquement des vendredis jusqu'au
06/05/2011 puis des mardis et des vendredis, aucune date manquante. Si un contrôle échoue, l'import est
refusé en entier (rien n'est enregistré).

En ligne de commande (depuis le dossier application) :
  python3 -m euromillions.historique              mise à jour si un nouveau tirage est attendu
  python3 -m euromillions.historique --forcer     téléchargement immédiat
  python3 -m euromillions.historique --complet    téléchargement des 6 fichiers FDJ
  python3 -m euromillions.historique --fichier chemin/vers/fichier.zip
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

from .config import RACINE, ReglesEM, charger_regles
from .db import COLONNES_GAINS, COMBOS_EM, COMBOS_EP, connecter, masque, texte

FICHIER_INITIAL = RACINE / "donnees_initiales" / "euromillions_tirages_2004_2026.csv"
AGENT = "Mozilla/5.0 (Macintosh) AppliKenoPerso/1.0"
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


@dataclass
class TirageEM:
    date_tirage: date
    numeros: List[int]
    etoiles: List[int]
    numero_tirage: Optional[int] = None
    my_million: Optional[str] = None
    gains: Dict[str, Optional[float]] = field(default_factory=dict)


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
    return float(txt.replace(",", "."))


def _entier(txt) -> Optional[int]:
    v = _nombre(txt)
    return None if v is None else int(v)


def _decoder(contenu: bytes) -> str:
    try:
        return contenu.decode("utf-8-sig")
    except UnicodeDecodeError:
        return contenu.decode("latin-1")


def _cherche(l: dict, *noms: str) -> Optional[str]:
    for n in noms:
        v = l.get(n.lower())
        if v is not None:
            return v
    return None


def lire_csv(txt: str, rapport: Rapport, regles: Optional[ReglesEM] = None) -> List[TirageEM]:
    regles = regles or charger_regles()
    lecteur = csv.DictReader(io.StringIO(txt), delimiter=";")
    colonnes = [(c or "").strip().lower() for c in (lecteur.fieldnames or [])]
    attendues = ["date_de_tirage"] + [f"boule_{i}" for i in range(1, 6)] + ["etoile_1", "etoile_2"]
    manquantes = [c for c in attendues if c not in colonnes]
    if manquantes:
        rapport.erreurs.append("Format de fichier non reconnu : colonnes absentes "
                               f"({', '.join(manquantes)}). Ce n'est pas un fichier EuroMillions FDJ.")
        return []
    a_gains = any(c.startswith("rapport_du_rang") for c in colonnes)
    a_etoile_plus = any(c.endswith("_etoile+") for c in colonnes)
    tirages = []
    signale = set()
    for n_ligne, brute in enumerate(lecteur, start=2):
        l = {(k or "").strip().lower(): (v or "").strip() for k, v in brute.items() if k is not None}
        if not any(l.values()):
            continue
        try:
            d = _date(l["date_de_tirage"])
            nums = [int(l[f"boule_{i}"]) for i in range(1, 6)]
            ets = [int(l["etoile_1"]), int(l["etoile_2"])]
            gains: Dict[str, Optional[float]] = {}
            if a_gains:
                for r, (k, s) in regles.rangs(d).items():
                    c = f"{k}{s}"
                    fr = _cherche(l, f"nombre_de_gagnant_au_rang{r}_euro_millions_en_france",
                                  f"nombre_de_gagnant_au_rang{r}_en_france")
                    eu = _cherche(l, f"nombre_de_gagnant_au_rang{r}_euro_millions_en_europe",
                                  f"nombre_de_gagnant_au_rang{r}_en_europe")
                    rap = _cherche(l, f"rapport_du_rang{r}_euro_millions", f"rapport_du_rang{r}")
                    if rap is None and r not in signale:
                        signale.add(r)
                        rapport.avertissements.append(f"Colonne du rang {r} absente du fichier (gains incomplets)")
                    gains[f"g{c}_fr"] = _entier(fr)
                    gains[f"g{c}_eu"] = _entier(eu)
                    gains[f"r{c}"] = _nombre(rap)
            if a_etoile_plus:
                for r, (k, s) in regles.rangs_etoile_plus().items():
                    c = f"{k}{s}"
                    gains[f"e{c}_g"] = _entier(l.get(f"nombre_de_gagnant_au_rang{r}_etoile+"))
                    gains[f"e{c}_r"] = _nombre(l.get(f"rapport_du_rang{r}_etoile+"))
            num = (l.get("annee_numero_de_tirage") or "").strip()
            mm = (l.get("numero_my_million") or "").strip() or None
            tirages.append(TirageEM(d, nums, ets, int(num) if num.isdigit() else None, mm, gains))
        except (ValueError, KeyError, TypeError) as e:
            rapport.erreurs.append(f"Ligne {n_ligne} illisible : {e}")
    return tirages


def lire_texte(txt: str, rapport: Rapport) -> List[TirageEM]:
    """Format « AAAA-MM-JJ n1 n2 n3 n4 n5 e1 e2 », une ligne par tirage."""
    tirages = []
    for n_ligne, l in enumerate(txt.splitlines(), start=1):
        l = l.strip()
        if not l or l.startswith("#"):
            continue
        p = l.replace(";", " ").replace(",", " ").split()
        try:
            if len(p) != 8:
                raise ValueError("8 valeurs attendues (date, 5 numéros, 2 étoiles)")
            tirages.append(TirageEM(_date(p[0]), [int(x) for x in p[1:6]], [int(x) for x in p[6:8]]))
        except ValueError as e:
            rapport.erreurs.append(f"Ligne {n_ligne} illisible : {e}")
    return tirages


def lire_fichier(contenu: bytes, nom: str, rapport: Rapport, regles: Optional[ReglesEM] = None) -> List[TirageEM]:
    """Zip FDJ, CSV FDJ ou fichier texte d'amorçage."""
    if zipfile.is_zipfile(io.BytesIO(contenu)):
        tirages = []
        with zipfile.ZipFile(io.BytesIO(contenu)) as z:
            noms = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not noms:
                rapport.erreurs.append(f"Aucun fichier CSV dans {nom}")
            for n in noms:
                tirages += lire_csv(_decoder(z.read(n)), rapport, regles)
        return tirages
    txt = _decoder(contenu)
    premiere = txt.lstrip().split("\n", 1)[0]
    if "date_de_tirage" in premiere:
        return lire_csv(txt, rapport, regles)
    return lire_texte(txt, rapport)


def est_officiel(contenu: bytes) -> bool:
    """Fichier FDJ (zip ou CSV avec gains) : il fait foi en cas de différence."""
    if zipfile.is_zipfile(io.BytesIO(contenu)):
        return True
    debut = contenu[:3000].lower()
    return b"date_de_tirage" in debut and b"rapport_du_rang" in debut


# --- contrôles ----------------------------------------------------------------------

def controler(tirages: List[TirageEM], regles: ReglesEM, rapport: Rapport,
              existantes: Optional[set] = None, verifier_trous: bool = True) -> None:
    """Ajoute une erreur au rapport pour chaque contrôle qui échoue."""
    vus: Dict[date, TirageEM] = {}
    for t in tirages:
        d = t.date_tirage
        lib = f"{d:%d/%m/%Y}"
        if len(t.numeros) != regles.numeros_tires or len(set(t.numeros)) != regles.numeros_tires:
            rapport.erreurs.append(f"{lib} : il faut {regles.numeros_tires} numéros distincts ({t.numeros})")
        elif any(not 1 <= n <= regles.numeros_total for n in t.numeros):
            rapport.erreurs.append(f"{lib} : numéro hors de 1 à {regles.numeros_total} ({t.numeros})")
        e_max = regles.nb_etoiles(d)
        if len(t.etoiles) != 2 or len(set(t.etoiles)) != 2:
            rapport.erreurs.append(f"{lib} : il faut 2 étoiles distinctes ({t.etoiles})")
        elif any(not 1 <= e <= e_max for e in t.etoiles):
            rapport.erreurs.append(f"{lib} : étoile hors de 1 à {e_max}, le maximum à cette date ({t.etoiles})")
        if d < regles.date_debut:
            rapport.erreurs.append(f"{lib} : avant le premier tirage du {regles.date_debut:%d/%m/%Y}")
        elif not regles.est_jour_de_tirage(d):
            jours = " et ".join(JOURS[j] for j in regles.jours_tirage(d))
            rapport.erreurs.append(f"{lib} : un {JOURS[d.weekday()]} n'est pas un jour de tirage "
                                   f"(à cette date : {jours})")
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

def _dates_en_base(cnx: sqlite3.Connection) -> set:
    return {date.fromisoformat(r[0]) for r in cnx.execute("SELECT date_tirage FROM em_tirages")}


def _journaliser(cnx: sqlite3.Connection, rapport: Rapport) -> None:
    message = "\n".join(rapport.avertissements + rapport.erreurs)[:4000] or None
    with cnx:
        cnx.execute("INSERT INTO em_imports(source, nb_ajoutes, statut, message) VALUES (?,?,?,?)",
                    (rapport.source, rapport.ajoutes, rapport.statut, message))


def enregistrer(cnx: sqlite3.Connection, tirages: List[TirageEM], rapport: Rapport, regles: ReglesEM,
                officiel: bool = True) -> None:
    """Enregistre des tirages déjà contrôlés. Un fichier FDJ (officiel) corrige la base en cas de
    différence et le signale ; un autre fichier ne la modifie jamais (simple avertissement)."""
    cols = ", ".join(COLONNES_GAINS)
    trous = ", ".join("?" for _ in COLONNES_GAINS)
    for t in tirages:
        rapport.lus += 1
        cle = t.date_tirage.isoformat()
        g = [t.gains.get(c) for c in COLONNES_GAINS]
        ex = cnx.execute("SELECT numeros, etoiles, r52, r21 FROM em_tirages WHERE date_tirage = ?",
                         (cle,)).fetchone()
        if ex is None:
            cnx.execute(f"INSERT INTO em_tirages(date_tirage, numero_tirage, numeros, masque, etoiles, nb_etoiles, "
                        f"my_million, {cols}, source) VALUES (?,?,?,?,?,?,?,{trous},?)",
                        (cle, t.numero_tirage, texte(t.numeros), masque(t.numeros), texte(t.etoiles),
                         regles.nb_etoiles(t.date_tirage), t.my_million, *g, rapport.source))
            rapport.ajoutes += 1
            continue
        rapport.deja_presents += 1
        different = ex["numeros"] != texte(t.numeros) or ex["etoiles"] != texte(t.etoiles)
        if different:
            if officiel:
                cnx.execute("UPDATE em_tirages SET numeros=?, masque=?, etoiles=?, source=? WHERE date_tirage=?",
                            (texte(t.numeros), masque(t.numeros), texte(t.etoiles), rapport.source, cle))
                rapport.corriges += 1
                rapport.avertissements.append(
                    f"Le tirage du {t.date_tirage:%d/%m/%Y} en base ({ex['numeros']} ★ {ex['etoiles']}) différait "
                    f"du fichier FDJ ({texte(t.numeros)} ★ {texte(t.etoiles)}) : corrigé d'après la FDJ")
            else:
                rapport.avertissements.append(
                    f"Le tirage du {t.date_tirage:%d/%m/%Y} en base diffère de ce fichier : base conservée")
        if officiel and (any(v is not None for v in g) or t.my_million):
            sets = ", ".join(f"{c} = COALESCE(?, {c})" for c in COLONNES_GAINS)
            cnx.execute(f"UPDATE em_tirages SET {sets}, numero_tirage = COALESCE(?, numero_tirage), "
                        f"my_million = COALESCE(?, my_million) WHERE date_tirage = ?",
                        (*g, t.numero_tirage, t.my_million, cle))
            if ex["r21"] is None and t.gains.get("r21") is not None:
                rapport.gains_completes += 1


def importer_tirages(cnx: sqlite3.Connection, tirages: List[TirageEM], rapport: Rapport,
                     regles: Optional[ReglesEM] = None, officiel: bool = True) -> Rapport:
    regles = regles or charger_regles()
    if not rapport.erreurs:
        if not tirages:
            rapport.erreurs.append("Aucun tirage trouvé dans le fichier")
        else:
            controler(tirages, regles, rapport, _dates_en_base(cnx))
    if not rapport.erreurs:
        try:
            with cnx:
                enregistrer(cnx, tirages, rapport, regles, officiel)
        except sqlite3.Error as e:
            rapport.erreurs.append(f"Erreur de la base : {e}")
            rapport.ajoutes = 0
    _journaliser(cnx, rapport)
    return rapport


def importer_contenu(cnx: sqlite3.Connection, contenu: bytes, source: str,
                     regles: Optional[ReglesEM] = None) -> Rapport:
    regles = regles or charger_regles()
    rapport = Rapport(source)
    tirages = lire_fichier(contenu, source, rapport, regles)
    return importer_tirages(cnx, tirages, rapport, regles, est_officiel(contenu))


def importer_fichier(cnx: sqlite3.Connection, chemin: Path | str, regles: Optional[ReglesEM] = None) -> Rapport:
    chemin = Path(chemin)
    return importer_contenu(cnx, chemin.read_bytes(), f"fichier {chemin.name}", regles)


def telecharger(url: str, delai: int = 60) -> bytes:
    requete = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(requete, timeout=delai) as reponse:
        return reponse.read()


def url_fichier(regles: ReglesEM, code: str) -> str:
    return regles.brut["historique"]["base_url"] + code


def importer_depuis_fdj(cnx: sqlite3.Connection, regles: Optional[ReglesEM] = None,
                        codes: Optional[List[str]] = None) -> List[Rapport]:
    """Télécharge et importe les fichiers FDJ demandés (par défaut : le dernier, remis à jour après chaque tirage)."""
    regles = regles or charger_regles()
    h = regles.brut["historique"]
    codes = codes or [h["dernier"]]
    periodes = {f["code"]: f["periode"] for f in h["fichiers"]}
    rapports = []
    for code in codes:
        source = f"téléchargement FDJ ({periodes.get(code, code)})"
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
        rapports.append(importer_contenu(cnx, contenu, source, regles))
    return rapports


def saisir_tirage(cnx: sqlite3.Connection, jour: date, numeros, etoiles,
                  regles: Optional[ReglesEM] = None) -> Rapport:
    """Saisie manuelle d'un tirage (si le téléchargement ne marche pas)."""
    regles = regles or charger_regles()
    rapport = Rapport("saisie manuelle")
    try:
        t = TirageEM(jour, [int(n) for n in numeros], [int(e) for e in etoiles])
    except (TypeError, ValueError) as e:
        rapport.erreurs.append(str(e))
        _journaliser(cnx, rapport)
        return rapport
    if jour in _dates_en_base(cnx):
        rapport.erreurs.append(f"Le tirage du {jour:%d/%m/%Y} est déjà en base")
        _journaliser(cnx, rapport)
        return rapport
    return importer_tirages(cnx, [t], rapport, regles, officiel=False)


def comparer(cnx: sqlite3.Connection, contenu: bytes, nom: str) -> dict:
    """Compare ligne à ligne un fichier (amorçage ou recoupement) avec les tirages en base. Rien n'est modifié."""
    rapport = Rapport(nom)
    tirages = lire_fichier(contenu, nom, rapport)
    base = {r["date_tirage"]: (r["numeros"], r["etoiles"])
            for r in cnx.execute("SELECT date_tirage, numeros, etoiles FROM em_tirages")}
    differences, absents_base = [], []
    fichier = set()
    for t in tirages:
        cle = t.date_tirage.isoformat()
        fichier.add(cle)
        if cle not in base:
            absents_base.append(t.date_tirage)
        elif base[cle] != (texte(t.numeros), texte(t.etoiles)):
            differences.append((t.date_tirage, base[cle], (texte(t.numeros), texte(t.etoiles))))
    absents_fichier = sorted(date.fromisoformat(d) for d in set(base) - fichier)
    return {"lus": len(tirages), "identiques": len(tirages) - len(differences) - len(absents_base),
            "differences": differences, "absents_base": absents_base, "absents_fichier": absents_fichier,
            "erreurs": rapport.erreurs}


# --- mise à jour automatique -------------------------------------------------------------

def dernier_tirage(cnx: sqlite3.Connection) -> Optional[date]:
    r = cnx.execute("SELECT MAX(date_tirage) FROM em_tirages").fetchone()[0]
    return date.fromisoformat(r) if r else None


def gains_importes(cnx: sqlite3.Connection) -> int:
    """Nombre de tirages qui ont leurs gains réels (fichiers FDJ importés)."""
    return int(cnx.execute("SELECT COUNT(*) FROM em_tirages WHERE r21 IS NOT NULL").fetchone()[0])


def tirage_attendu(maintenant: datetime, regles: ReglesEM) -> date:
    """Date du dernier tirage dont les résultats devraient être publiés (mardi ou vendredi, après 22h30)."""
    h = time.fromisoformat(regles.heure_resultats)
    j = maintenant.date()
    if not (regles.est_jour_de_tirage(j) and maintenant.time() >= h):
        j -= timedelta(days=1)
        while not regles.est_jour_de_tirage(j):
            j -= timedelta(days=1)
    return j


def mise_a_jour_necessaire(cnx: sqlite3.Connection, regles: ReglesEM,
                           maintenant: Optional[datetime] = None) -> bool:
    dernier = dernier_tirage(cnx)
    return dernier is None or dernier < tirage_attendu(maintenant or datetime.now(), regles)


def mettre_a_jour(cnx: Optional[sqlite3.Connection] = None, forcer: bool = False, complet: bool = False,
                  maintenant: Optional[datetime] = None) -> List[Rapport]:
    """À l'ouverture de l'application, ou les mardis et vendredis après 22h30.
    Base vide : charge d'abord les 2 002 tirages fournis avec l'application, puis télécharge les 6 fichiers
    FDJ (gains réels, recoupement). Ensuite, seul le dernier fichier FDJ est relu quand un tirage manque.
    Renvoie la liste des rapports (vide si rien à faire)."""
    regles = charger_regles()
    cnx = cnx or connecter()
    rapports: List[Rapport] = []
    if dernier_tirage(cnx) is None and FICHIER_INITIAL.exists():
        rapports.append(importer_fichier(cnx, FICHIER_INITIAL, regles))
    if complet or gains_importes(cnx) == 0:
        codes = [f["code"] for f in regles.brut["historique"]["fichiers"]]
        return rapports + importer_depuis_fdj(cnx, regles, codes)
    if not forcer and not mise_a_jour_necessaire(cnx, regles, maintenant):
        return rapports
    return rapports + importer_depuis_fdj(cnx, regles)


def journal(cnx: sqlite3.Connection, limite: int = 30) -> list:
    return cnx.execute("SELECT * FROM em_imports ORDER BY id DESC LIMIT ?", (limite,)).fetchall()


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
