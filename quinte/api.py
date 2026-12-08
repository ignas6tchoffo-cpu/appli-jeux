"""Accès poli à l'API publique (non documentée) du PMU.

- User-Agent « Mozilla/5.0 », au moins 0,5 s entre deux requêtes, nouveaux essais avec attente croissante.
- Les réponses des jours passés sont gardées sur le disque (JSON compressé gzip) : rien n'est téléchargé deux fois.
- HTTP 204 = « pas de données » : renvoie None (et le note dans le cache pour ne pas redemander).
"""
from __future__ import annotations

import gzip
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Optional

from .config import DONNEES, Regles, charger_regles

journal = logging.getLogger("quinte")
DOSSIER_CACHE = DONNEES / "cache_pmu"
VIDE = {"__vide__": True}          # marqueur « HTTP 204 » rangé dans le cache


class ErreurAPI(Exception):
    pass


def texte_date(d: date) -> str:
    """Format des adresses PMU : JJMMAAAA."""
    return d.strftime("%d%m%Y")


class ClientPMU:
    def __init__(self, regles: Optional[Regles] = None, dossier_cache: Path = DOSSIER_CACHE, ouvrir=None):
        R = regles or charger_regles()
        self.base = R.valeur("api", "base")
        self.ua = R.valeur("api", "user_agent", defaut="Mozilla/5.0")
        self.pause = max(0.5, float(R.valeur("api", "pause_entre_requetes", defaut=0.6)))
        self.essais = int(R.valeur("api", "essais", defaut=4))
        self.attente = float(R.valeur("api", "attente_initiale", defaut=2.0))
        self.delai = float(R.valeur("api", "delai_reponse", defaut=30))
        self.cache = Path(dossier_cache)
        self._ouvrir = ouvrir or urllib.request.urlopen     # remplaçable dans les tests
        self._dernier = 0.0
        self._verrou = threading.Lock()
        self.nb_requetes = 0

    # --- cache ---------------------------------------------------------------------------------------
    def chemin_cache(self, d: date, nom: str) -> Path:
        return self.cache / str(d.year) / f"{texte_date(d)}_{nom}.json.gz"

    def lire_cache(self, d: date, nom: str):
        p = self.chemin_cache(d, nom)
        if not p.exists():
            return None, False
        try:
            with gzip.open(p, "rt", encoding="utf-8") as f:
                x = json.load(f)
        except Exception:          # fichier abîmé : on le retélécharge
            return None, False
        return (None if x == VIDE else x), True

    def ecrire_cache(self, d: date, nom: str, donnees) -> None:
        p = self.chemin_cache(d, nom)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=9) as f:
            json.dump(VIDE if donnees is None else donnees, f, ensure_ascii=False, separators=(",", ":"))
        tmp.replace(p)

    # --- réseau --------------------------------------------------------------------------------------
    def _attendre(self):
        reste = self.pause - (time.monotonic() - self._dernier)
        if reste > 0:
            time.sleep(reste)
        self._dernier = time.monotonic()

    def telecharger(self, chemin: str) -> Optional[Any]:
        """GET base + chemin. None si HTTP 204 (ou 404 « pas de programme »). Lève ErreurAPI après les essais."""
        url = self.base + chemin
        attente = self.attente
        derniere = None
        for essai in range(self.essais):
            with self._verrou:
                self._attendre()
                self.nb_requetes += 1
                req = urllib.request.Request(url, headers={"User-Agent": self.ua, "Accept": "application/json"})
                try:
                    with self._ouvrir(req, timeout=self.delai) as r:
                        statut = getattr(r, "status", 200)
                        corps = r.read()
                except urllib.error.HTTPError as e:
                    statut, corps = e.code, b""
                    try:
                        corps = e.read()
                    except Exception:
                        pass
                except Exception as e:     # réseau coupé, délai dépassé...
                    statut, corps, derniere = None, b"", e
            if statut == 204 or (statut == 200 and not corps.strip()):
                return None
            if statut == 200:
                try:
                    return json.loads(corps.decode("utf-8"))
                except ValueError as e:
                    derniere = e
            elif statut in (400, 404):      # date ou course inconnue : pas de données
                journal.info("HTTP %s pour %s", statut, url)
                return None
            else:
                derniere = derniere or ErreurAPI(f"HTTP {statut}")
            if essai < self.essais - 1:
                time.sleep(attente)
                attente *= 2
        raise ErreurAPI(f"{url} : {derniere}")

    def obtenir(self, d: date, nom: str, chemin: str, cache: bool = True, garder: bool = True):
        """Lit le cache si possible, sinon télécharge. « garder » : écrire la réponse dans le cache."""
        if cache:
            x, trouve = self.lire_cache(d, nom)
            if trouve:
                return x
        x = self.telecharger(chemin)
        if garder:
            self.ecrire_cache(d, nom, x)
        return x

    # --- adresses ------------------------------------------------------------------------------------
    @staticmethod
    def chemin_programme(d: date) -> str:
        return texte_date(d)

    @staticmethod
    def chemin_course(d: date, r: int, c: int, suite: str = "") -> str:
        return f"{texte_date(d)}/R{r}/C{c}" + (f"/{suite}" if suite else "")
