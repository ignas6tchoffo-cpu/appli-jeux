"""Lecture prudente des JSON du PMU. L'API n'est pas documentée : chaque champ absent est noté (pas d'erreur).

Toutes les fonctions renvoient des dictionnaires « prêts pour la base » (voir db.py)."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

journal = logging.getLogger("quinte")
QUINTE = ("QUINTE_PLUS", "E_QUINTE_PLUS")


class Manques:
    """Collecte les champs absents, pour les écrire dans le journal sans interrompre l'import."""

    def __init__(self):
        self.champs: Dict[str, int] = {}

    def note(self, ou: str, champ: str):
        k = f"{ou}.{champ}"
        self.champs[k] = self.champs.get(k, 0) + 1

    def texte(self) -> str:
        return ", ".join(f"{k}×{n}" if n > 1 else k for k, n in sorted(self.champs.items()))


def _get(d: Any, cle: str, manques: Optional[Manques] = None, ou: str = "", defaut=None):
    if isinstance(d, dict) and cle in d and d[cle] is not None:
        return d[cle]
    if manques is not None:
        manques.note(ou, cle)
    return defaut


def _entier(x) -> Optional[int]:
    try:
        return None if x is None or x == "" else int(x)
    except (TypeError, ValueError):
        return None


def _reel(x) -> Optional[float]:
    try:
        return None if x is None or x == "" else float(x)
    except (TypeError, ValueError):
        return None


def heure_locale(ms: Optional[int], decalage_ms: Optional[int]) -> Optional[datetime]:
    """Heure de départ (heure de Paris) depuis les millisecondes UTC et le décalage donnés par le PMU."""
    if ms is None:
        return None
    dec = timedelta(milliseconds=int(decalage_ms or 0))
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).replace(tzinfo=None) + dec


def est_quinte(course: dict) -> bool:
    return any(str(p.get("typePari") or p.get("codePari") or "") in QUINTE for p in course.get("paris") or [])


def trouver_quinte(programme: Optional[dict]) -> List[Tuple[dict, dict]]:
    """Liste des (réunion, course) qui proposent le Quinté+. Normalement une seule par jour."""
    out = []
    if not isinstance(programme, dict):
        return out
    p = programme.get("programme", programme)
    for r in p.get("reunions") or []:
        for c in r.get("courses") or []:
            if est_quinte(c):
                out.append((r, c))
    return out


def extrait_programme(programme: Optional[dict]) -> Optional[dict]:
    """Ce qui est gardé du programme du jour : la ou les courses Quinté+ et l'en-tête de leur réunion."""
    trouve = trouver_quinte(programme)
    if not trouve:
        return None
    out = []
    for r, c in trouve:
        tete = {k: v for k, v in r.items() if k != "courses"}
        out.append({"reunion": tete, "course": c})
    return {"quinte": out, "dates": (programme.get("programme") or {}).get("datesProgrammesDisponibles")}


def texte_arrivee(ordre) -> Optional[str]:
    """[[4],[12],[6,11],...] -> « 4-12-6=11-... » (= pour les ex aequo)."""
    if not ordre:
        return None
    morceaux = []
    for x in ordre:
        if isinstance(x, list):
            morceaux.append("=".join(str(int(n)) for n in x))
        else:
            morceaux.append(str(int(x)))
    return "-".join(morceaux)


def lire_arrivee(texte: Optional[str]) -> List[int]:
    """« 4-12-6=11-8 » -> [4, 12, 6, 11, 8] (ordre d'arrivée, ex aequo à la suite)."""
    if not texte:
        return []
    out = []
    for m in texte.split("-"):
        for n in m.split("="):
            if n.strip().isdigit():
                out.append(int(n))
    return out


def _meteo(r: dict) -> Optional[str]:
    m = r.get("meteo")
    if not isinstance(m, dict):
        return None
    morceaux = []
    if m.get("nebulositeLibelleCourt"):
        morceaux.append(str(m["nebulositeLibelleCourt"]))
    if m.get("temperature") is not None:
        morceaux.append(f"{m['temperature']} °C")
    if m.get("forceVent") is not None:
        morceaux.append(f"vent {m['forceVent']} km/h {m.get('directionVent') or ''}".strip())
    return ", ".join(morceaux) or None


def lire_course(reunion: dict, c: dict, manques: Optional[Manques] = None) -> dict:
    """Une ligne de la table courses."""
    M = manques or Manques()
    dec = c.get("timezoneOffset", reunion.get("timezoneOffset"))
    depart = heure_locale(_get(c, "heureDepart", M, "course"), dec)
    hip = c.get("hippodrome") or reunion.get("hippodrome") or {}
    paris = c.get("paris") or []
    q = {p.get("typePari"): p for p in paris if p.get("typePari") in QUINTE}
    cagn = []
    for x in c.get("cagnottes") or []:
        if x.get("montant"):
            cagn.append(f"{x.get('typePari')} : {x.get('montant')} €" + (" (Internet)" if x.get("cagnotteInternet") else ""))
    for p in paris:
        if p.get("cagnotte"):
            t = f"{p.get('typePari')} : {p.get('cagnotte')} €"
            if not any(t.split(" :")[0] == y.split(" :")[0] for y in cagn):
                cagn.append(t)
    declares = _entier(_get(c, "nombreDeclaresPartants", M, "course"))
    np_ = 0
    for inc in c.get("incidents") or []:
        if inc.get("type") == "NON_PARTANT":
            np_ += len(inc.get("numeroParticipants") or [])
    cat = c.get("categorieParticularite")
    num_c = c.get("numOrdre")
    evt = {"cagnottes": [{k: x.get(k) for k in ("typePari", "montant", "typeCagnotte", "cagnotteInternet")}
                         for x in (c.get("cagnottes") or []) if x.get("montant")],
           "paris_evenement": sorted({str(x.get("codePari")) for x in (reunion.get("parisEvenement") or [])
                                      if (x.get("course") or {}).get("numOrdre") == num_c and x.get("codePari")}),
           "pari_special": bool(c.get("pariSpecial")),
           # paris vendus sur la course (prix, Flexi autorisés) pour la saisie des tickets à la main
           "paris_offerts": [{"pari": str(p.get("typePari") or p.get("codePari"))[2:]
                              if str(p.get("typePari") or p.get("codePari") or "").startswith("E_")
                              else str(p.get("typePari") or p.get("codePari")),
                              "canal": "internet" if str(p.get("typePari") or p.get("codePari") or "").startswith("E_")
                              else "pdv",
                              "mise": (p.get("miseBase") or 0) / 100.0,
                              "flexi": sorted(int(x) for x in (p.get("valeursFlexiAutorisees") or [])),
                              "chevaux": p.get("nbChevauxReglementaire"), "combine": bool(p.get("combine")),
                              "ordre": bool(p.get("ordre"))}
                             for p in paris if p.get("typePari") or p.get("codePari")]}
    date_c = None
    if reunion.get("dateReunion"):
        date_c = heure_locale(reunion["dateReunion"], reunion.get("timezoneOffset", dec))
    return {
        "date_course": (date_c or depart).date().isoformat() if (date_c or depart) else None,
        "reunion": _entier(c.get("numReunion", reunion.get("numOfficiel"))),
        "course": _entier(_get(c, "numOrdre", M, "course")),
        "hippodrome_code": hip.get("codeHippodrome") or hip.get("code"),
        "hippodrome": hip.get("libelleCourt") or hip.get("libelleLong"),
        "libelle": c.get("libelle"),
        "discipline": _get(c, "discipline", M, "course"),
        "specialite": c.get("specialite"),
        "distance": _entier(_get(c, "distance", M, "course")),
        "corde": c.get("corde"),
        "parcours": c.get("parcours"),
        "categorie": cat,
        "autostart": 1 if cat and "AUTOSTART" in str(cat) else 0,
        "nb_declares": declares,
        "nb_partants": (declares - np_) if declares is not None else None,
        "allocation": _entier(c.get("montantPrix")),
        "heure_depart": depart.strftime("%Y-%m-%dT%H:%M") if depart else None,
        "depart_ms": _entier(c.get("heureDepart")),
        "statut": c.get("statut"),
        "meteo": _meteo(reunion),
        "conditions": c.get("conditions"),
        "duree_course_ms": _entier(c.get("dureeCourse")),
        "arrivee": texte_arrivee(c.get("ordreArrivee")),
        "e_paris": 1 if c.get("hasEParis") or "E_QUINTE_PLUS" in q else 0,
        "cagnotte_quinte": _reel((q.get("QUINTE_PLUS") or {}).get("cagnotte")),
        "cagnotte_quinte_internet": _reel((q.get("E_QUINTE_PLUS") or {}).get("cagnotte")),
        "cagnottes": "; ".join(cagn) or None,
        "option_max": json.dumps((q.get("QUINTE_PLUS") or {}).get("infosOptionMax"), ensure_ascii=False)
        if (q.get("QUINTE_PLUS") or {}).get("infosOptionMax") else None,
        "evenements": json.dumps(evt, ensure_ascii=False),
    }


def lire_partants(donnees: Optional[dict], manques: Optional[Manques] = None) -> List[dict]:
    M = manques or Manques()
    if not isinstance(donnees, dict):
        return []
    out = []
    for p in donnees.get("participants") or []:
        num = _entier(_get(p, "numPmu", M, "partant"))
        if num is None:
            continue
        statut = p.get("statut")
        incident = p.get("incident")
        direct = p.get("dernierRapportDirect") or {}
        ref = p.get("dernierRapportReference") or {}
        gains = p.get("gainsParticipant") or {}
        poids = p.get("poidsConditionMonte")
        if poids is None:
            poids = p.get("handicapPoids")
        out.append({
            "num": num,
            "nom": _get(p, "nom", M, "partant"),
            "id_cheval": p.get("idCheval"),
            "statut": statut,
            "non_partant": 1 if statut == "NON_PARTANT" or incident == "NON_PARTANT" else 0,
            "disqualifie": 1 if incident and "DISQUALIFIE" in str(incident) else 0,
            "incident": incident,
            "ordre_arrivee": _entier(p.get("ordreArrivee")),
            "cote_direct": _reel(direct.get("rapport")),
            "cote_reference": _reel(ref.get("rapport")),
            "favori": 1 if direct.get("favoris") else 0,
            "driver": p.get("driver") or p.get("jockey"),
            "driver_change": 1 if p.get("driverChange") else 0,
            "entraineur": p.get("entraineur"),
            "proprietaire": p.get("proprietaire"),
            "eleveur": p.get("eleveur"),
            "age": _entier(p.get("age")),
            "sexe": p.get("sexe"),
            "race": p.get("race"),
            "musique": p.get("musique"),
            "deferre": p.get("deferre"),
            "oeilleres": p.get("oeilleres"),
            "handicap_distance": _entier(p.get("handicapDistance")),
            "poids": (_reel(poids) / 10 if _reel(poids) and _reel(poids) > 200 else _reel(poids)),
            "place_corde": _entier(p.get("placeCorde")),
            "gains_carriere": _centimes(gains.get("gainsCarriere")),
            "gains_victoires": _centimes(gains.get("gainsVictoires")),
            "gains_place": _centimes(gains.get("gainsPlace")),
            "gains_annee": _centimes(gains.get("gainsAnneeEnCours")),
            "gains_annee_prec": _centimes(gains.get("gainsAnneePrecedente")),
            "nb_courses": _entier(p.get("nombreCourses")),
            "nb_victoires": _entier(p.get("nombreVictoires")),
            "nb_places": _entier(p.get("nombrePlaces")),
            "supplement": _entier(p.get("supplement")),
            "temps_obtenu": _entier(p.get("tempsObtenu")),
            "reduction_km": _entier(p.get("reductionKilometrique")),
            "avis_entraineur": p.get("avisEntraineur"),
            "inedit": 1 if p.get("indicateurInedit") else 0,
            "pere": p.get("nomPere"),
            "mere": p.get("nomMere"),
        })
    return out


def sans_e(pari: str) -> str:
    """« E_QUINTE_PLUS » (Internet) -> « QUINTE_PLUS »."""
    return pari[2:] if pari.startswith("E_") else pari


def _centimes(x) -> Optional[int]:
    v = _entier(x)
    return None if v is None else v // 100


def lire_rapports(donnees, canal: str, manques: Optional[Manques] = None) -> List[dict]:
    """Rapports définitifs. Montants du PMU en centimes -> euros. Le « E_ » d'Internet est retiré du type."""
    M = manques or Manques()
    if not isinstance(donnees, list):
        return []
    out = []
    vus = set()
    for x in donnees:
        tp = sans_e(str(_get(x, "typePari", M, "rapport", "")))
        if not tp:
            continue
        mise = _reel(x.get("miseBase"))
        for y in x.get("rapports") or []:
            lib = str(y.get("libelle") or "").strip()
            lib = lib[2:] if lib.startswith("e-") else lib
            comb = str(y.get("combinaison") or "")
            cle = (tp, lib, comb)
            if cle in vus:
                continue
            vus.add(cle)
            d1 = _reel(y.get("dividendePourUnEuro"))
            db_ = _reel(y.get("dividendePourUneMiseDeBase"))
            if d1 is None:
                M.note("rapport", "dividendePourUnEuro")
            out.append({"canal": canal, "type_pari": tp, "libelle": lib, "combinaison": comb,
                        "dividende_1e": None if d1 is None else d1 / 100,
                        "dividende_base": None if db_ is None else db_ / 100,
                        "mise_base": None if mise is None else mise / 100,
                        "nb_gagnants": _reel(y.get("nombreGagnants")),
                        "rembourse": 1 if x.get("rembourse") else 0})
    return out


def lire_pronostics(selection: Optional[dict], detailles: Optional[dict]) -> List[dict]:
    out = []
    if isinstance(selection, dict):
        for s in selection.get("selection") or []:
            n, r = _entier(s.get("num_partant")), _entier(s.get("rang"))
            if n is not None and r is not None:
                out.append({"source": "PMU", "auteur": str(selection.get("source") or ""), "rang": r, "num": n,
                            "info": s.get("cote_prob")})
    if isinstance(detailles, dict):
        for syn in detailles.get("syntheses") or []:
            src = "SYNTHESE_" + str(syn.get("intitule") or "").upper()
            for i, x in enumerate(syn.get("classement") or [], 1):
                n = _entier(x.get("numPmu"))
                if n is not None:
                    out.append({"source": src, "auteur": "", "rang": i, "num": n, "info": str(x.get("nbPoints"))})
        for a in detailles.get("avis") or []:
            auteur = str(a.get("societe") or a.get("journaliste") or "?")
            for i, x in enumerate(a.get("pronostics") or [], 1):
                n = _entier(x.get("numPmu"))
                if n is not None:
                    out.append({"source": "PRESSE", "auteur": auteur, "rang": i, "num": n, "info": None})
    # doublons éventuels (même source, auteur, rang)
    vus, propre = set(), []
    for x in out:
        k = (x["source"], x["auteur"], x["rang"])
        if k not in vus:
            vus.add(k)
            propre.append(x)
    return propre
