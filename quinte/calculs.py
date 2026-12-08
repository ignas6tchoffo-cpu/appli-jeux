"""Calculs gardés en mémoire, séparés en deux :

- « historique » (étude, rétro-test, variables du modèle sur 12 ans) : recalculé seulement quand une NOUVELLE course
  terminée arrive en base (ou quand le modèle change). La clé (cle_historique) est relue dans la base à chaque appel :
  impossible d'utiliser des calculs périmés, ils sont refaits avant de servir.
- « direct » (course du jour ou prochaine course : cotes, non-partants, probabilités) : léger, recalculé dès que les
  cotes ou les non-partants changent, avec l'historique à jour.

Ce module n'utilise pas Streamlit (testable) ; les pages l'appellent.
"""
from __future__ import annotations

import threading
from datetime import date, timedelta
from typing import Callable, Dict, Optional

import pandas as pd

from . import donnees as D
from . import etude as E
from . import modele as MO
from . import numero_max as NM
from . import audacieuse as AU
from . import retro as RT
from . import retro_audace as RA
from . import retro_formules as RF
from . import melange as ML
from .config import Regles, charger_regles
from .db import connecter

_verrou = threading.RLock()
_memo: Dict[str, tuple] = {}         # nom -> (clé, valeur)
COMPTEUR = {"historique": 0}         # nombre de recalculs (pour les tests)


def cle_historique(cnx) -> str:
    """Change seulement quand une course terminée est ajoutée ou mise à jour, ou quand le modèle change."""
    r = cnx.execute("SELECT COUNT(*), MAX(date_course), TOTAL(nb_partants) FROM courses "
                    "WHERE arrivee IS NOT NULL AND arrivee != ''").fetchone()
    n_rap = "%d/%.2f" % tuple(cnx.execute("SELECT COUNT(*), TOTAL(dividende_1e) FROM rapports").fetchone())
    try:
        m = MO.FICHIER_MODELE.stat().st_mtime if MO.FICHIER_MODELE.exists() else 0
    except OSError:
        m = 0
    return f"{r[0]}|{r[1]}|{r[2]}|{n_rap}|{m}"


_verrous: Dict[str, threading.Lock] = {}


def _garde(nom: str, cle: str, calcul: Callable):
    """Un verrou par calcul : lire un résultat prêt ne doit jamais attendre un AUTRE calcul en cours."""
    x = _memo.get(nom)
    if x is not None and x[0] == cle:
        return x[1]
    with _verrou:
        v_nom = _verrous.setdefault(nom, threading.Lock())
    with v_nom:
        x = _memo.get(nom)
        if x is not None and x[0] == cle:
            return x[1]
        v = calcul()
        _memo[nom] = (cle, v)
        return v


def a_jour(nom: str, cnx) -> bool:
    """Le calcul « nom » gardé en mémoire correspond-il à la base actuelle ?"""
    x = _memo.get(nom)
    return x is not None and x[0] == cle_historique(cnx)


def vider():
    with _verrou:
        _memo.clear()


def _nom(nom: str, cote: str, defaut: str) -> str:
    return nom if cote == defaut else f"{nom}_{cote}"


def historique(cnx=None, R: Optional[Regles] = None, cote: str = D.COTE_FIN):
    """(f, rapports par course, pronostics, non-partants) des courses TERMINÉES. Toujours à jour avec la base.
    cote = « finale » (études, apprentissage du modèle) ou « reference » : la cote vue environ 15 min avant le
    départ (relevé automatique de l'appli s'il existe, sinon cote de référence du PMU) — pour les rétro-tests."""
    R = R or charger_regles()
    c = cnx or connecter()

    def calcul():
        COMPTEUR["historique"] += 1
        p = D.partants(c)
        if len(p):
            p = p[p["arrivee"].notna() & (p["arrivee"] != "")]
            if cote == D.COTE_REF:
                p = D.cote_decision(p, D.cotes_h15(c))
        rap = D.rapports(c)
        pr = D.pronostics(c)
        np_ = D.non_partants(c)
        f = MO.construire(p, R) if len(p) else p
        return f, D.rapports_par_course(rap), D.classement_pronostic(pr), np_

    return _garde(_nom("historique", cote, D.COTE_FIN), cle_historique(c), calcul)


def etude(cnx=None, R: Optional[Regles] = None):
    R = R or charger_regles()
    c = cnx or connecter()

    def calcul():
        f, rap, prono, np_ = historique(c, R)
        pc = E.par_course(f, R)
        return (pc, E.pronostic_pmu(f, prono), E.strategies_naives(f, rap, prono, np_, R), E.par_bande_cote(f, R),
                E.profil_outsiders(f, R))

    return _garde("etude", cle_historique(c), calcul)


def retro(cnx=None, R: Optional[Regles] = None, cote: str = D.COTE_REF):
    R = R or charger_regles()
    c = cnx or connecter()

    def calcul():
        f, rap, prono, np_ = historique(c, R, cote)
        m = MO.Modele.charger()
        if m is None or not len(f):
            return None
        return RT.retro_test(f, m, rap, prono, np_, str(R.valeur("modele", "test_debut")), R=R)

    return _garde(_nom("retro", cote, D.COTE_REF), cle_historique(c), calcul)


def option_max(cnx=None, R: Optional[Regles] = None):
    """Tirages Max + gains du ticket Quinté+ unitaire de notre méthode (et des favoris) ces jours-là."""
    R = R or charger_regles()
    c = cnx or connecter()

    def calcul():
        t = NM.tirages(c)
        out = {"tirages": t}
        f, rap, _, np_ = historique(c, R)
        if len(t) and len(f):
            from .tickets import Ticket, gain_ticket
            d = f[f["course_id"].isin(set(t["course_id"])) & f["cote"].notna()].copy()
            m = MO.Modele.charger()
            lignes = []
            for cid, g in d.groupby("course_id"):
                cid = int(cid)
                lignes_r = [x for x in rap.get(cid, []) if x["canal"] == "pdv" and "tirelire" not in str(x["libelle"]).lower()]
                if len(g) < 5 or not any(x["type_pari"] == "QUINTE_PLUS" for x in lignes_r):
                    continue
                fav = [int(x) for x in g.sort_values("rang_cote")["num"]]
                row = {"course_id": cid, "date_course": g["date_course"].iloc[0],
                       "favoris": gain_ticket(Ticket("QUINTE_PLUS", "unitaire", fav[:5]), lignes_r, np_.get(cid, []), R,
                                              favoris=fav)[0]}
                if m is not None:
                    me = [int(x) for x in g.assign(force=m.force(g)).sort_values("force", ascending=False)["num"]]
                    row["methode"] = gain_ticket(Ticket("QUINTE_PLUS", "unitaire", me[:5]), lignes_r, np_.get(cid, []),
                                                 R, favoris=fav)[0]
                lignes.append(row)
            out["gains"] = pd.DataFrame(lignes)
        return out

    return _garde("option_max", cle_historique(c), calcul)


def audace(cnx=None, R: Optional[Regles] = None, cote: str = D.COTE_REF):
    """Rétro-test « avec ton budget » des deux méthodes (+ favoris, hasard), profil des chevaux choisis, et calibrage
    des rapports estimés (appris sur la période d'apprentissage seulement)."""
    R = R or charger_regles()
    c = cnx or connecter()

    def calcul():
        f, rap, _, np_ = historique(c, R, cote)
        m = MO.Modele.charger()
        if m is None or not len(f):
            return None
        t = NM.tirages(c)
        tir = dict(zip(t["course_id"].astype(int), t["coefs"])) if len(t) else {}
        r = RA.retro_budget(f, m, rap, np_, tir, str(R.valeur("modele", "test_debut")), R=R)
        app = RA.probas(f[f["cote"].notna() & (f["date_course"] >= str(R.valeur("modele", "entrainement_debut")))], m)
        r["calibrage"] = AU.calibrage(app, rap, str(R.valeur("modele", "entrainement_debut")),
                                      str(R.valeur("modele", "entrainement_fin")))
        r["reglages"] = AU.reglages(R)
        return r

    return _garde(_nom("audace", cote, D.COTE_REF), cle_historique(c), calcul)


def formules(cnx=None, R: Optional[Regles] = None, cote: str = D.COTE_REF):
    """Rétro-test par type de ticket (unitaire, combinés, champs réduits) pour toutes les stratégies."""
    R = R or charger_regles()
    c = cnx or connecter()

    def calcul():
        f, rap, prono, np_ = historique(c, R, cote)
        m = MO.Modele.charger()
        if m is None or not len(f):
            return None
        t = NM.tirages(c)
        tir = dict(zip(t["course_id"].astype(int), t["coefs"])) if len(t) else {}
        return RF.retro_formules(f, m, rap, np_, tir, prono, str(R.valeur("modele", "test_debut")), R=R)

    return _garde(_nom("formules", cote, D.COTE_REF), cle_historique(c), calcul)


def melange(choisies, cnx=None, R: Optional[Regles] = None, cote: str = D.COTE_REF):
    """Rétro-test (même période que les autres, tous les types de ticket, option Max) d'un mélange de méthodes,
    avec les DEUX façons (addition et partage)."""
    R = R or charger_regles()
    c = cnx or connecter()
    choisies = list(choisies)

    def calcul():
        f, rap, prono, np_ = historique(c, R, cote)
        m = MO.Modele.charger()
        if m is None or not len(f):
            return None
        t = NM.tirages(c)
        tir = dict(zip(t["course_id"].astype(int), t["coefs"])) if len(t) else {}
        return ML.retro_melanges(f, m, rap, np_, tir, prono, str(R.valeur("modele", "test_debut")),
                                 melanges=[(choisies, fa) for fa in ML.FACONS], R=R)

    nom = _nom("melange_" + "|".join(choisies), cote, D.COTE_REF)
    return _garde(nom, cle_historique(c), calcul)


def tous_melanges(cle_type: str, cnx=None, R: Optional[Regles] = None, cote: str = D.COTE_REF):
    """Tous les mélanges de 2 et 3 méthodes × 2 façons, plus chaque méthode seule (pour comparer), pour UN type de
    ticket, depuis 2016 (sans option Max). Recalculé une fois par jour (nouvelle course terminée)."""
    R = R or charger_regles()
    c = cnx or connecter()

    def calcul():
        f, rap, prono, np_ = historique(c, R, cote)
        m = MO.Modele.charger()
        if m is None or not len(f):
            return None
        debut = str(R.valeur("modele", "entrainement_debut"))
        res = ML.retro_melanges(f, m, rap, np_, {}, prono, debut, types=[cle_type], R=R, avec_max=False)
        seules = ML.retro_melanges(f, m, rap, np_, {}, prono, debut, types=[cle_type], R=R, avec_max=False,
                                   melanges=[([s], "addition") for s in ML.SOURCES])
        return {"melanges": res, "seules": seules, "debut": debut}

    return _garde(_nom("tous_melanges_" + cle_type, cote, D.COTE_REF), cle_historique(c), calcul)


def calibrage(cnx=None, R: Optional[Regles] = None) -> dict:
    r = audace(cnx, R)
    return (r or {}).get("calibrage") or {}


def rechauffer(R: Optional[Regles] = None) -> None:
    """Prépare à l'avance (en arrière-plan) tous les calculs « historique » : les pages s'ouvrent ensuite tout de suite."""
    c = connecter()
    try:
        historique(c, R)
        etude(c, R)
        retro(c, R)
        option_max(c, R)
        audace(c, R)
        formules(c, R)
    finally:
        c.close()


_fond = {"thread": None}


def rechauffer_en_fond(R: Optional[Regles] = None) -> bool:
    """Lance rechauffer() dans un fil d'arrière-plan si les calculs ne sont pas à jour (un seul à la fois)."""
    t = _fond["thread"]
    if t is not None and t.is_alive():
        return False
    c = connecter()
    try:
        if all(a_jour(n, c) for n in ("historique", "etude", "retro", "option_max", "audace", "formules")):
            return False
    finally:
        c.close()
    t = threading.Thread(target=rechauffer, args=(R,), daemon=True, name="quinte-calculs")
    _fond["thread"] = t
    t.start()
    return True


# --- direct : une course pas encore courue ---------------------------------------------------------------

_memo_direct: Dict[int, tuple] = {}


def _cle_course(cnx, course_id: int) -> str:
    r = cnx.execute("SELECT COUNT(*), SUM(non_partant), TOTAL(cote_direct), TOTAL(cote_reference) FROM partants "
                    "WHERE course_id=?", (course_id,)).fetchone()
    return "|".join(str(x) for x in r)


def predictions(course_id: int, cnx=None, R: Optional[Regles] = None, tirages: int = 4000) -> Optional[pd.DataFrame]:
    """Probabilités de notre méthode pour une course (terminée ou non), calculées avec l'historique À JOUR
    (vérifié à chaque appel). None si pas de modèle ou pas de cotes."""
    R = R or charger_regles()
    c = cnx or connecter()
    m = MO.Modele.charger()
    if m is None:
        return None
    ch = cle_historique(c)
    cle = f"{ch}|{_cle_course(c, course_id)}|{tirages}"
    with _verrou:
        x = _memo_direct.get(course_id)
        if x is not None and x[0] == cle:
            return x[1]
    f, _, _, _ = historique(c, R)            # recalculé ici si une nouvelle course terminée est arrivée
    g = f[f["course_id"] == course_id] if len(f) else f
    if not len(g):
        ligne = c.execute("SELECT date_course FROM courses WHERE id=?", (course_id,)).fetchone()
        if ligne is None:
            return None
        if not c.execute("SELECT 1 FROM partants WHERE course_id=? AND non_partant=0 AND cote_direct > 0",
                         (course_id,)).fetchone():
            return None                     # cotes pas encore publiées
        live = D.partants(c, depuis=ligne[0])
        live = live[live["course_id"] == course_id]
        if not len(live) or live["cote"].isna().all():
            return None
        # historique utile : 400 derniers jours + toutes les courses passées des chevaux du jour
        jour = date.fromisoformat(ligne[0])
        base = [col for col in live.columns if col in f.columns] if len(f) else list(live.columns)
        h = f[(f["date_course"] >= (jour - timedelta(days=400)).isoformat()) | f["nom"].isin(set(live["nom"]))] \
            if len(f) else f
        h = h[h["date_course"] < ligne[0]][base] if len(h) else h
        tout = pd.concat([h, live[base].astype(h.dtypes.to_dict(), errors="ignore")], ignore_index=True) if len(h) else live[base]
        g = MO.construire(tout, R)
        g = g[g["course_id"] == course_id]
    if not len(g) or g["cote"].isna().all():
        return None
    g = g.copy()
    g["force"] = m.force(g)
    pr = MO.probabilites(g, g["force"].to_numpy(), tirages=tirages)
    g["p_gagne"] = pr["p_gagne"].to_numpy()
    g["p_top5"] = pr["p_top5"].to_numpy()
    g["sous_cote"] = MO.sous_cotes(g["p_gagne"].to_numpy(), g["p_marche"].to_numpy(), R)
    with _verrou:
        _memo_direct[course_id] = (cle, g)
        for k in [k for k in _memo_direct if k != course_id][:-5]:
            _memo_direct.pop(k, None)
    return g
