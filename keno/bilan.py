"""Bilan des grilles jouées, commun aux 4 jeux (Keno, EuroDreams, EuroMillions, Loto), et rétro-test
« grilles rares contre hasard » affiché dans l'Étude des comportements.

Le bilan lit les grilles enregistrées dans « Mes grilles jouées » de chaque jeu, avec leur résultat réel. Les
réglages utilisés sont notés dans la colonne « note » de la grille quand elle est enregistrée depuis le
générateur (texte qui commence par « Générateur · »). Le but est de suivre et de limiter les pertes : aucune
suggestion ne promet un gain.
"""
from __future__ import annotations

import sqlite3
from calendar import monthrange
from collections import defaultdict
from datetime import date, timedelta
from typing import Callable, Dict, List, Optional, Tuple

PREFIXE = "Générateur · "
JEUX = ("Keno", "EuroDreams", "EuroMillions", "Loto", "Crescendo")
SAISIE = "Saisie à la main"
NON_NOTE = "Générateur (réglages non notés)"


def note_generateur(reglages: str) -> str:
    """Texte rangé dans la colonne « note » d'une grille enregistrée depuis le générateur."""
    return PREFIXE + (reglages or "réglages personnels")


def reglages_depuis(note: Optional[str], origine: Optional[str] = None) -> str:
    if note and str(note).startswith(PREFIXE):
        return str(note)[len(PREFIXE):] or NON_NOTE
    if origine == "generateur":
        return NON_NOTE
    return SAISIE


# --- lecture des grilles jouées ------------------------------------------------------------------------

def _table(cnx: sqlite3.Connection, nom: str) -> bool:
    return cnx.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (nom,)).fetchone() is not None


def grilles_jouees(cnx: sqlite3.Connection) -> List[dict]:
    """Une ligne par grille jouée, tous jeux : jeu, id, date, mise, gain, connu, reglages."""
    from keno import suivi as SK
    from keno.config import charger_regles as regles_keno
    out: List[dict] = []
    if _table(cnx, "grilles_jouees"):
        notes = {r[0]: r[1] for r in cnx.execute("SELECT id, note FROM grilles_jouees")}
        for g in SK.grilles(cnx, regles_keno()):
            out.append({"jeu": "Keno", "id": g.id, "date": g.date_tirage, "mise": float(g.cout),
                        "gain": float(g.gain), "connu": bool(g.resultat_connu),
                        "reglages": reglages_depuis(notes.get(g.id))})
    if _table(cnx, "ed_grilles_jouees"):
        from eurodreams import suivi as S
        from eurodreams.config import charger_regles
        from eurodreams.moteur import charger_historique
        R = charger_regles()
        for g in S.grilles(cnx, R, charger_historique(cnx)):
            out.append({"jeu": "EuroDreams", "id": g.id, "date": g.date_tirage, "mise": float(g.mise),
                        "gain": float(g.gain), "connu": bool(g.resultat_connu), "reglages": reglages_depuis(getattr(g, "note", None))})
    if _table(cnx, "em_grilles_jouees"):
        from euromillions import suivi as S
        from euromillions.config import charger_regles
        from euromillions.moteur import charger_historique
        R = charger_regles()
        for g in S.grilles(cnx, R, charger_historique(cnx)):
            out.append({"jeu": "EuroMillions", "id": g.id, "date": g.date_tirage, "mise": float(g.mise),
                        "gain": float(g.gain_total), "connu": bool(g.resultat_connu),
                        "reglages": reglages_depuis(getattr(g, "note", None))})
    if _table(cnx, "loto_grilles_jouees"):
        from loto import suivi as S
        from loto.config import charger_regles
        from loto.moteur import charger_historique
        R = charger_regles()
        for g in S.grilles(cnx, R, charger_historique(cnx, R)):
            out.append({"jeu": "Loto", "id": g.id, "date": g.date_tirage, "mise": float(g.mise),
                        "gain": float(g.gain_total), "connu": bool(g.resultat_connu),
                        "reglages": reglages_depuis(getattr(g, "note", None), getattr(g, "origine", None))})
    if _table(cnx, "cr_grilles_jouees"):
        from crescendo import suivi as SC
        from crescendo.moteur import charger_historique as charger_cr
        for g in SC.grilles(cnx, charger_cr(cnx)):
            out.append({"jeu": "Crescendo", "id": g.id, "date": g.date_tirage, "mise": float(g.mise),
                        "gain": float(g.gain), "connu": bool(g.resultat_connu),
                        "reglages": reglages_depuis(getattr(g, "note", None), getattr(g, "origine", None))})
    return sorted(out, key=lambda r: (r["date"], r["jeu"], r["id"]))


# --- calculs ----------------------------------------------------------------------------------------------

def totaux(lignes: List[dict]) -> dict:
    connues = [l for l in lignes if l["connu"]]
    mise = sum(l["mise"] for l in connues)
    gain = sum(l["gain"] for l in connues)
    return {"grilles": len(connues), "mise": mise, "gain": gain, "solde": gain - mise,
            "retour": gain / mise if mise else 0.0, "gagnantes": sum(1 for l in connues if l["gain"] > 0),
            "en_attente": len(lignes) - len(connues),
            "mise_en_attente": sum(l["mise"] for l in lignes if not l["connu"])}


def regrouper(lignes: List[dict], cle: Callable[[dict], str]) -> List[dict]:
    groupes: Dict[str, List[dict]] = defaultdict(list)
    for l in lignes:
        groupes[cle(l)].append(l)
    return [{"groupe": k, **totaux(v), "tirages": len({(l["jeu"], l["date"]) for l in v})}
            for k, v in groupes.items()]


def par_mois(lignes: List[dict]) -> List[dict]:
    return sorted(regrouper(lignes, lambda l: l["date"].strftime("%Y-%m")), key=lambda g: g["groupe"], reverse=True)


def par_reglages(lignes: List[dict]) -> List[dict]:
    return sorted(regrouper(lignes, lambda l: l["reglages"]), key=lambda g: -g["grilles"] - g["en_attente"])


def par_jeu(lignes: List[dict]) -> List[dict]:
    return sorted(regrouper(lignes, lambda l: l["jeu"]), key=lambda g: JEUX.index(g["groupe"]))


def depense_mois(lignes: List[dict], jour: date) -> float:
    """Mises engagées sur le mois de `jour`, résultats connus ou non (le budget est commun aux 4 jeux)."""
    return sum(l["mise"] for l in lignes if (l["date"].year, l["date"].month) == (jour.year, jour.month))


def rythme(lignes: List[dict], jour: date, semaines: int = 8) -> dict:
    """Rythme de jeu sur les `semaines` dernières semaines et projection du mois en cours."""
    debut = jour - timedelta(weeks=semaines)
    recentes = [l for l in lignes if debut < l["date"] <= jour + timedelta(days=7)]
    tirages = {(l["jeu"], l["date"]) for l in recentes}
    mise = sum(l["mise"] for l in recentes)
    jours_mois = monthrange(jour.year, jour.month)[1]
    ce_mois = depense_mois(lignes, jour)
    projection = ce_mois * jours_mois / max(jour.day, 1)
    precedents = []
    a, m = jour.year, jour.month
    for _ in range(3):
        a, m = (a - 1, 12) if m == 1 else (a, m - 1)
        d = depense_mois(lignes, date(a, m, 1))
        if d > 0:
            precedents.append(d)
    return {"semaines": semaines, "grilles_par_semaine": len(recentes) / semaines,
            "tirages_par_semaine": len(tirages) / semaines, "mise_par_semaine": mise / semaines,
            "mise_par_tirage": mise / len(tirages) if tirages else 0.0, "ce_mois": ce_mois,
            "projection": projection, "moyenne_3_mois": sum(precedents) / len(precedents) if precedents else None}


def euros(x: float) -> str:
    return f"{x:,.2f} €".replace(",", " ").replace(".", ",")


def suggestions(lignes: List[dict], budget_mois: Optional[float], jour: date,
                toutes: Optional[List[dict]] = None) -> List[Tuple[str, str]]:
    """Ce que le bilan suggère : liste de (niveau, texte), niveau « alerte », « attention » ou « info ».
    `lignes` : grilles du jeu et de la période affichés ; `toutes` : toutes les grilles (pour le budget)."""
    toutes = lignes if toutes is None else toutes
    out: List[Tuple[str, str]] = []
    if not toutes:
        return [("info", "Aucune grille enregistrée pour l'instant. Enregistre tes grilles depuis le générateur : "
                         "le bilan saura alors quels réglages tu as utilisés.")]
    dep = depense_mois(toutes, jour)
    if not budget_mois:
        out.append(("attention", f"Tu n'as pas de budget mensuel. Ce mois-ci tu as déjà engagé {euros(dep)}. "
                                 "Fixer un plafond est le moyen le plus sûr de limiter les pertes."))
    elif dep >= budget_mois:
        out.append(("alerte", f"Budget du mois dépassé : {euros(dep)} engagés pour un plafond de "
                              f"{euros(budget_mois)}. Le plus sage est d'arrêter jusqu'au mois prochain."))
    elif dep >= 0.8 * budget_mois:
        out.append(("attention", f"Budget du mois presque atteint : {euros(dep)} sur {euros(budget_mois)} "
                                 f"({dep / budget_mois:.0%})."))
    else:
        out.append(("info", f"Budget du mois : {euros(dep)} engagés sur {euros(budget_mois)} "
                            f"({dep / budget_mois:.0%})."))
    r = rythme(toutes, jour)
    if r["moyenne_3_mois"] and r["projection"] > 1.25 * r["moyenne_3_mois"] and jour.day >= 7:
        out.append(("attention", f"Tu joues plus que d'habitude : à ce rythme, le mois finirait vers "
                                 f"{euros(r['projection'])}, contre {euros(r['moyenne_3_mois'])} en moyenne sur les "
                                 "mois précédents."))
    t = totaux(lignes)
    if t["grilles"]:
        txt = (f"Sur {t['grilles']} grille(s) dont le résultat est connu, tu as récupéré {t['retour']:.0%} de tes "
               f"mises ({euros(t['gain'])} pour {euros(t['mise'])}).")
        if t["solde"] < 0:
            txt += (" À long terme, ces jeux rendent toujours moins que la mise : une perte est le résultat normal, "
                    "pas le signe d'un mauvais réglage.")
        out.append(("info", txt))
    jeux = [g for g in par_jeu(lignes) if g["grilles"]]
    pertes = sum(-g["solde"] for g in jeux if g["solde"] < 0)
    if len(jeux) > 1 and pertes > 0:
        pire = min(jeux, key=lambda g: g["solde"])
        if pire["solde"] < 0 and -pire["solde"] / pertes >= 0.5:
            out.append(("info", f"{pire['groupe']} représente {-pire['solde'] / pertes:.0%} de tes pertes "
                                f"({euros(-pire['solde'])}). Si tu veux réduire la dépense, c'est là que ça compte "
                                "le plus."))
    regs = [g for g in par_reglages(lignes) if g["grilles"] and g["groupe"] not in (SAISIE, NON_NOTE)]
    if len(regs) >= 2:
        meilleur, moins_bon = max(regs, key=lambda g: g["retour"]), min(regs, key=lambda g: g["retour"])
        out.append(("info", f"Réglages : « {meilleur['groupe']} » a rendu {meilleur['retour']:.0%} et "
                            f"« {moins_bon['groupe']} » {moins_bon['retour']:.0%}. Avec si peu de grilles, cet "
                            "écart vient surtout de la chance : le rétro-test « Grilles rares contre hasard » "
                            "(Étude des comportements) le mesure sur des centaines de tirages."))
    sans = sum(g["grilles"] + g["en_attente"] for g in par_reglages(lignes) if g["groupe"] in (SAISIE, NON_NOTE))
    if sans and sans == len(lignes):
        out.append(("info", "Aucune de ces grilles n'a ses réglages notés. Les grilles enregistrées depuis le "
                            "générateur les notent désormais automatiquement."))
    if t["en_attente"]:
        out.append(("info", f"{t['en_attente']} grille(s) attendent leur tirage ({euros(t['mise_en_attente'])}) : "
                            "elles comptent dans le budget, pas encore dans le bilan."))
    return out


# --- pages Streamlit -----------------------------------------------------------------------------------------

def page_bilan(jeu_defaut: str, p: str, aujourd_hui: Optional[date] = None):
    """Onglet « Bilan » (même contenu dans chaque jeu ; le jeu affiché au départ est celui de la rubrique)."""
    import pandas as pd
    import streamlit as st

    from keno import suivi as SK
    from keno import ui as U
    from keno.config import charger_regles as regles_keno
    from keno.db import connecter

    U.bandeau("Bilan", "Tes mises, tes gains, tes réglages et ton rythme de jeu, à partir de « Mes grilles jouées ». "
                       "Le but : garder le contrôle de la dépense. Rien ici ne prédit un tirage.")
    jour = aujourd_hui or date.today()
    with connecter() as cnx:
        toutes = grilles_jouees(cnx)
        budget = SK.lire_budget(cnx, regles_keno())
    choix = ["Tous les jeux", *JEUX]
    st.session_state.setdefault(f"{p}_bi_jeu", jeu_defaut)
    c1, c2 = st.columns(2)
    jeu = c1.selectbox("Jeu", choix, key=f"{p}_bi_jeu")
    periodes = {"tout": "Depuis le début", "12": "12 derniers mois", "3": "3 derniers mois", "mois": "Ce mois-ci"}
    per = c2.selectbox("Période", list(periodes), format_func=periodes.get, key=f"{p}_bi_per")
    lignes = [l for l in toutes if jeu == "Tous les jeux" or l["jeu"] == jeu]
    if per == "mois":
        lignes = [l for l in lignes if (l["date"].year, l["date"].month) == (jour.year, jour.month)]
    elif per in ("12", "3"):
        lignes = [l for l in lignes if l["date"] > jour - timedelta(days=int(per) * 30.44)]
    t = totaux(lignes)
    cols = st.columns(5)
    cols[0].metric("Misé (résultats connus)", euros(t["mise"]))
    cols[1].metric("Gagné", euros(t["gain"]))
    cols[2].metric("Solde", euros(t["solde"]))
    cols[3].metric("Part des mises récupérée", f"{t['retour']:.0%}" if t["mise"] else "–")
    cols[4].metric("Grilles gagnantes", f"{t['gagnantes']} sur {t['grilles']}")

    st.markdown("#### Ce que le bilan suggère")
    for niveau, texte in suggestions(lignes, budget["max_par_mois"], jour, toutes):
        {"alerte": st.error, "attention": st.warning}.get(niveau, st.info)(texte)

    with st.expander("Budget mensuel (commun aux 4 jeux)", expanded=not budget["max_par_mois"]):
        dep = depense_mois(toutes, jour)
        if budget["max_par_mois"]:
            st.progress(min(1.0, dep / budget["max_par_mois"]),
                        text=f"{euros(dep)} engagés sur {euros(budget['max_par_mois'])} en {jour:%m/%Y}")
        c1, c2 = st.columns([2, 1])
        bm = c1.number_input("Plafond par mois (0 = aucun)", 0.0, 100000.0, float(budget["max_par_mois"] or 0), 5.0,
                             key=f"{p}_bi_budget")
        c2.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        if c2.button("Enregistrer le plafond", key=f"{p}_bi_budget_ok", width="stretch"):
            with connecter() as cnx:
                SK.fixer_budget(cnx, budget["max_par_jour"], bm or None)
            st.success("Plafond enregistré. Un rappel s'affiche quand une grille le fait atteindre.")
            st.rerun()
        st.caption("Le plafond par jour se règle dans « Mes grilles jouées » du Keno ; il reste inchangé ici.")

    def tableau(groupes: List[dict], titre: str):
        if not groupes:
            st.caption("Aucune grille sur cette période.")
            return
        st.dataframe(pd.DataFrame([{
            titre: g["groupe"], "Grilles": g["grilles"], "Tirages joués": g["tirages"], "Misé": euros(g["mise"]),
            "Gagné": euros(g["gain"]), "Solde": euros(g["solde"]),
            "Part récupérée": f"{g['retour']:.0%}" if g["mise"] else "–",
            "Gagnantes": f"{g['gagnantes']}", "En attente": g["en_attente"]} for g in groupes]),
            hide_index=True, width="stretch")

    onglets = ["Par mois", "Par réglage", "Rythme de jeu"] + (["Par jeu"] if jeu == "Tous les jeux" else [])
    tabs = st.tabs(onglets)
    with tabs[0]:
        tableau(par_mois(lignes), "Mois")
    with tabs[1]:
        tableau(par_reglages(lignes), "Réglages utilisés")
        st.caption("Les réglages sont notés quand une grille est enregistrée depuis le générateur (préréglage, "
                   "« Moyenne des tirages », « Ma méthode »). Les grilles plus anciennes ou saisies à la main sont "
                   "regroupées à part.")
    with tabs[2]:
        r = rythme(lignes, jour)
        c = st.columns(4)
        c[0].metric("Grilles par semaine", f"{r['grilles_par_semaine']:.1f}".replace(".", ","))
        c[1].metric("Tirages joués par semaine", f"{r['tirages_par_semaine']:.1f}".replace(".", ","))
        c[2].metric("Mise par semaine", euros(r["mise_par_semaine"]))
        c[3].metric("Mise par tirage joué", euros(r["mise_par_tirage"]))
        st.caption(f"Moyennes sur les {r['semaines']} dernières semaines. Ce mois-ci : {euros(r['ce_mois'])} engagés, "
                   f"soit environ {euros(r['projection'])} sur le mois à ce rythme"
                   + (f" (moyenne des mois précédents : {euros(r['moyenne_3_mois'])})." if r["moyenne_3_mois"]
                      else "."))
    if jeu == "Tous les jeux":
        with tabs[3]:
            tableau(par_jeu(lignes), "Jeu")


def page_rares(cle: str, jeu_fn: Callable, p: str, graine: int = 12345):
    """Onglet « Grilles rares contre hasard » de l'Étude des comportements (Loto, EuroMillions, EuroDreams)."""
    import pandas as pd
    import streamlit as st

    from keno import rares as RA

    @st.cache_data(show_spinner=False)
    def _calcul(cle_: str, n: int, g: int, part: float, graine_: int, _jeu):
        return RA.comparer(_jeu(), n, g, part, graine_)

    st.markdown("Pour chaque tirage passé, des grilles au hasard sont classées par rareté, avec seulement les "
                "tirages d'avant : groupes de 5 et de 4 éléments déjà sortis, triplets, puis paires. Les plus rares "
                "et les plus fréquentes sont confrontées au vrai tirage, avec les gains versés ce jour-là.")
    c1, c2, c3 = st.columns(3)
    n = c1.selectbox("Tirages passés visés", [100, 200, 500, 0], index=1, key=f"{p}_rar_n",
                     format_func=lambda x: "tous" if x == 0 else f"les {x} derniers")
    g = c2.selectbox("Grilles au hasard par tirage", [1000, 2000, 5000], index=1, key=f"{p}_rar_g")
    part = c3.selectbox("Part gardée comme « rares » et « fréquentes »", [0.05, 0.10, 0.20], index=1,
                        key=f"{p}_rar_part", format_func=lambda x: f"{x:.0%}")
    if st.button("Lancer le rétro-test", key=f"{p}_rar_go", type="primary"):
        st.session_state[f"{p}_rar_ok"] = (int(n), int(g), float(part), int(graine))
    params = st.session_state.get(f"{p}_rar_ok")
    if params is None:
        st.caption("Le calcul prend de quelques secondes à une minute selon le nombre de tirages.")
        return
    with st.spinner("Rétro-test en cours..."):
        cmp = _calcul(f"{p}|{cle}", *params, _jeu=jeu_fn)
    if params != (int(n), int(g), float(part), int(graine)):
        st.caption("Résultat du dernier lancement ; cliquez de nouveau pour appliquer les nouveaux réglages.")
    st.caption(f"{cmp.nb_tirages} tirages, du {cmp.debut:%d/%m/%Y} au {cmp.fin:%d/%m/%Y}, {cmp.grilles_par_tirage} "
               f"grilles par tirage, {cmp.part:.0%} gardées comme rares et comme fréquentes.")
    st.dataframe(pd.DataFrame([{
        "Groupe": r.nom, "Grilles": f"{r.grilles:,}".replace(",", " "), "Misé": euros(r.mise),
        "Gagné": euros(r.gain), "Part récupérée": f"{r.retour:.1%}".replace(".", ","),
        "Grilles gagnantes": f"{r.part_gagnantes:.2%}".replace(".", ","),
        "Bons numéros en moyenne": f"{r.bons_moyens:.3f}".replace(".", ","), "Plus gros gain": euros(r.plus_gros)}
        for r in cmp.groupes.values()]), hide_index=True, width="stretch")
    st.info(RA.conclusion(cmp))
    st.caption("Le gros lot n'est presque jamais touché dans une simulation de cette taille : la part récupérée est "
               "donc plus basse que le taux de retour officiel. La comparaison entre groupes, elle, reste juste.")
