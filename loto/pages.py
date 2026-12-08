"""Pages Streamlit de la rubrique Loto. Appelée par app.py quand le jeu choisi est Loto.
Même organisation que la rubrique EuroMillions (thème vert émeraude et or). La méthode de rareté du cahier des
charges est proposée par défaut (« Ma méthode ») ; tous les autres filtres sont sur « Indifférent » au départ et
chacun peut être ajouté ou retiré. Tous les critères sont des intervalles."""
from __future__ import annotations

import html
from datetime import date, datetime, time, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from keno import bilan as B
from keno import motifs as K
from keno import ui as U
from keno.config import charger_regles as charger_regles_keno

from . import analyses as A
from . import correlation as C
from . import etude as E
from . import export as X
from . import historique as H
from . import suivi as S
from . import moyenne as M
from . import optimum as O
from .config import COMBOS, Fenetre, charger_regles, court, moins, nom_combo, texte_duree
from .db import connecter
from .generateur import zones_motifs, FORMES, THEMES, CriteresLoto, compter_restantes, controler_grille, generer, texte_plage
from .moteur import (ReglesMethode, TablesRarete, analyser_grille, case_chance, charger_historique, nom_niveau,
                     texte_niveaux,
                     date_si_tirage_passe, distribution_paires, elements_communs, gains_historiques,
                     grilles_hasard, montant, montant_second, paires_quasi, reference_par_defaut,
                     variantes_proches, zones_niveaux, avec_seconds)

R = charger_regles()
RK = charger_regles_keno()
INDIF = "Indifférent"
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
        "novembre", "décembre"]
PAGES = {
    "Accueil": "🏠  Accueil",
    "Recherche de tirages": "🔎  Recherche de tirages",
    "Analyser une grille": "🎯  Analyser une grille",
    "Rétro-test": "⏪  Rétro-test",
    "Étude des comportements": "🧪  Étude des comportements",
    "Repères du jour J": "📅  Repères du jour J",
    "Générateur de grilles": "🎲  Générateur de grilles",
    "Mes grilles jouées": "🎫  Mes grilles jouées",
    "Bilan": "📒  Bilan",
    "Statistiques": "📊  Statistiques",
    "Quasi-répétitions": "🔁  Quasi-répétitions",
    "Règles et avertissements": "📘  Règles et avertissements",
}
VERT, OR = "#b71c1c", "#0288d1"      # couleurs des graphiques Loto (rouge et bleu)
MA_METHODE, TOUT_INDIF, PERSO = "Ma méthode", "Tout sur Indifférent", "Personnalisé (mes propres réglages)"
MOYENNE = "Moyenne des tirages"
OPTIMUM = "Méthode optimum"
PRESETS = [MA_METHODE, "Souple", "Moyen", "Strict", MOYENNE, OPTIMUM, TOUT_INDIF]
PREFIXES_PAGES = {"lo_c_": ("Analyser une grille", "Générateur de grilles"),
                  "sel_lo_": ("Analyser une grille", "Générateur de grilles", "Mes grilles jouées",
                              "Quasi-répétitions", "Recherche de tirages"),
                  "ch_lo_": ("Analyser une grille", "Générateur de grilles", "Mes grilles jouées",
                             "Quasi-répétitions", "Recherche de tirages"),
                  "lo_g_": ("Générateur de grilles",),
                  "lo_jj_": ("Repères du jour J",),
                  "lo_m_": ("Rétro-test", "Étude des comportements")}


# --- outils -------------------------------------------------------------------------------

def cnx():
    return connecter()


def euros(x: float, dec: int = 2) -> str:
    return f"{x:,.{dec}f} €".replace(",", " ").replace(".", ",")


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f} %".replace(".", ",")


def entier(x) -> str:
    return f"{int(x):,}".replace(",", " ")


def date_longue(d: date) -> str:
    return f"{JOURS[d.weekday()]} {d.day} {MOIS[d.month - 1]} {d.year}"


def heure(hh: str) -> str:
    return hh.replace(":", "h")


def txt(nums) -> str:
    return " ".join(str(int(n)) for n in nums)


def prochain_tirage(maintenant: Optional[datetime] = None) -> date:
    maintenant = maintenant or datetime.now()
    limite = time.fromisoformat(R.heure_limite_jeu)
    j = maintenant.date()
    if R.est_jour_de_tirage(j) and maintenant.time() < limite:
        return j
    return R.prochain_jour_de_tirage(j, inclus=False)


@st.cache_data(show_spinner=False)
def _historique(cle: str, speciaux: bool):
    with cnx() as c:
        return charger_historique(c, R, speciaux)


def cle_hist() -> str:
    with cnx() as c:
        n, d = c.execute("SELECT COUNT(*), MAX(date_tirage) FROM loto_tirages").fetchone()
        g = c.execute("SELECT COUNT(r2) FROM loto_tirages").fetchone()[0]
    return f"{n}-{d}-{g}"


def speciaux() -> bool:
    return bool(st.session_state.get("lo_speciaux", bool(R.valeur("inclure_tirages_speciaux"))))


def hist(avec_speciaux: Optional[bool] = None):
    """Historique du format actuel ; Super Loto et Grand Loto seulement si la case est cochée."""
    return _historique(cle_hist(), speciaux() if avec_speciaux is None else avec_speciaux)


@st.cache_resource(show_spinner=False)
def _tables(cle: str, fin: int, speciaux_: bool):
    return TablesRarete.depuis(hist(speciaux_), fin)


def tables(h, T: date):
    fin = h.avant(T)
    return _tables(f"{len(h)}-{h.dates[-1] if len(h) else ''}", fin, speciaux())


@st.cache_resource(show_spinner=False)
def _autres(cle: str):
    with cnx() as c:
        return C.charger_autres(c)


def autres() -> C.AutresTirages:
    cle = []
    with cnx() as c:
        for t in ("em_tirages", "ed_euromillions", "ed_tirages"):
            try:
                cle += [str(x) for x in c.execute(f"SELECT COUNT(*), MAX(date_tirage) FROM {t}").fetchone()]
            except Exception:
                cle.append("x")
    return _autres("-".join(cle))


@st.cache_data(show_spinner=False)
def _hasard(n: int, graine: int):
    return grilles_hasard(n, graine, R)


@st.cache_data(show_spinner=False)
def _prereglages(cle: str):
    return A.prereglages(hist(False))


def presets() -> Dict[str, dict]:
    return _prereglages(cle_hist())


@st.cache_data(show_spinner=False)
def _zones(cle: str, T: date, speciaux_: bool, cle_autres: str, seconds: bool = True):
    return M.calculer_zones(hist(speciaux_), T, autres(), seconds)


def zones(T: date) -> M.ZonesTirages:
    """Zones habituelles des vrais tirages d'avant T (préréglage « Moyenne des tirages »)."""
    return _zones(cle_hist(), T, speciaux(), str(len(autres().em)) + "-" + str(len(autres().ed)),
                  bool(st.session_state.get("lo_c_m_sec", True)))


@st.cache_data(show_spinner=False)
def _zones_opt(cle: str, T: date, speciaux_: bool):
    return O.calculer_zones(hist(speciaux_), T)


def zones_opt(T: date) -> O.ZonesOptimum:
    """Zones de la Méthode optimum (délais de retour des groupes, limites par mois) pour le tirage visé T, sur les
    tirages principaux."""
    return _zones_opt(cle_hist(), T, speciaux())


def reperes() -> dict:
    with cnx() as c:
        return A.reperes(c, hist(False), R)


def boules(numeros, chance=None, trouves=(), chance_ok: bool = False, petite: bool = False,
           style: str = "tiree", chances=None, chance_tiree=None) -> str:
    """Numéros (gagnants : anneau, halo et coche) puis le ou les Numéros Chance. Grille multiple : `chances` et `chance_tiree`."""
    t = set(trouves)
    cls = " petite" if petite else ""
    out = '<div class="boules">' + "".join(
        U.boule_span(n, ("tiree" if n in t else style) + cls, n in t) for n in sorted(numeros))
    lst = list(chances) if chances is not None else ([] if chance is None else [chance])
    if lst:
        out += '<span class="sep-chance">♣</span>'
        for c in lst:
            ok = (c == chance_tiree) if chances is not None else chance_ok
            out += U.boule_span(c, "chance" + cls, bool(ok))
    return out + "</div>"


def ligne_tirage(d: date, numeros, chance, trouves=(), chance_ok: bool = False, score: str = "", extra: str = "",
                 second=()) -> str:
    s2 = (f'<span class="legende">2nd tirage : {txt(second)}</span>' if len(second) else "")
    return (f'<div class="tirage"><div class="date">{d:%d/%m/%Y}<small>{JOURS[d.weekday()]}</small></div>'
            f'{boules(numeros, chance, trouves, chance_ok, petite=True)}{s2}'
            + (f'<span class="score">{html.escape(score)}</span>' if score else "")
            + (f'<div class="legende" style="width:100%">{extra}</div>' if extra else "") + "</div>")


def chiffre(titre: str, valeur: str, legende: str = "", couleur: str = "") -> str:
    return U.carte(titre, f'<div class="chiffre {couleur}">{html.escape(valeur)}</div>'
                   + (f'<div class="legende">{legende}</div>' if legende else ""))


def couleur_solde(x: float) -> str:
    return "vert" if x > 0 else "rouge" if x < 0 else ""


def info_historique(h) -> str:
    if not len(h):
        return "aucun tirage en base"
    sp = sum(1 for t in h.types if t != "normal")
    return (f"{entier(len(h))} tirages du format actuel, du {h.dates[0]:%d/%m/%Y} au {h.dates[-1]:%d/%m/%Y}"
            + (f" (dont {sp} Super Loto / Grand Loto)" if sp else ""))


def rappel_hasard(h):
    st.caption("ℹ️ " + S.avertissements(R, len(h))[0] + " " + S.avertissements(R, len(h))[1])


def rappel_passe():
    st.caption("Ces chiffres décrivent le passé et ne permettent pas de prédire un tirage.")


def choisir_chance(cle: str, titre: str = "Numéro Chance", maxi: int = 1, mini: int = 0) -> List[int]:
    with st.container(key=f"grille-etoile-lo-{cle}"):
        v = st.pills(titre, list(range(1, R.chance_total + 1)), selection_mode="multi", key=f"ch_lo_{cle}")
    v = sorted(int(x) for x in (v or []))
    if len(v) > maxi:
        st.error(f"{len(v)} Numéros Chance choisis : {maxi} au maximum.")
        return []
    if mini and 0 < len(v) < mini:
        st.caption(f"{len(v)} Numéro(s) Chance : il en faut au moins {mini}.")
        return []
    return v


def vider_chance(cle: str):
    st.session_state.pop(f"ch_lo_{cle}", None)


def telechargements(feuilles: dict, nom: str, cle: str):
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("Exporter en Excel", X.vers_excel(feuilles), f"{nom}.xlsx", key=f"{cle}_xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    c2.download_button("Exporter en CSV", X.vers_csv(feuilles), f"{nom}.csv", key=f"{cle}_csv", mime="text/csv",
                       width="stretch")


def garder_reglages(page: str):
    """Streamlit oublie la valeur d'un widget qui n'est pas affiché : on recopie les réglages des rubriques
    qui ne sont pas à l'écran pour les retrouver au retour."""
    for k in list(st.session_state):
        for pref, pages in PREFIXES_PAGES.items():
            if str(k).startswith(pref) and page not in pages:
                st.session_state[k] = st.session_state[k]


# --- intervalles (Indifférent / Exactement / Au moins / Au plus / Entre) ----------------------------

MODES = [INDIF, "Exactement", "Au moins", "Au plus", "Entre"]


def poser_plage(cle: str, v):
    """Remplit les widgets d'un critère à partir d'un intervalle (None = Indifférent)."""
    if not v:
        st.session_state[f"{cle}_m"] = INDIF
        return
    a, b = v
    if a is not None and a == b:
        st.session_state[f"{cle}_m"], st.session_state[f"{cle}_v"] = "Exactement", int(a)
    elif a is not None and b is not None:
        st.session_state[f"{cle}_m"], st.session_state[f"{cle}_de"], st.session_state[f"{cle}_a"] = "Entre", int(a), int(b)
    elif a is not None:
        st.session_state[f"{cle}_m"], st.session_state[f"{cle}_v"] = "Au moins", int(a)
    else:
        st.session_state[f"{cle}_m"], st.session_state[f"{cle}_v"] = "Au plus", int(b)


def choix_nombre(col, titre: str, cle: str, mini: int, maxi: int, defaut: Tuple[int, int], aide: str = "",
                 sur_changement=None):
    """Indifférent / Exactement / Au moins / Au plus / Entre : renvoie None ou (min, max). Jamais une valeur
    imposée seule : « Exactement » est l'intervalle [v, v]."""
    m = col.selectbox(titre, MODES, key=f"{cle}_m", help=aide or None, on_change=sur_changement)
    if m == INDIF:
        return None
    if m == "Entre":
        a, b = col.columns(2)
        st.session_state.setdefault(f"{cle}_de", int(defaut[0]))
        st.session_state.setdefault(f"{cle}_a", int(defaut[1]))
        v1 = int(a.number_input(f"De ({titre})", mini, maxi, key=f"{cle}_de", label_visibility="collapsed",
                                help="Minimum (compris)", on_change=sur_changement))
        v2 = int(b.number_input(f"À ({titre})", mini, maxi, key=f"{cle}_a", label_visibility="collapsed",
                                help="Maximum (compris)", on_change=sur_changement))
        return (min(v1, v2), max(v1, v2))
    st.session_state.setdefault(f"{cle}_v", int(defaut[0] if m != "Au plus" else defaut[1]))
    v = int(col.number_input(f"Valeur ({titre})", mini, maxi, key=f"{cle}_v", label_visibility="collapsed",
                             on_change=sur_changement))
    return {"Exactement": (v, v), "Au moins": (v, None), "Au plus": (None, v)}[m]


# --- méthode de rareté (réglages) ------------------------------------------------------------------
#
# Deux jeux de réglages indépendants : « lo_c_ » pour Analyser une grille et le Générateur, « lo_m_ » pour le
# Rétro-test et l'Étude. « Ma méthode » remplit les valeurs de config/loto.yaml ; changer une valeur fait passer
# le préréglage sur « Personnalisé ».

TITRE_SECONDS = "Compter les 2nd tirages (depuis le 04/11/2019)"
AIDE_SECONDS = ("Chaque 2nd tirage compte comme un tirage de plus, avec 5 numéros et sans Chance. Cochée : une grille qui "
                "reprend les 5 numéros d'un ancien 2nd tirage est rejetée, et les éléments communs (Ma méthode, "
                "Moyenne des tirages, critères des 3 éléments) comptent aussi les 2nd tirages. Conseil : cochez-la si "
                "vous jouez l'option 2nd tirage. Aucun réglage ne change les chances de gagner.")

REGLES_1 = {"fenetre": "Accepté seulement dans la fenêtre C", "rejet": "Rejet", "indifferent": INDIF}
REGLES_2 = {"fenetres": "Accepté seulement si une dans A et une dans B", "rejet": "Rejet", "indifferent": INDIF}
REGLES_3 = {"rejet": "Rejet", "indifferent": INDIF}
REJETS = {"6-5": "6 et 5 éléments : rejet", "6": "6 éléments seulement : rejet", "aucun": INDIF}
MODES_METHODE = {"moyenne": "Moyenne des vrais tirages (4, 3, 2, 1, 0 éléments)",
                 "fenetres": "Fenêtres A, B, C (règle d'origine du cahier)", "indifferent": INDIF}


def poser_methode(p: str, actif: bool = True):
    rm = ReglesMethode.depuis(R)
    st.session_state[f"{p}_rk"] = "6-5" if actif else "aucun"
    st.session_state[f"{p}_mode"] = rm.mode if actif else "indifferent"
    st.session_state.setdefault(f"{p}_sec", rm.seconds)      # la case des 2nd tirages garde le choix de l'utilisateur
    st.session_state[f"{p}_r1"] = rm.regle1 if actif else "indifferent"
    st.session_state[f"{p}_r2"] = rm.regle2 if actif else "indifferent"
    st.session_state[f"{p}_r3"] = rm.regle3 if actif else "indifferent"
    st.session_state[f"{p}_tol"] = R.tolerance
    for n, f in R.fenetres().items():
        st.session_state[f"{p}_f{n}_da"], st.session_state[f"{p}_f{n}_dm"] = f.de
        st.session_state[f"{p}_f{n}_aa"], st.session_state[f"{p}_f{n}_am"] = f.a


def _perso(p: str):
    st.session_state[f"{p}_preset"] = PERSO


def bloc_methode(p: str, T: Optional[date] = None, avec_preset: bool = True, case_seconds: bool = True) -> ReglesMethode:
    """Tableau de la méthode : rejet à 6 et 5 éléments, une ligne par nombre de sorties d'un sous-ensemble de 4
    éléments, fenêtres A, B, C modifiables (années, mois) et tolérance en jours."""
    if any(f"{p}_{x}" not in st.session_state for x in ("rk", "mode", "sec")):
        poser_methode(p, True)
    if avec_preset:
        st.session_state.setdefault(f"{p}_preset", MA_METHODE)

        def choisir():
            v = st.session_state[f"{p}_preset"]
            if v in (MA_METHODE, TOUT_INDIF):
                poser_methode(p, v == MA_METHODE)
        c1, c2 = st.columns([2, 1])
        c1.selectbox("Préréglage de la méthode", [MA_METHODE, TOUT_INDIF, PERSO], key=f"{p}_preset", on_change=choisir)
        c2.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        c2.button("Remettre ma méthode", key=f"{p}_reset", width="stretch",
                  on_click=lambda: (poser_methode(p, True), st.session_state.update({f"{p}_preset": MA_METHODE})))
    ch = lambda: _perso(p)
    c1, c2 = st.columns(2)
    rk = c1.selectbox("6 ou 5 éléments communs avec un tirage passé", list(REJETS), format_func=REJETS.get,
                      key=f"{p}_rk", on_change=ch)
    mode = c2.selectbox("4, 3, 2, 1 et 0 éléments communs", list(MODES_METHODE), format_func=MODES_METHODE.get,
                        key=f"{p}_mode", on_change=ch,
                        help="Moyenne : la grille doit avoir, à chaque niveau, un nombre de tirages en commun proche "
                             "de celui des vrais tirages. Fenêtres : règle d'origine du cahier des charges.")
    if case_seconds:
        sec = st.checkbox(TITRE_SECONDS, key=f"{p}_sec", on_change=ch, help=AIDE_SECONDS)
    else:
        sec = bool(st.session_state.get(f"{p}_sec", True))
    if mode == "moyenne":
        st.caption("La grille est gardée si, pour 4, 3, 2, 1 et 0 éléments communs, son nombre de tirages passés "
                   "tombe dans la zone où sont 80 % des vrais tirages (chaque vrai tirage d'avant la date visée est "
                   "comparé à tous les autres tirages d'avant cette date).")
        if T is not None:
            hh = avec_seconds(hist()) if sec else hist()
            zn = zones_niveaux(hh)
            fin = hh.avant(T)
            lignes = []
            for n in (4, 3, 2, 1, 0):
                b, ht, m = zn.zone(fin, n)
                lignes.append({"Éléments communs": n, "Moyenne des vrais tirages": f"{m:.1f}".replace(".", ","),
                               "Zone habituelle (80 %)": f"{b} à {ht}" if ht < 10 ** 9 else "pas assez de tirages"})
            st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
        st.session_state.setdefault(f"{p}_tol", R.tolerance)
        rm = ReglesMethode.depuis(R, mode="moyenne", seconds=bool(sec))
        rm.rejet_k = {"6-5": (6, 5), "6": (6,), "aucun": ()}[rk]
        return rm
    if mode == "indifferent":
        rm = ReglesMethode.depuis(R, mode="indifferent", seconds=bool(sec))
        rm.rejet_k = {"6-5": (6, 5), "6": (6,), "aucun": ()}[rk]
        return rm
    tol = st.selectbox("Tolérance des fenêtres (jours de chaque côté)", [0, 15, 30], key=f"{p}_tol", on_change=ch,
                       help="0 : bornes exactes (incluses). 15 ou 30 : chaque fenêtre est élargie d'autant de jours.")
    st.markdown("**4 éléments communs : les tirages sont regroupés par sous-ensemble identique de 4 éléments**")
    c1, c2, c3 = st.columns(3)
    r1 = c1.selectbox("1 sortie", list(REGLES_1), format_func=REGLES_1.get, key=f"{p}_r1", on_change=ch)
    r2 = c2.selectbox("2 sorties", list(REGLES_2), format_func=REGLES_2.get, key=f"{p}_r2", on_change=ch)
    r3 = c3.selectbox("3 sorties ou plus", list(REGLES_3), format_func=REGLES_3.get, key=f"{p}_r3", on_change=ch)
    fen = {}
    with st.expander("Fenêtres A, B, C (durées calendaires remontées depuis la date T du tirage visé)"):
        for n in ("A", "B", "C"):
            cols = st.columns([0.6, 1, 1, 1, 1])
            cols[0].markdown(f"<div style='padding-top:1.9rem;font-weight:700'>Fenêtre {n}</div>",
                             unsafe_allow_html=True)
            da = cols[1].number_input("de T − années", 0, 30, key=f"{p}_f{n}_da", on_change=ch)
            dm = cols[2].number_input("et mois", 0, 11, key=f"{p}_f{n}_dm", on_change=ch)
            aa = cols[3].number_input("à T − années", 0, 30, key=f"{p}_f{n}_aa", on_change=ch)
            am = cols[4].number_input("et mois", 0, 11, key=f"{p}_f{n}_am", on_change=ch)
            de, a = (int(da), int(dm)), (int(aa), int(am))
            if de[0] * 12 + de[1] < a[0] * 12 + a[1]:
                de, a = a, de
            fen[n] = Fenetre(n, de, a)
    rm = ReglesMethode(fen, int(tol), {"6-5": (6, 5), "6": (6,), "aucun": ()}[rk], r1, r2, r3, "fenetres",
                       seconds=bool(sec))
    if T is not None:
        st.caption(" · ".join(f"**{n}** {t}" for n, t in rm.textes(T).items()))
    return rm


# --- critères complets (Analyser une grille, Générateur) ---------------------------------------------

def appliquer_preset():
    nom = st.session_state["lo_c_preset"]
    if nom == PERSO:
        return
    if nom == MOYENNE:
        poser_moyenne(st.session_state.get("lo_c_T"))
        return
    if nom == OPTIMUM:
        poser_optimum(st.session_state.get("lo_c_T"))
        return
    vider_optimum()
    p = "lo_c_m"
    if nom == TOUT_INDIF:
        poser_methode(p, False)
        vider_criteres()
        crit = {}
    else:
        poser_methode(p, True)
        crit = presets()[nom]["criteres"]
    for cle in FORMES:
        poser_plage(f"lo_c_f_{cle}", crit.get(cle))
    poser_plage("lo_c_trois_bande", None)
    poser_plage("lo_c_trois_anc", None)


def tout_indifferent():
    """Bouton « Tout sur Indifférent » : même effet que ce choix dans la liste des préréglages."""
    st.session_state["lo_c_preset"] = TOUT_INDIF
    appliquer_preset()


def vider_criteres():
    for k in list(st.session_state):
        if str(k).startswith("lo_c_") and str(k).endswith("_m") and not str(k).startswith("lo_c_m_"):
            st.session_state[k] = INDIF
    st.session_state["lo_c_cor_tol"] = INDIF
    for k in ("lo_c_ch_aut", "lo_c_ch_exc", "lo_c_imp", "lo_c_exc"):
        st.session_state[k] = []
    vider_optimum()


def vider_optimum():
    """Délais de retour et limites par mois sur « Indifférent »."""
    ss = st.session_state
    for k in O.TAILLES:
        ss[f"lo_c_opt_d{k}"] = "indifferent"
    for k in O.LIMITES_MOIS:
        ss[f"lo_c_opt_m{k}"] = INDIF
    ss.pop("lo_c_opt_T", None)
    for m in K.FORMES:                                # motifs de forme : Indifférent par défaut
        ss[f"lo_c_mot_{m}"] = "indifferent"


def poser_moyenne(T: Optional[date]):
    """Tout sur Indifférent, puis chaque critère sur la zone habituelle des vrais tirages d'avant T
    (80 % des tirages). La méthode de rareté reste coupée ; le classement passe « Au hasard »."""
    if T is None:
        return
    tout_indifferent()
    st.session_state["lo_c_preset"] = MOYENNE
    zt = zones(T)
    for k, (_, cle) in M.CRITERES.items():
        z = zt.zones.get(k)
        if z is not None:
            poser_plage(cle, z.plage)
    if "correl" in zt.zones:
        st.session_state["lo_c_cor_tol"] = 1
        st.session_state["lo_c_cor_prio"] = "oui"
        for k in C.SOURCES:
            st.session_state.pop(f"lo_c_cor_src_{k}", None)         # case cochée par défaut
    st.session_state["lo_g_cl"] = "hasard"
    poser_reglages_optimum(O.regles_moyenne(zones_opt(T), moyenne_avec_delais()), T)
    st.session_state["lo_c_moy_T"] = T


def moyenne_avec_delais() -> bool:
    return bool(st.session_state.get("lo_moy_delais", True))


def choix_delais_moyenne(cle: str, T: Optional[date] = None):
    """Case « délais de retour autour de la moyenne » sous le bouton Moyenne des tirages (gardée d'une rubrique à
    l'autre). Si Moyenne des tirages est en service, elle est réappliquée tout de suite."""
    ss = st.session_state
    w = f"{cle}_moydel"
    ss[w] = moyenne_avec_delais()

    def change():
        ss["lo_moy_delais"] = bool(ss[w])
        if T is not None and ss.get("lo_c_preset") == MOYENNE:
            poser_moyenne(T)
    st.checkbox("Avec les délais de retour (groupes de 4, 3 et 2 numéros) autour de la moyenne", key=w,
                on_change=change,
                help="Coché (par défaut) : Moyenne des tirages règle aussi le délai moyen de retour des groupes de 4, "
                     "3 et 2 numéros sur la zone de 80 % des vrais tirages. Décoché : Moyenne des tirages reste comme "
                     "avant, sans ces délais.")


def poser_reglages_optimum(ro: O.ReglesOptimum, T: date):
    """Recopie des règles « optimum » dans les réglages à l'écran (délais de retour, limites par mois)."""
    ss = st.session_state
    zo = zones_opt(T)
    for k in O.TAILLES:
        choix, iv = ro.delais.get(k, ("indifferent", None))
        ss[f"lo_c_opt_d{k}"] = choix
        zd = zo.delais.get(k)
        if zd is not None:
            de, a = iv or (zd.bas, zd.haut)
            ss[f"lo_c_opt_d{k}_de"], ss[f"lo_c_opt_d{k}_a"], ss[f"lo_c_opt_d{k}_T"] = int(de), int(a), T
    for k in O.LIMITES_MOIS:
        v = ro.mois.get(k)
        ss[f"lo_c_opt_m{k}"] = INDIF if v is None else "Au plus"
        if v is not None:
            ss[f"lo_c_opt_m{k}_v"] = int(v)


BASES_OPTIMUM = {"moyenne": "Moyenne des tirages", "indifferent": "Indifférent (feuille vierge)"}


def base_optimum() -> str:
    return st.session_state.get("lo_opt_base", "moyenne")


FORMES_OPT = (K.SUITE4, K.DIZ45, K.FIN45, K.FIN3, K.DIZ3)


def poser_motifs_optimum():
    """Formes éliminées d'office par la Méthode optimum ; les autres lignes restent sur Indifférent."""
    for m in K.elimines_optimum(False):
        st.session_state[f"lo_c_mot_{m}"] = "eliminer"


def poser_optimum(T: Optional[date], base: Optional[str] = None):
    """Préréglage « Méthode optimum ». Base « Moyenne des tirages » (par défaut) : tous les critères de la moyenne
    des tirages, puis les critères optimum. Base « Indifférent » : feuille vierge, puis seulement les critères
    optimum. Critères optimum : rejet à 5 éléments ou plus (6 et 5), tranche la plus chargée pour les délais de
    retour des groupes de 4, 3 et 2 numéros, limites par mois (au plus 2 tirages à 3 numéros, 5 à 2 numéros)."""
    if T is None:
        return
    ss = st.session_state
    base = base or base_optimum()
    if base == "indifferent":
        tout_indifferent()
    else:
        poser_moyenne(T)
    poser_methode("lo_c_m", True)
    ss["lo_c_m_rk"], ss["lo_c_m_mode"] = "6-5", "indifferent"
    poser_reglages_optimum(O.regles_optimum(zones_opt(T)), T)
    poser_motifs_optimum()
    ss["lo_c_preset"] = OPTIMUM
    ss["lo_c_opt_T"] = T
    ss["lo_c_opt_base"] = base


def nom_optimum(base: Optional[str] = None) -> str:
    base = base or st.session_state.get("lo_c_opt_base") or base_optimum()
    return "Méthode optimum, base " + ("Indifférent" if base == "indifferent" else "Moyenne des tirages")


def choix_base_optimum(cle: str, T: Optional[date] = None):
    """Choix de la base de la Méthode optimum (gardé d'une rubrique à l'autre). Si la Méthode optimum est en
    service, elle est réappliquée tout de suite avec la nouvelle base."""
    ss = st.session_state
    w = f"{cle}_optbase"
    ss[w] = base_optimum()

    def change():
        ss["lo_opt_base"] = ss[w]
        if T is not None and ss.get("lo_c_preset") == OPTIMUM:
            poser_optimum(T, ss[w])
    st.radio("Base de la Méthode optimum", list(BASES_OPTIMUM), key=w, format_func=BASES_OPTIMUM.get,
             on_change=change,
             help="Moyenne des tirages (par défaut) : la Méthode optimum part de tous les critères réglés sur la "
                  "moyenne des vrais tirages, puis ajoute ses propres critères. Indifférent : elle part d'une feuille "
                  "vierge (tout sur Indifférent) et n'ajoute que ses propres critères : rejet à 5 éléments ou plus, "
                  "délais de retour des groupes de 4, 3 et 2 numéros sur leur tranche la plus chargée, limites par "
                  "mois. Il reste alors bien plus de combinaisons.")


AIDE_OPTIMUM = ("Méthode optimum : le rejet direct à 5 éléments communs ou plus (4 numéros + Chance, ou 5 numéros ; "
                "2nd tirages compris si la case est cochée), les délais de retour des groupes de 4, 3 et 2 numéros "
                "(le Numéro Chance reste en dehors ; par défaut sur leur tranche la plus chargée, tu peux choisir un "
                "autre réglage pour chaque groupe dans « 1 bis ») et les limites par mois (au plus 2 tirages à 3 "
                "numéros communs, au plus 5 à 2 numéros). Choisis sa base juste en dessous du bouton : « Moyenne des "
                "tirages » (par défaut, tous les autres critères sur la moyenne des vrais tirages) ou « Indifférent » "
                "(feuille vierge, seulement les critères optimum). Tout reste modifiable."
                " Elle élimine aussi d'office les grilles avec 4 numéros ou plus qui se suivent, 4 ou 5 numéros dans une même dizaine, et 4 ou 5 numéros avec la même finale ; « 3 dans une même dizaine » et « 3 avec la même finale » restent au choix (Indifférent par défaut).")


def _j(x) -> str:
    """Durée en jours, avec l'équivalent en mois ou en années."""
    x = int(round(x))
    if x >= 730:
        return f"{x} j (≈ {x / 365.25:.1f} ans)".replace(".", ",")
    if x >= 60:
        return f"{x} j (≈ {x / 30.44:.0f} mois)"
    return f"{x} j"


AIDE_DELAIS = (
    "**Pourquoi ce critère ?** Une grille contient des groupes de numéros : 5 groupes de 4 numéros, 10 groupes de 3, "
    "10 paires (le Numéro Chance reste en dehors). Certains sont déjà sortis ensemble dans un tirage passé. Si ta "
    "grille sortait au tirage visé, chacun de ces groupes « reviendrait » après un certain délai : le nombre de jours "
    "depuis sa dernière sortie. On prend le **délai moyen** des groupes déjà sortis. Une grille dont aucun groupe de "
    "cette taille n'est jamais sorti n'est pas concernée (elle passe) : c'est le cas d'environ 7 grilles sur 10 pour "
    "les groupes de 4 numéros.\n\n"
    "**Ce que l'étude du 3 décembre 2026 a montré** (2 843 tirages depuis le 6 octobre 2008, tirages principaux) : un "
    "même groupe de 4 numéros est ressorti 482 fois (écart moyen ≈ 6 ans) ; un groupe de 3, 13 996 fois (≈ 4 ans et "
    "8 mois) ; une paire, 27 254 fois (≈ 9 mois). Les grilles au hasard donnent les mêmes chiffres : ce critère aide à "
    "choisir une grille « dans la normale », il ne change pas les chances.\n\n"
    "**Pondération** : un tirage de 2009 avait peu d'historique derrière lui, une grille d'aujourd'hui en a 18 ans. "
    "Chaque vrai tirage est donc classé parmi les grilles possibles de son propre jour, puis ce classement est reporté "
    "au tirage visé. Tout est recalculé automatiquement après chaque nouveau tirage.\n\n"
    "**Les choix** : *Entre le plus court et le plus long* (tous les vrais tirages y sont) ; *Autour de la "
    "moyenne* (pré-rempli avec la zone où sont 80 % des vrais tirages, tu peux l'élargir ou le resserrer) ; "
    "*Tranche la plus chargée* (la plage la plus courte qui contient la moitié des vrais tirages : c'est le réglage "
    "de la Méthode optimum, qui élimine le plus de grilles).")

AIDE_CHOIX_DELAI = {
    "indifferent": "👉 Indifférent : ce délai n'écarte aucune grille.",
    "extremes": "👉 Entre le plus court et le plus long : on garde tout ce que les vrais tirages ont déjà fait. "
                "Écarte très peu de grilles.",
    "moyenne": "👉 Autour de la moyenne : pré-rempli avec la zone où tombent 80 % des vrais tirages (recalculée après "
               "chaque tirage). Tu peux élargir ou resserrer les deux bornes.",
    "tranche": "👉 Tranche la plus chargée : la plage la plus courte qui contient la moitié des vrais tirages. C'est "
               "le réglage de départ de la Méthode optimum, celui qui écarte le plus de grilles.",
}

AIDE_MOIS = (
    "**Pourquoi ce critère ?** Mois par mois dans l'historique, on compte les tirages qui ont exactement 3 (ou 2) "
    "numéros en commun avec la grille, et on regarde le mois le plus chargé. L'étude du 3 décembre 2026 (13 tirages "
    "par mois) : pour une grille, le mois le plus chargé compte 1 tirage à 3 numéros (67 % des vrais tirages) ou 2 "
    "(32 %), presque jamais 3 ; et au plus 5 tirages à 2 numéros pour 97 % des vrais tirages. D'où les règles de "
    "départ : au plus 2 et au plus 5. Les grilles au hasard donnent les mêmes chiffres : c'est un repère, pas un "
    "avantage.")


def bloc_optimum(h, ref: date, sur_changement=None) -> Optional[O.ReglesOptimum]:
    """Délais de retour des groupes de 4, 3 et 2 numéros, limites par mois (Méthode optimum)."""
    ss = st.session_state
    zo = zones_opt(ref)
    if not zo.delais:
        st.caption("Pas encore assez de tirages pour ces critères.")
        return None
    with st.expander("ℹ️  Comment ça marche (à lire une fois)"):
        st.markdown(AIDE_DELAIS)
        st.markdown(AIDE_MOIS)
    delais, mois = {}, {}
    for k in O.TAILLES:
        zd = zo.delais.get(k)
        if zd is None:
            continue
        ss.setdefault(f"lo_c_opt_d{k}", "indifferent")
        if ss.get(f"lo_c_opt_d{k}_T") != ref:          # moyenne recalculée automatiquement à chaque tirage
            ss[f"lo_c_opt_d{k}_de"], ss[f"lo_c_opt_d{k}_a"], ss[f"lo_c_opt_d{k}_T"] = zd.bas, zd.haut, ref
        c1, c2, c3, c4 = st.columns([2.2, 2.2, 1, 1])
        c1.markdown(f"<div style='padding-top:.45rem;font-weight:700'>Délai moyen de retour des {O.nom_groupe(k)}"
                    "</div>", unsafe_allow_html=True)
        choix = c2.selectbox(f"Délai {k}", O.CHOIX_DELAI, key=f"lo_c_opt_d{k}", format_func=O.NOMS_CHOIX_DELAI.get,
                             label_visibility="collapsed", on_change=sur_changement)
        iv = None
        if choix == "moyenne":
            a = int(c3.number_input(f"De ({k}, jours)", 0, 20000, key=f"lo_c_opt_d{k}_de", label_visibility="collapsed",
                                    on_change=sur_changement,
                                    help="Minimum en jours (compris). Pré-rempli avec la zone de 80 % des vrais tirages."))
            b = int(c4.number_input(f"À ({k}, jours)", 0, 20000, key=f"lo_c_opt_d{k}_a", label_visibility="collapsed",
                                    on_change=sur_changement, help="Maximum en jours (compris)."))
            iv = (min(a, b), max(a, b))
        elif choix != "indifferent":
            iv = zd.plage(choix)
            c3.markdown(f"<div style='padding-top:.55rem'>{iv[0]} à {iv[1]} j</div>", unsafe_allow_html=True)
        delais[k] = (choix, iv)
        r = zd.retours
        st.caption(AIDE_CHOIX_DELAI[choix])
        sans = (f" · {zd.sans} vrais tirages n'avaient aucun groupe déjà sorti, et {100 * zd.part_sans:.0f} % des "
                "grilles au hasard n'en ont aucun aujourd'hui (elles passent)" if zd.sans else "")
        st.caption(f"Aujourd'hui (pondéré, {zd.nb} vrais tirages) : moyenne {_j(zd.moyenne)} · plus court "
                   f"{_j(zd.plus_court)} · plus long {_j(zd.plus_long)} · 80 % entre {zd.bas} et {zd.haut} j · tranche "
                   f"la plus chargée {zd.tranche[0]} à {zd.tranche[1]} j" + sans
                   + (f". Retours d'un même groupe observés : {entier(r['nb'])}, écart moyen {_j(r['moyenne'])}, "
                      f"de {r['min']} j à {_j(r['max'])}." if r else "."))
    for k, defaut in O.LIMITES_MOIS.items():
        zm = zo.mois.get(k)
        ss.setdefault(f"lo_c_opt_m{k}", INDIF)
        c1, c2, c3, _ = st.columns([2.2, 2.2, 1, 1])
        c1.markdown(f"<div style='padding-top:.45rem;font-weight:700'>Tirages à {k} numéros communs dans un même "
                    "mois (le plus chargé)</div>", unsafe_allow_html=True)
        m = c2.selectbox(f"Mois {k}", [INDIF, "Au plus"], key=f"lo_c_opt_m{k}", label_visibility="collapsed",
                         on_change=sur_changement)
        v = None
        if m == "Au plus":
            ss.setdefault(f"lo_c_opt_m{k}_v", defaut)
            v = int(c3.number_input(f"Au plus ({k})", 0, 30, key=f"lo_c_opt_m{k}_v", label_visibility="collapsed",
                                    on_change=sur_changement))
        mois[k] = v
        if zm is not None:
            rep_ = " · ".join(f"{x} : {100 * p:.0f} %" for x, p in sorted(zm.repartition.items()))
            st.caption(f"Vrais tirages, mois le plus chargé : moyenne {zm.moyenne:.1f} · 80 % entre {zm.bas} et "
                       f"{zm.haut} · répartition {rep_}. Règle de départ : au plus {defaut}.".replace(".", ",", 1))
    ro = O.ReglesOptimum(delais, mois)
    return ro if ro.actives else None


# --- nombre exact de combinaisons restantes ----------------------------------------------------------

AIDE_RESTANTES = ("Il existe 19 068 840 combinaisons Loto (1 906 884 façons de choisir 5 numéros sur 49, fois 10 "
                  "Numéros Chance). Le compteur les passe TOUTES au crible des critères activés, sans tirage au sort : "
                  "le chiffre est exact. Le générateur tire ses grilles uniquement dans ce reste. Chaque combinaison "
                  "restante a exactement la même chance de sortir qu'une autre : réduire l'espace sert à choisir plus "
                  "vite une grille « dans la normale », pas à augmenter les chances. Le compte est refait après chaque "
                  "nouveau tirage.")


def _cle_criteres(c: CriteresLoto) -> str:
    import hashlib
    from dataclasses import replace
    sans = replace(c, nombre=0, candidates=0, max_communs_entre=None, classement="", graine=None)
    return hashlib.md5(repr(sans).encode()).hexdigest()


@st.cache_data(show_spinner=False, max_entries=64)
def _restantes(cle_hist_: str, speciaux_: bool, cle_crit: str, T: date, _c: CriteresLoto):
    h = hist(speciaux_)
    return compter_restantes(h, _c, R, T, tables(h, T))


def restantes(c: CriteresLoto, T: date):
    return _restantes(cle_hist(), speciaux(), _cle_criteres(c), T, c)


def texte_restantes(r) -> str:
    return (f"**{entier(r.restantes)} combinaisons restantes** sur {entier(r.total)} "
            f"({100 * r.part:.2f} %)".replace(".", ",") + ".")


def bloc_restantes(c: CriteresLoto, T: date, cle: str):
    """Compteur exact des combinaisons qui respectent tous les critères activés (sur les 19 068 840)."""
    ss = st.session_state
    vues = ss.setdefault("lo_restantes_vues", set())
    marque = (_cle_criteres(c), T, cle_hist(), speciaux())
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        c1.markdown("**🔢 Combinaisons restantes avec ces réglages**")
        clic = c2.button("Compter", key=f"{cle}_compter", width="stretch",
                         type="primary" if marque not in vues else "secondary",
                         help="Compte exactement, sur toutes les combinaisons possibles. Prend de quelques secondes à "
                              "une minute ; le résultat est gardé tant que les réglages et l'historique ne changent pas.")
        if clic:
            with st.spinner("Comptage sur les 19 068 840 combinaisons..."):
                restantes(c, T)
            vues.add(marque)
        if marque in vues:
            r = restantes(c, T)
            st.markdown(texte_restantes(r) + " Le générateur tire ses grilles uniquement dans ce reste.")
            if r.eliminees:
                with st.expander("Combinaisons écartées par chaque critère (dans l'ordre où ils sont appliqués)"):
                    st.dataframe(pd.DataFrame([{"Critère": k, "Combinaisons écartées": entier(v)}
                                               for k, v in sorted(r.eliminees.items(), key=lambda kv: -kv[1])]),
                                 hide_index=True, width="stretch")
        else:
            st.caption("Clique sur « Compter » pour connaître le nombre exact de combinaisons qui respectent tous les "
                       "critères activés (sur 19 068 840).")
        st.caption(AIDE_RESTANTES)


def criteres_methode(methode: str, T: date) -> CriteresLoto:
    """Critères d'une méthode, construits directement (sans passer par l'écran) pour le tableau des Repères du
    jour J. methode : indifferent, moyenne, ma_methode, optimum_moyenne, optimum_indifferent. Reprend exactement ce
    que posent les boutons."""
    sec = bool(st.session_state.get("lo_c_m_sec", ReglesMethode.depuis(R).seconds))
    kw: dict = {"methode": ReglesMethode.depuis(R, mode="indifferent", seconds=sec)}
    kw["methode"].rejet_k = ()
    if methode in ("moyenne", "optimum_moyenne"):
        zt = zones(T)
        z = {k: zt.zones[k].plage for k in M.CRITERES if k in zt.zones}
        kw["formes"] = {k: v for k, v in z.items() if k in FORMES}
        if "niv3" in z:
            kw["trois_bande"] = z["niv3"]
        if "age3" in z:
            kw["trois_anciennete"] = z["age3"]
        kw["nb_niveau"] = {int(k[3:]): v for k, v in z.items() if k in ("niv4", "niv2", "niv1")}
        if "tri" in z:
            kw["max_triplets"] = z["tri"]
        if "pai" in z:
            kw["max_paires"] = z["pai"]
        if "correl" in z:
            kw.update(correl=C.ReglesCorrel(tuple(C.SOURCES), 1, True), correl_sources=C.sources_pour(hist(), autres(), T),
                      correl_total=z["correl"])
    if methode == "moyenne":
        kw["optimum"] = O.regles_moyenne(zones_opt(T), moyenne_avec_delais())
    if methode == "ma_methode":
        kw["methode"] = ReglesMethode.depuis(R, seconds=sec)
    if methode.startswith("optimum"):
        rm = ReglesMethode.depuis(R, mode="indifferent", seconds=sec)
        rm.rejet_k = (6, 5)
        kw["methode"] = rm
        kw["optimum"] = O.regles_optimum(zones_opt(T))
        kw["motifs"] = K.regles_optimum(False)
    return CriteresLoto(**kw)


NOMS_METHODES = {"indifferent": "Tout sur Indifférent", "moyenne": "Moyenne des tirages", "ma_methode": "Ma méthode",
                 "optimum_moyenne": "Méthode optimum, base Moyenne des tirages",
                 "optimum_indifferent": "Méthode optimum, base Indifférent"}


def tableau_restantes_methodes(T: date):
    """Repères du jour J : combinaisons restantes pour chaque méthode, réglages de départ."""
    ss = st.session_state
    st.markdown("##### Combinaisons restantes pour chaque méthode (réglages de départ)")
    marque = ("methodes", T, cle_hist(), speciaux(), moyenne_avec_delais(), bool(ss.get("lo_c_m_sec", True)))
    vues = ss.setdefault("lo_restantes_vues", set())
    if st.button("Compter pour chaque méthode", key="lo_jj_compter", type="secondary" if marque in vues else "primary",
                 help="Compte exactement, sur les 19 068 840 combinaisons, ce qui reste avec chaque méthode. Peut "
                      "prendre quelques minutes la première fois après un tirage."):
        barre = st.progress(0.0, "Comptage...")
        for i, m in enumerate(NOMS_METHODES):
            barre.progress(i / len(NOMS_METHODES), f"Comptage : {NOMS_METHODES[m]}...")
            restantes(criteres_methode(m, T), T)
        barre.empty()
        vues.add(marque)
    if marque in vues:
        lignes = []
        for m, nom in NOMS_METHODES.items():
            r = restantes(criteres_methode(m, T), T)
            if m == "moyenne":
                nom += " (avec les délais de retour)" if moyenne_avec_delais() else " (sans les délais de retour)"
            lignes.append({"Méthode": nom, "Combinaisons restantes": entier(r.restantes),
                           "Part des 19 068 840": f"{100 * r.part:.2f} %".replace(".", ",")})
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    st.caption(AIDE_RESTANTES)


AIDE_MOYENNE = ("Chaque critère est réglé sur la zone où tombent 80 % des vrais tirages publiés avant le tirage "
                "visé (depuis 2008, 2nd tirage compris pour la forme). Recalculé à chaque changement de date. "
                "La méthode de rareté est coupée ; « Ma méthode » ne change pas. Option (case sous le bouton) : les "
                "délais de retour des groupes de 4, 3 et 2 numéros autour de la moyenne.")


AIDES_FORMES = {"pairs": "Nombre de numéros pairs (0 à 5).", "bas": "Numéros de 1 à 24 (les autres vont de 25 à 49).",
                "somme": "Somme des 5 numéros (15 à 235).", "consecutifs": "Paires de numéros qui se suivent (ex. 12-13).",
                "max_dizaine": "Plus grand nombre de numéros dans une même dizaine (1-9, 10-19, ...).",
                "dizaines": "Nombre de dizaines différentes couvertes.", "dates": "Numéros de 1 à 31 (dates d'anniversaire).",
                "max_unite": "Plus grand nombre de numéros finissant par le même chiffre.",
                "ecart": "Écart entre le plus petit et le plus grand numéro."}
BORNES_FORMES = {"pairs": (0, 5, (2, 3)), "bas": (0, 5, (2, 3)), "somme": (15, 235, (100, 150)),
                 "consecutifs": (0, 4, (0, 1)), "max_dizaine": (1, 5, (1, 2)), "dizaines": (1, 5, (3, 4)),
                 "dates": (0, 5, (2, 3)), "max_unite": (1, 5, (1, 2)), "ecart": (4, 48, (25, 40))}


def formulaire_criteres(h, T: date) -> CriteresLoto:
    """Tous les critères d'une grille, communs au Générateur et à Analyser une grille. Chaque bloc a une case
    « Indifférent » ; la méthode de rareté est remplie avec « Ma méthode » au départ."""
    st.session_state.setdefault("lo_c_preset", MA_METHODE)
    st.session_state["lo_c_T"] = T
    if st.session_state["lo_c_preset"] == MOYENNE and st.session_state.get("lo_c_moy_T") != T:
        poser_moyenne(T)
    if st.session_state["lo_c_preset"] == OPTIMUM and st.session_state.get("lo_c_opt_T") != T:
        poser_optimum(T)                                    # recalculé automatiquement pour la date visée
    c1, c2, c3, c5, c4 = st.columns([2, 1, 1, 1, 1])
    c1.selectbox("Préréglage", PRESETS + [PERSO], key="lo_c_preset", on_change=appliquer_preset,
                 help="Ma méthode : règles de la section 4, aucun filtre de forme. Souple, Moyen, Strict : ma méthode "
                      "+ filtres de forme calés sur la distribution réelle des tirages (jamais codés en dur).")
    actif = st.session_state["lo_c_preset"]
    c2.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    c2.button("Ma méthode", key="lo_c_reset", width="stretch", type="primary" if actif == MA_METHODE else "secondary",
              on_click=lambda: (st.session_state.update({"lo_c_preset": MA_METHODE}), appliquer_preset()),
              help="Règles de la méthode de rareté, aucun filtre de forme.")
    c3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    c3.button("Moyenne des tirages", key="lo_c_moy", width="stretch", on_click=poser_moyenne, args=(T,),
              type="primary" if actif == MOYENNE else "secondary", help=AIDE_MOYENNE)
    with c3:
        choix_delais_moyenne("lo_c_btn", T)
    c5.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    c5.button("Méthode optimum", key="lo_c_opt", width="stretch", on_click=poser_optimum, args=(T,),
              type="primary" if actif == OPTIMUM else "secondary", help=AIDE_OPTIMUM)
    with c5:
        choix_base_optimum("lo_c_btn", T)
    c4.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    c4.button("Tout sur Indifférent", key="lo_c_indif", width="stretch", on_click=tout_indifferent,
              type="primary" if actif == TOUT_INDIF else "secondary")
    st.caption(f"En service : **{nom_optimum() if actif == OPTIMUM else actif}**"
               + (" (le bouton en couleur)." if actif in (MA_METHODE, MOYENNE, OPTIMUM, TOUT_INDIF) else ".")
               + " Aucun réglage n'augmente les chances de gagner : ils servent à choisir une grille « dans la "
                 "normale » et à limiter les pertes.")
    st.session_state.setdefault("lo_c_m_sec", ReglesMethode.depuis(R).seconds)

    def changer_seconds():
        if st.session_state.get("lo_c_preset") == MOYENNE:
            poser_moyenne(T)
        elif st.session_state.get("lo_c_preset") == OPTIMUM:
            poser_optimum(T)
    st.checkbox(TITRE_SECONDS, key="lo_c_m_sec", on_change=changer_seconds,
                help=AIDE_SECONDS + " Cette case vaut pour tous les préréglages.")
    if st.session_state["lo_c_preset"] in presets():
        st.caption(presets()[st.session_state["lo_c_preset"]]["aide"])
    elif st.session_state["lo_c_preset"] == MOYENNE:
        zt = zones(T)
        st.caption(AIDE_MOYENNE + f" Calculé sur {entier(zt.nb_tirages)} tirages et {entier(zt.nb_seconds)} 2nd "
                   f"tirages avant le {T:%d/%m/%Y}.")
    elif st.session_state["lo_c_preset"] == OPTIMUM:
        st.caption(f"« {nom_optimum()} » appliquée pour le tirage du {T:%d/%m/%Y}. " + AIDE_OPTIMUM)
    perso = lambda: st.session_state.update({"lo_c_preset": PERSO})
    with st.container(key="carte_lo_methode"):
        st.markdown(f"#### {THEMES['methode']}")
        rm = bloc_methode("lo_c_m", T, avec_preset=False, case_seconds=False)
    with st.container(key="carte_lo_optimum"):
        st.markdown(f"#### {THEMES['optimum']}")
        ro = bloc_optimum(h, T, perso)
        st.markdown("**Numéros qui se suivent : 2 paires, triplet** (délai depuis le dernier vrai tirage qui en "
                    "avait, tirages principaux)")
        zmo = zones_motifs(h, T)
        mot = K.bloc_plusieurs("lo_c_mot_", (K.PAIRES2, K.TRIPLET), zmo, T, perso)
        st.markdown("**Suites, dizaines, finales** (la Méthode optimum élimine d'office les 3 premières ; « 3 avec "
                    "la même finale » et « 3 dans une même dizaine » restent au choix)")
        mot.update(K.bloc_plusieurs("lo_c_mot_", FORMES_OPT, zmo, T, perso))
    rep = reperes()
    with st.container(key="carte_lo_trois"):
        st.markdown(f"#### {THEMES['trois']}")
        st.caption(f"Repères (calculés le {rep['calcule_le']} sur {entier(rep['nb_grilles'])} grilles au hasard) : "
                   f"en moyenne {rep['moyenne']:.1f} tirages à exactement 3 éléments communs (écart-type "
                   f"{rep['ecart_type']:.1f}) ; la bande moyenne ± {rep['bande']:g} écart-type va de {rep['min_bande']} "
                   f"à {rep['max_bande']} et garde {rep['part_bande']:.0f} % des grilles. Une ancienneté d'au moins "
                   f"{rep['anciennete_mois']} mois garde {rep['part_anciennete']:.0f} % des grilles.".replace(".", ","))
        c1, c2 = st.columns(2)
        bande = choix_nombre(c1, "Tirages ayant exactement 3 éléments communs", "lo_c_trois_bande", 0, 200,
                             (rep["min_bande"], rep["max_bande"]), "Proposition : « Entre » avec la bande des repères.",
                             perso)
        anc = choix_nombre(c2, "Âge minimum (mois) du plus récent tirage à 3 éléments", "lo_c_trois_anc", 0, 240,
                           (rep["anciennete_mois"], 24), "Proposition : « Au moins » 6 mois.", perso)
        c1, c2 = st.columns(2)
        tri = choix_nombre(c1, "Triplets d'éléments déjà sortis (sur 20)", "lo_c_tri", 0, 20, (10, 16), "", perso)
        pai = choix_nombre(c2, "Cumul des 15 paires d'éléments", "lo_c_pai", 0, 2000, (300, 450), "", perso)
        niv = {}
        with st.expander("Nombre de tirages par nombre d'éléments communs (facultatif)"):
            cols = st.columns(4)
            for j, k in enumerate((4, 3, 2, 1)):
                v = choix_nombre(cols[j], f"Tirages à {k} élément{'s' if k > 1 else ''}", f"lo_c_niv{k}", 0, 3000,
                                 (0, 5), "", perso)
                if v:
                    niv[k] = v
    with st.container(key="carte_lo_forme"):
        st.markdown(f"#### {THEMES['forme']}")
        formes = {}
        cols = st.columns(3)
        for j, cle in enumerate(FORMES):
            mi, ma, d = BORNES_FORMES[cle]
            v = choix_nombre(cols[j % 3], A.NOMS_STRUCTURES[cle], f"lo_c_f_{cle}", mi, ma, d, AIDES_FORMES[cle], perso)
            if v:
                formes[cle] = v
    with st.container(key="carte_lo_chance"):
        st.markdown(f"#### {THEMES['chance']}")
        c1, c2 = st.columns(2)
        aut = c1.multiselect("Numéro Chance : liste autorisée (vide = tous)", list(range(1, 11)), key="lo_c_ch_aut")
        exc = c2.multiselect("Numéro Chance : valeurs exclues", list(range(1, 11)), key="lo_c_ch_exc")
        c1, c2 = st.columns(2)
        imp = c1.multiselect("Numéros obligatoires", list(range(1, 50)), key="lo_c_imp")
        ex = c2.multiselect("Numéros interdits", list(range(1, 50)), key="lo_c_exc")
    with st.container(key="carte_lo_correl"):
        st.markdown(f"#### {THEMES['correl']}")
        correl, sources, cn, cc, ct = bloc_correlation(h, T)
    return CriteresLoto(methode=rm, trois_bande=bande, trois_anciennete=anc, nb_niveau=niv, max_triplets=tri,
                        max_paires=pai, formes=formes, chances_autorisees=[int(x) for x in aut],
                        chances_exclues=[int(x) for x in exc], imposes=[int(x) for x in imp],
                        exclus=[int(x) for x in ex], correl=correl, correl_sources=sources, correl_nums=cn,
                        correl_chance=cc, correl_total=ct, optimum=ro, motifs=mot)


NOMS_SOURCES = {"lp": "Loto principal", "ls": "Loto 2nd tirage", "ch": "Chance du Loto", "em": "EuroMillions",
                "et": "Étoiles EuroMillions", "ed": "EuroDreams", "dr": "N°Dream"}


def bloc_correlation(h, T: date):
    """Filtre facultatif. Tolérance « Indifférent » = filtre non utilisé."""
    st.caption("Un élément est « corrélé » s'il est égal à une valeur du dernier tirage publié avant le tirage visé, "
               "ou à cette valeur ± la tolérance. Les numéros (1 à 49) se comparent aux numéros des sources ; le Numéro "
               "Chance (1 à 10) seulement à un champ de même nature : Chance du Loto, étoiles EuroMillions, N°Dream. "
               "Le 2nd tirage du Loto ne sert qu'en second, et jamais avec le Chance.")
    s = C.sources_pour(h, autres(), T)
    st.markdown(f"**Tirages précédents utilisés pour le tirage du {T:%d/%m/%Y}**  \n" + "  \n".join(s.lignes()))
    c1, c2 = st.columns(2)
    tol = c1.selectbox("Tolérance (Indifférent = filtre non utilisé)", [INDIF, 0, 1, 2], key="lo_c_cor_tol",
                       format_func=lambda t: t if t == INDIF else ("même valeur seulement (±0)" if t == 0
                                                                   else f"même valeur ou ±{t}"))
    if tol == INDIF:
        return None, s, None, None, None
    prio = c2.selectbox("Priorité du tirage principal", ["oui", "non"], key="lo_c_cor_prio",
                        format_func={"oui": "Oui : le 2nd tirage seulement si rien au principal",
                                     "non": "Non : les deux tirages sont listés"}.get)
    cols = st.columns(4)
    src = tuple(k for i, k in enumerate(C.SOURCES)
                if cols[i % 4].checkbox(NOMS_SOURCES[k], True, key=f"lo_c_cor_src_{k}", help=C.SOURCES[k]))
    c1, c2, c3 = st.columns(3)
    nums = choix_nombre(c1, "Numéros corrélés (sur 5)", "lo_c_cor_nums", 0, 5, (2, 3))
    ch = choix_nombre(c2, "Chance corrélé (0 ou 1)", "lo_c_cor_ch", 0, 1, (0, 1))
    tot = choix_nombre(c3, "Éléments corrélés au total (sur 6)", "lo_c_cor_tot", 0, 6, (2, 4))
    return C.ReglesCorrel(src, int(tol), prio == "oui"), s, nums, ch, tot


# --- affichage d'une analyse ------------------------------------------------------------------------

def bandeau_verdict(a, h, controle=None):
    if not a.methode.actives:
        cls, titre, raison = "ok", "✅  Méthode non appliquée", "Toutes les règles de la méthode sont sur « Indifférent »."
    else:
        cls, titre = ("ok", "✅  Grille acceptée") if a.valide else ("ko", "⛔  Grille rejetée")
        r_ = a.raison()
        raison = r_[:1].upper() + r_[1:]
    U.afficher(f'<div class="verdict {cls}"><h2>{titre} (méthode de rareté)</h2><p>{html.escape(raison)}</p>'
               f'<p style="font-size:.9rem">{entier(a.nb_tirages)} tirages avant le {a.reference:%d/%m/%Y} '
               f'(tirage visé)</p></div>')
    if a.tronquee:
        st.warning("Fenêtre tronquée : résultat moins sûr. La fenêtre la plus ancienne commence avant le premier "
                   f"tirage du format actuel ({R.date_debut:%d/%m/%Y}).")
    if controle is not None:
        actifs = [l for l in controle if l.ok is not None]
        rates = [l for l in actifs if l.ok is False]
        if not actifs:
            st.info("Autres critères : aucun n'est activé (tous sur « Indifférent »).")
        else:
            t = f"**{len(actifs) - len(rates)} critère(s) respecté(s) sur {len(actifs)}** (les critères sur " \
                "« Indifférent » ne comptent pas)."
            if rates:
                t += " Non respectés : " + " ; ".join(l.critere for l in rates[:5]) + ("…" if len(rates) > 5 else "") + "."
            (st.success if not rates else st.warning)(t)


def table_sous_ensembles(a):
    if not a.sous_ensembles:
        st.caption("Aucun sous-ensemble de 4 éléments de cette grille n'est déjà sorti avant le tirage visé.")
        return
    st.dataframe(pd.DataFrame([{"Sous-ensemble de 4 éléments": s.texte, "Sorties": len(s.dates),
                                "Dates": ", ".join(f"{d:%d/%m/%Y}" for d in s.dates),
                                "Fenêtres": " ; ".join("+".join(f) or "aucune" for f in s.fenetres),
                                "Verdict": ("✅ " if s.accepte else "⛔ ") + s.explication}
                               for s in a.sous_ensembles]).drop(columns=[] if a.methode.fenetres_actives else ["Fenêtres"]),
                 hide_index=True, width="stretch")


def afficher_analyse(a, h, cle: str, second: bool = False, montrer_variante: bool = True):
    att = E.attendus_par_combo(a.nb_tirages, R)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        U.afficher(chiffre("Maximum d'éléments communs", f"{a.max_communs} / 6"))
    with c2:
        U.afficher(chiffre("Tirages à exactement 3 éléments", str(a.nb_trois),
                           f"le plus récent il y a {entier(a.age_trois)} jours" if a.age_trois >= 0 else "aucun"))
    with c3:
        U.afficher(chiffre("Triplets déjà sortis", f"{a.triplets} / 20", f"cumul des 15 paires : {a.paires}"))
    with c4:
        U.afficher(chiffre("Sous-ensembles de 4 déjà sortis", str(len(a.sous_ensembles)),
                           f"{sum(1 for s in a.sous_ensembles if not s.accepte)} refusé(s)"))
    if a.niveaux:
        st.markdown("##### Ma méthode : comparaison avec la moyenne des vrais tirages")
        st.dataframe(pd.DataFrame([{"": "✅" if v.ok else "⛔", "Éléments communs": v.niveau,
                                    "Tirages passés (votre grille)": v.nombre,
                                    "Moyenne des vrais tirages": f"{v.moyenne:.1f}".replace(".", ","),
                                    "Zone habituelle (80 %)": f"{v.bas} à {v.haut}" if v.haut < 10 ** 9
                                    else "pas assez de tirages"} for v in a.niveaux]),
                     hide_index=True, width="stretch", column_config={"": st.column_config.TextColumn(width=30)})
    st.markdown("##### Preuves : sous-ensembles de 4 éléments déjà sortis"
                + ("" if a.methode.fenetres_actives else " (pour information)"))
    table_sous_ensembles(a)
    st.markdown("##### Tirages par nombre d'éléments communs, détaillés en numéros + Chance")
    st.caption("Élément commun = un de vos numéros sorti dans ce tirage, ou votre Numéro Chance. Chaque niveau est "
               "découpé en ses combinaisons, jusqu'à 0.")
    par_combo: Dict[tuple, list] = {}
    for k in range(6, -1, -1):
        for c in a.par_niveau.get(k, []):
            par_combo.setdefault(c.combo, []).append(c)
    rangs_ = []
    for k in range(6, -1, -1):
        combos = [(kn, cc) for kn, cc in COMBOS if kn + cc == k]
        rangs_.append({"Éléments communs": f"{k} (total)", "Combinaison": "toutes", "Tirages": len(a.par_niveau[k]),
                       "Grille au hasard (moyenne)": round(sum(att[x] for x in combos), 2)})
        if len(combos) > 1:
            for kn, cc in combos:
                rangs_.append({"Éléments communs": f"   {k}", "Combinaison": nom_combo(kn, cc),
                               "Tirages": len(par_combo.get((kn, cc), [])),
                               "Grille au hasard (moyenne)": round(att[(kn, cc)], 2)})
    st.dataframe(pd.DataFrame(rangs_), hide_index=True, width="stretch", height=35 * (len(rangs_) + 1) + 3)
    for k in range(6, -1, -1):
        lignes = a.par_niveau[k]
        combos = [(kn, cc) for kn, cc in COMBOS if kn + cc == k]
        decoupe = " · ".join(f"{court(kn, cc)} : {len(par_combo.get((kn, cc), []))}" for kn, cc in combos)
        with st.expander(f"{k} élément{'s' if k > 1 else ''} commun{'s' if k > 1 else ''} : {len(lignes)} tirage(s) "
                         f"({decoupe})", expanded=k >= 5 and bool(lignes)):
            for kn, cc in combos:
                l = par_combo.get((kn, cc), [])
                st.markdown(f"**{nom_combo(kn, cc)}** : {len(l)} tirage(s) · grille au hasard : "
                            f"{att[(kn, cc)]:.2f}".replace(".", ","))
                if not l:
                    st.caption("Aucun tirage.")
                    continue
                df = pd.DataFrame([{"Date": c.date_tirage.strftime("%d/%m/%Y"), "Âge (jours)": c.age,
                                    "Numéros communs": txt(c.communs), "Chance commune": "oui" if c.chance_commune else "non",
                                    "Fenêtres": "+".join(c.fenetres), "Type": c.type} for c in l[:500]])
                total = pd.DataFrame([{"Date": "TOTAL", "Âge (jours)": None, "Numéros communs": f"{len(l)} tirage(s)",
                                       "Chance commune": "", "Fenêtres": "", "Type": ""}])
                st.dataframe(pd.concat([df, total], ignore_index=True), hide_index=True, width="stretch")
                if len(l) > 500:
                    st.caption(f"500 premiers tirages affichés sur {len(l)} (tous sont dans l'export).")
    hh = h.tranche(0, a.nb_tirages)
    afficher_bilan(gains_historiques(hh, a.numeros, [a.chance], R, second) if second else a.bilan, hh, f"{cle}_bilan")
    if montrer_variante and a.methode.actives and not a.valide:
        with st.spinner("Recherche d'une variante acceptée..."):
            v = variantes_proches(h, a.numeros, a.chance, R, a.methode, a.reference, 3, tables(h, a.reference))
        st.markdown("##### Variantes acceptées les plus proches")
        if not v:
            st.info("Aucune variante acceptée en changeant un ou deux éléments.")
        for x in v:
            quoi = []
            if x["retires"]:
                quoi.append("numéros " + ", ".join(map(str, x["retires"])) + " → " + ", ".join(map(str, x["ajoutes"])))
            if x["nouvelle_chance"]:
                quoi.append(f"Chance {a.chance} → {x['nouvelle_chance']}")
            U.afficher(f'<div class="tirage">{boules(x["numeros"], x["chance"], petite=True)}'
                       f'<span class="legende">{html.escape(" ; ".join(quoi))} · {x["triplets"]} triplet(s) déjà '
                       f'sorti(s) · cumul des paires {x["paires"]}</span></div>')
    telechargements(X.feuilles_analyse(a, R), "preuves_" + "-".join(map(str, a.numeros)) + f"_C{a.chance}", cle)


def afficher_bilan(b, h, cle: str):
    """Gains que la grille aurait obtenus : montants réellement versés (fichiers FDJ), 6 rangs avant le 06/03/2017,
    9 rangs depuis, et le 2nd tirage à part si l'option est cochée."""
    st.markdown("##### Gains que cette grille aurait obtenus sur l'historique")
    if not len(h):
        return
    with st.expander("Filtres du bilan (période)"):
        c1, c2 = st.columns(2)
        debut = c1.date_input("Du", h.dates[0], h.dates[0], h.dates[-1], format="DD/MM/YYYY", key=f"{cle}_du")
        fin = c2.date_input("Au", h.dates[-1], h.dates[0], h.dates[-1], format="DD/MM/YYYY", key=f"{cle}_au")
    idx = [i for i, d in enumerate(h.dates) if debut <= d <= fin and h.types[i] == "normal"]
    lignes = [l for l in b.lignes if debut <= l.date_tirage <= fin]
    tab: Dict[tuple, dict] = {}
    tab2: Dict[int, dict] = {}
    total = total2 = 0.0
    indicatif = False
    for l in lignes:
        i = h.indice(l.date_tirage)
        for (k, c), n in l.combos.items():
            m, reel = montant(h, i, k, c, R)
            indicatif = indicatif or (not reel and m > 0)
            t = tab.setdefault((k, c), {"fois": 0, "montant": 0.0})
            t["fois"] += n
            t["montant"] += n * m
            total += n * m
        for k, n in l.combos_second.items():
            m, reel = montant_second(h, i, k, R)
            indicatif = indicatif or (not reel and m > 0)
            t = tab2.setdefault(k, {"fois": 0, "montant": 0.0})
            t["fois"] += n
            t["montant"] += n * m
            total2 += n * m
    investi = len(idx) * b.prix
    gagne = total + total2
    c1, c2, c3 = st.columns(3)
    with c1:
        U.afficher(chiffre("Mises", euros(investi), f"{entier(len(idx))} tirages × {euros(b.prix)} (prix actuel)"))
    with c2:
        U.afficher(chiffre("Gains", euros(gagne), f"tirage principal {euros(total)}"
                           + (f" + 2nd tirage {euros(total2)}" if b.second else "")))
    with c3:
        U.afficher(chiffre("Solde net", euros(gagne - investi), "", couleur_solde(gagne - investi)))
    fmt = {"Montant": st.column_config.NumberColumn(format="%.2f €")}
    st.dataframe(pd.DataFrame([{"Rang actuel": R.rang(k, c) or "/", "Combinaison": nom_combo(k, c),
                                "Fois": tab.get((k, c), {}).get("fois", 0),
                                "Montant": tab.get((k, c), {}).get("montant", 0.0)}
                               for k, c in COMBOS if R.rang(k, c) or R.rang(k, c, R.date_debut)]),
                 hide_index=True, width="stretch", column_config=fmt)
    if b.second:
        st.markdown("**2nd tirage** (option à 0,80 €, depuis le 04/11/2019 ; 5 numéros, sans Chance)")
        st.dataframe(pd.DataFrame([{"Rang": r, "Bons numéros": k, "Fois": tab2.get(k, {}).get("fois", 0),
                                    "Montant": tab2.get(k, {}).get("montant", 0.0)}
                                   for r, k in R.rangs_second().items()]), hide_index=True, width="stretch",
                     column_config=fmt)
    if indicatif:
        st.caption("Pour quelques tirages, le fichier FDJ ne donne pas le montant : un montant indicatif (médiane "
                   "observée, config/loto.yaml) est utilisé.")
    st.caption("Rang selon les règles en vigueur à la date de chaque tirage : 6 rangs du 06/10/2008 au 04/03/2017 "
               "(4, 3 et 2 numéros payés avec ou sans Chance), 9 rangs depuis le 06/03/2017.")


def afficher_rapports(rapports, succes: bool = False):
    rapports = list(rapports or [])
    echecs = [r for r in rapports if r.statut == "erreur" and any("Téléchargement impossible" in e for e in r.erreurs)]
    if echecs:      # un seul message pour tous les fichiers FDJ non téléchargés
        st.warning(f"{len(echecs)} fichier(s) FDJ non téléchargé(s) ({', '.join(r.source.split('(', 1)[-1].rstrip(')') for r in echecs)}). "
                   "L'application reste utilisable avec les tirages en base ; elle réessaiera plus tard. Détail : "
                   + echecs[0].erreurs[0])
        rapports = [r for r in rapports if r not in echecs]
    for r in rapports:
        if r.statut == "erreur":
            st.error(r.resume().replace("\n", "  \n"))
        elif r.statut != "ok":
            st.warning(r.resume().replace("\n", "  \n"))
        elif succes:
            st.success(r.resume().replace("\n", "  \n"))


# --- pages ---------------------------------------------------------------------------------------

def page_accueil(h):
    U.bandeau("Loto FDJ · analyse et suivi",
              "Format actuel depuis le 6 octobre 2008 : 5 numéros sur 49 + 1 Numéro Chance sur 10. Méthode de "
              "rareté, générateur, suivi de vos jeux et statistiques.")
    afficher_rapports(st.session_state.get("lo_maj"))
    c1, c2 = st.columns([3, 2])
    hn = hist(False)
    if len(hn):
        i = len(hn) - 1
        with c1:
            U.afficher(U.carte(f"Dernier tirage · {date_longue(hn.dates[i])}",
                               boules(hn.numeros(i), hn.chance(i))
                               + (f'<div class="legende">2nd tirage : {txt(hn.second_de(i))}</div>'
                                  if hn.second[i].any() else "")))
            lignes = []
            for r, combos in R.rangs(hn.dates[i]).items():
                g, rap = hn.gain(f"g{r}", i), hn.gain(f"r{r}", i)
                lignes.append({"Rang": str(r), "Combinaison": R.libelle_rang_txt(R.textes_rangs(hn.dates[i])[r]),
                               "Gagnants": None if g is None else int(g),
                               "Gain par grille": (euros(rap) if rap else "pas de gagnant") if rap is not None else "—"})
            for r, k in R.rangs_second().items():
                g, rap = hn.gain(f"s{r}_g", i), hn.gain(f"s{r}_r", i)
                lignes.append({"Rang": f"2nd {r}", "Combinaison": f"2nd tirage : {k} bons numéros",
                               "Gagnants": None if g is None else int(g),
                               "Gain par grille": (euros(rap) if rap else "pas de gagnant") if rap is not None else "—"})
            with st.expander("Gains de ce tirage"):
                st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
                if all(l["Gagnants"] is None for l in lignes):
                    st.caption("Gains pas encore disponibles pour ce tirage (ils arrivent avec le fichier FDJ).")
    p = prochain_tirage()
    with c2:
        U.afficher(chiffre("Prochain tirage", date_longue(p).capitalize(),
                           f"Tirage à {heure(R.heure_tirage)} · grilles à valider avant {heure(R.heure_limite_jeu)} · "
                           f"résultats dès {heure(R.heure_resultats)}"))
        U.afficher(chiffre("Historique", f"{entier(len(hn))} tirages", info_historique(hn)))
    st.markdown("#### Accès rapide")
    raccourcis = [("🎯", "Analyser une grille"), ("🎲", "Générateur de grilles"), ("⏪", "Rétro-test"),
                  ("🎫", "Mes grilles jouées")]
    for col, (icone, nom) in zip(st.columns(4), raccourcis):
        col.button(f"{icone}  {nom}", key=f"lo_go_{nom}", on_click=lambda n=nom: st.session_state.update(lo_page=n),
                   width="stretch")
    rappel_hasard(hn)
    st.markdown("#### Historique des tirages")
    with cnx() as c:
        nb_gains = H.gains_importes(c)
        nb_tot = c.execute("SELECT type, COUNT(*) FROM loto_tirages GROUP BY type").fetchall()
    st.caption("Base : " + " · ".join(f"{H.TYPES.get(t, t)} : {entier(n)}" for t, n in nb_tot)
               + f" · gains FDJ pour {entier(nb_gains)} tirages. Mise à jour toute seule les lundis, mercredis et "
                 f"samedis après {heure(R.heure_resultats)}.")
    st.checkbox("Inclure Super Loto et Grand Loto dans la méthode et les analyses", key="lo_speciaux",
                help="Exclus par défaut : seuls les tirages normaux du format actuel servent à la méthode.")
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("Mettre à jour maintenant", type="primary", key="lo_maj_btn", width="stretch"):
        with st.spinner("Téléchargement du fichier FDJ..."), cnx() as c:
            afficher_rapports(H.mettre_a_jour(c, forcer=True), succes=True)
        st.cache_data.clear()
    if c2.button("Tout recharger (fichiers FDJ)", key="lo_maj_complet", width="stretch",
                 help="Relit tous les fichiers officiels : format actuel, ancien format, Super Loto, Grand Loto."):
        with st.spinner("Téléchargement des fichiers FDJ..."), cnx() as c:
            afficher_rapports(H.mettre_a_jour(c, complet=True), succes=True)
        st.cache_data.clear()
    with st.expander("Importer un fichier FDJ téléchargé à la main"):
        st.markdown(f"Fichier zip ou CSV de la page [historique Loto de la FDJ]({R.brut['historique']['page']}), ou "
                    "fichier texte « AAAA-MM-JJ n1 n2 n3 n4 n5 chance ». Si un contrôle échoue, rien n'est importé.")
        typ = st.selectbox("Type de tirages", ["auto", "normal", "super", "grand", "ancien"], key="lo_import_type",
                           format_func=lambda t: "Deviné (6 numéros = ancien format)" if t == "auto" else H.TYPES[t])
        f = st.file_uploader("Fichier", type=["zip", "csv", "txt"], key="lo_import")
        if f is not None and st.button("Importer ce fichier", key="lo_import_btn"):
            with cnx() as c:
                r = H.importer_contenu(c, f.getvalue(), f"fichier {f.name}", R, None if typ == "auto" else typ)
            afficher_rapports([r], succes=True)
            st.cache_data.clear()
    with st.expander("Comparer un fichier avec l'historique (recoupement)"):
        f = st.file_uploader("Fichier à comparer", type=["txt", "csv", "zip"], key="lo_comp")
        if f is not None:
            with cnx() as c:
                r = H.comparer(c, f.getvalue(), f.name)
            msg = (f"{r['lus']} tirages lus : {r['identiques']} identiques, {len(r['differences'])} différent(s), "
                   f"{len(r['absents_base'])} absent(s) de la base, {len(r['absents_fichier'])} tirage(s) en base "
                   "absent(s) du fichier.")
            (st.success if not r["differences"] and not r["absents_base"] else st.warning)(msg)
            for d, base, fich in r["differences"][:30]:
                st.write(f"{d:%d/%m/%Y} : base {base} · fichier {fich}")
    with st.expander("Saisir un tirage à la main"):
        jour = st.date_input("Date du tirage", R.prochain_jour_de_tirage(hn.dates[-1], False) if len(hn) else date.today(),
                             format="DD/MM/YYYY", key="lo_saisie_date")
        nums = U.choisir_numeros("lo_saisie", "Les 5 numéros sortis", maxi=5, mini=5, options=range(1, 50), hasard=False)
        ch = choisir_chance("saisie", "Numéro Chance sorti", 1, 1)
        sec = U.choisir_numeros("lo_saisie2", "2nd tirage (facultatif, 5 numéros)", maxi=5, mini=5,
                                options=range(1, 50), hasard=False)
        if st.button("Enregistrer le tirage", disabled=len(nums) != 5 or len(ch) != 1, key="lo_saisie_btn"):
            with cnx() as c:
                r = H.saisir_tirage(c, jour, nums, ch[0], sec, R)
            afficher_rapports([r], succes=True)
            st.cache_data.clear()
    with st.expander("Contrôle de l'historique"):
        with cnx() as c:
            q = H.controle_qualite(c, R)
        st.markdown(f"**{entier(q['tirages'])} tirages normaux** du format actuel"
                    + (f", du {q['premier']:%d/%m/%Y} au {q['dernier']:%d/%m/%Y}" if q["premier"] else "")
                    + f" · grilles en double : {len(q['doublons'])} · tirages invalides : {len(q['invalides'])} · "
                      f"dates attendues manquantes : {len(q['manquantes'])} · jours hors calendrier : "
                      f"{len(q['hors_calendrier'])}.")
        if q["manquantes"]:
            st.caption("Manquantes (listées, jamais corrigées) : " + ", ".join(f"{d:%d/%m/%Y}" for d in q["manquantes"][:40]))
        if q["hors_calendrier"]:
            st.caption("Hors lundi/mercredi/samedi : " + ", ".join(f"{d:%d/%m/%Y}" for d in q["hors_calendrier"][:40]))
    with st.expander("Journal des mises à jour"):
        with cnx() as c:
            j = pd.read_sql("SELECT * FROM loto_imports ORDER BY id DESC LIMIT 30", c)
        st.dataframe(j, hide_index=True, width="stretch")


def page_recherche(h):
    U.bandeau("Recherche de tirages", "Tous les tirages du format actuel par période, jour, numéros ou Chance.")
    if not len(h):
        return
    gauche, droite = st.columns([3, 2], gap="large")
    with gauche:
        nums = U.choisir_numeros("lo_recherche", "Numéros recherchés", maxi=5, options=range(1, 50), hasard=False)
        ch = choisir_chance("recherche", "Numéro Chance (facultatif)", 1)
    with droite:
        debut = st.date_input("Du", h.dates[0], h.dates[0], h.dates[-1], format="DD/MM/YYYY", key="lo_r_du")
        fin = st.date_input("Au", h.dates[-1], h.dates[0], h.dates[-1], format="DD/MM/YYYY", key="lo_r_au")
        jours = st.multiselect("Jours", [0, 2, 5], [0, 2, 5], format_func=lambda j: JOURS[j], key="lo_r_jours")
        mode = st.radio("Les numéros choisis", ["tous présents", "au moins un"], horizontal=True, key="lo_r_mode")
    res = []
    for i in range(len(h) - 1, -1, -1):
        d = h.dates[i]
        if not debut <= d <= fin or d.weekday() not in jours:
            continue
        s = set(h.numeros(i))
        if nums and ((mode == "tous présents" and not set(nums) <= s) or (mode == "au moins un" and not set(nums) & s)):
            continue
        if ch and h.chance(i) != ch[0]:
            continue
        res.append(i)
    st.markdown(f"**{entier(len(res))} tirage(s)**")
    for i in res[:200]:
        U.afficher(ligne_tirage(h.dates[i], h.numeros(i), h.chance(i), nums, bool(ch) and h.chance(i) == ch[0],
                                "" if h.types[i] == "normal" else H.TYPES[h.types[i]], second=h.second_de(i)))
    if len(res) > 200:
        st.caption("200 premiers tirages affichés.")


def choisir_date_visee(h, nums, ch, p: str = "lo_ag") -> date:
    """Date du tirage visé, en haut de l'analyse. Si la grille est un tirage passé, sa date est proposée.
    Seuls les tirages d'avant cette date sont utilisés."""
    auto = prochain_tirage()
    g = (tuple(nums), tuple(ch))
    if len(nums) == 5 and len(ch) == 1 and st.session_state.get(f"{p}_derniere") != g:
        st.session_state[f"{p}_derniere"] = g
        d = date_si_tirage_passe(h, nums, ch[0])
        if d is not None and d > h.dates[0]:
            st.session_state[f"{p}_date_mode"] = "Un tirage passé"
            st.session_state[f"{p}_date"] = d
            st.session_state[f"{p}_auto"] = d
        else:
            st.session_state.pop(f"{p}_auto", None)
    with st.container(key=f"carte_{p}_date"):
        c1, c2 = st.columns([1.3, 2])
        mode = c1.radio("Date du tirage visé (T)", ["Prochain tirage", "Un tirage passé"], key=f"{p}_date_mode",
                        horizontal=True, help="Seuls les tirages d'AVANT cette date sont utilisés (méthode, repères, "
                                              "corrélation, gains), comme si on était juste avant ce tirage.")
        if mode == "Prochain tirage":
            c2.markdown(f"<div style='padding-top:1.9rem'>{date_longue(auto).capitalize()} · tout l'historique "
                        f"({entier(len(h))} tirages) est utilisé</div>", unsafe_allow_html=True)
            return auto
        d = c2.selectbox("Tirage passé", list(reversed(h.dates[1:])), key=f"{p}_date",
                         format_func=lambda x: date_longue(x).capitalize())
        if st.session_state.get(f"{p}_auto") == d:
            st.caption(f"Votre grille est le tirage du {d:%d/%m/%Y} : l'analyse se place juste avant ce tirage.")
        else:
            st.caption(f"Seuls les {entier(h.avant(d))} tirages d'avant le {d:%d/%m/%Y} sont utilisés.")
        return d


def resultat_reel(h, jour: date, nums, ch: int, second: bool):
    i = h.indice(jour)
    bons = sorted(set(nums) & set(h.numeros(i)))
    b = gains_historiques(h, nums, [ch], R, second, [i])
    gains = ", ".join(R.libelle_rang(k, c, jour) for (k, c) in b.lignes[0].combos) if b.lignes else "aucun rang"
    U.afficher(U.carte(f"Tirage réel du {date_longue(jour)}",
                       boules(h.numeros(i), h.chance(i), bons, h.chance(i) == ch)
                       + f'<div class="legende">Votre grille : {len(bons)} bon(s) numéro(s)'
                         f'{" + Chance" if h.chance(i) == ch else ""} · {html.escape(gains)} · gain {euros(b.gagne)}</div>'))


def page_analyse(h):
    U.bandeau("Analyser une grille", "La méthode de rareté pour le tirage visé, les sous-ensembles de 4 éléments "
                                     "déjà sortis avec leurs dates et fenêtres, puis tous les autres critères.")
    if not len(h):
        return
    gauche, droite = st.columns([3, 2], gap="large")
    with gauche:
        nums = U.choisir_numeros("lo_analyse", "Vos 5 numéros", maxi=5, mini=5, options=range(1, 50))
    with droite:
        ch = choisir_chance("analyse", "Votre Numéro Chance", 1, 1)
        second = st.checkbox("Avec l'option 2nd tirage (pour les gains)", key="lo_ag_second")
    T = choisir_date_visee(h, nums, ch)
    with st.expander("⚙️ Régler les critères (méthode, 3 éléments, forme, Chance, corrélation)",
                     expanded=False):
        c = formulaire_criteres(h, T)
    bloc_restantes(c, T, "lo_ag")
    if len(nums) != 5 or len(ch) != 1:
        st.info("Choisissez 5 numéros et 1 Numéro Chance.")
        return
    a = analyser_grille(h, nums, ch[0], R, T, c.methode, tables(h, T), second)
    controle = controler_grille(h, c, R, nums, ch[0], T, tables(h, T), _hasard(3000, 4242))
    bandeau_verdict(a, h, controle)
    U.afficher(U.carte("Grille analysée", boules(a.numeros, a.chance)))
    st.caption("Règles appliquées : " + " ; ".join(a.methode.resume(T)))
    if T <= h.dates[-1] and T in h.dates:
        resultat_reel(h, T, nums, ch[0], second)
    st.markdown("##### Tous les critères, rangés par thème")
    ref = zones(T).par_libelle()
    zo = zones_opt(T)
    for k, zd in zo.delais.items():
        ref[O.nom_critere_delai(k)] = M.Zone(zd.moyenne, zd.bas, zd.haut, zd.nb, "jours")
    for k, zm in zo.mois.items():
        ref[O.nom_critere_mois(k)] = M.Zone(zm.moyenne, zm.bas, zm.haut, zo.nb_tirages)
    st.caption(f"« Vrais tirages » : moyenne et zone où tombent 80 % des tirages publiés avant le {T:%d/%m/%Y}, "
               "mesurés comme votre grille.")

    def vrais(l):
        z = ref.get(l.critere)
        if z is None:
            return ""
        try:
            v = float(str(l.valeur).split()[0].replace(",", "."))
            if l.critere == M.CRITERES["age3"][0]:
                v = v / M.JOURS_PAR_MOIS
            if l.condition == "indifférent":
                dedans = "pour information (critère sur Indifférent) · "
            else:
                dedans = ("✅ dans la normale · " if z.contient(v) else "⚠️ hors normale · ")
        except ValueError:
            dedans = ""
        return dedans + z.texte()
    for th, titre in THEMES.items():
        lignes = [l for l in controle if l.theme == th]
        if not lignes:
            continue
        with st.expander(titre, expanded=th == "methode"):
            st.dataframe(pd.DataFrame([{"": "✅" if l.ok else ("⛔" if l.ok is False else "·"), "Critère": l.critere,
                                        "Valeur de la grille": l.valeur, "Condition": l.condition,
                                        "Vrais tirages": vrais(l),
                                        "Repère (grilles au hasard)": l.repere} for l in lignes]),
                         hide_index=True, width="stretch", column_config={"": st.column_config.TextColumn(width=30)})
    if c.correl is not None and c.correl_sources is not None:
        d = C.detailler(nums, ch[0], c.correl_sources, c.correl)
        st.markdown(f"##### Corrélation : {d.total} élément(s) corrélé(s) sur 6")
        st.dataframe(pd.DataFrame([{"Élément": e.element, "Corrélé avec": " et ".join(e.liens) or "aucune"}
                                   for e in d.elements]), hide_index=True, width="stretch")
    afficher_analyse(a, h, "lo_ag", second)
    with st.form("lo_ag_jouer"):
        st.markdown("**Ajouter cette grille à mes grilles jouées**")
        c1, c2, c3 = st.columns(3)
        jour = c1.date_input("Date du tirage", prochain_tirage(), format="DD/MM/YYYY")
        sec = c2.checkbox("2nd tirage", value=second)
        n7 = c3.selectbox("Numéro7", [0.0] + R.prix_numero7, format_func=lambda x: "aucun" if not x else euros(x, 0))
        if st.form_submit_button("Ajouter à mes grilles jouées"):
            ajouter_jouee(jour, nums, [ch[0]], sec, n7, "saisie")
    rappel_hasard(h)


def reglages_utilises() -> str:
    """Réglages du générateur, notés avec chaque grille enregistrée (onglet « Bilan »)."""
    ss = st.session_state
    nom = ss.get("lo_c_preset", MA_METHODE)
    if nom == OPTIMUM:
        return nom_optimum()
    if nom != PERSO:
        return nom
    parts = (["Moyenne des tirages"] if ss.get("lo_c_moy_T") else []) + \
        (["Ma méthode"] if ss.get("lo_c_m_rk", "aucun") != "aucun" or ss.get("lo_c_m_mode") not in (None, "indifferent")
         else [])
    return " + ".join(parts) if parts else "réglages personnels"


def ajouter_jouee(jour, nums, chs, second, n7, origine):
    try:
        with cnx() as c:
            prix = R.prix(len(nums), len(chs), second, n7)
            alertes = S.alertes_budget(c, RK, jour, prix)
            S.ajouter_grille(c, R, jour, nums, chs, second, n7, origine,
                             note=B.note_generateur(reglages_utilises()) if origine == "generateur" else None)
        for x in alertes:
            st.warning(x)
        st.success(f"Grille ajoutée pour le tirage du {jour:%d/%m/%Y} ({euros(prix)}).")
    except ValueError as e:
        st.error(str(e))


@st.cache_data(show_spinner=False)
def _etude_retro(cle: str, debut: date, fin: date, rm_txt: str, _rm, par_date: int):
    return E.etude_retro(hist(), R, debut, fin, _rm, par_date)


def page_retro(h):
    U.bandeau("Rétro-test", "La méthode appliquée à chaque tirage réel, avec seulement les tirages qui le "
                            "précèdent, comparée à des grilles au hasard jugées à la même date.")
    if len(h) < 2:
        return
    with st.container(key="carte_lo_m"):
        st.markdown("#### Méthode testée")
        rm = bloc_methode("lo_m_m", None)
    t1, t2 = st.tabs(["Un tirage passé", "Une période (taux réels et hasard)"])
    with t1:
        d = st.selectbox("Tirage", list(reversed(h.dates[1:])), key="lo_m_date",
                         format_func=lambda x: date_longue(x).capitalize())
        i = h.indice(d)
        a = analyser_grille(h, h.numeros(i), h.chance(i), R, d, rm, tables(h, d))
        bandeau_verdict(a, h)
        U.afficher(U.carte(f"Tirage du {date_longue(d)}", boules(h.numeros(i), h.chance(i))))
        afficher_analyse(a, h, "lo_m_un", montrer_variante=False)
    with t2:
        c1, c2, c3 = st.columns(3)
        ans = c1.number_input("Dernières années", 1, 18, 3, key="lo_m_ans")
        par = c2.selectbox("Grilles au hasard par tirage", [50, 100, 200, 500], index=2, key="lo_m_par")
        fin = h.dates[-1]
        debut = moins(fin, int(ans))
        c3.markdown(f"<div style='padding-top:1.9rem'>du {debut:%d/%m/%Y} au {fin:%d/%m/%Y}</div>",
                    unsafe_allow_html=True)
        if st.button("Lancer le rétro-test", type="primary", key="lo_m_go"):
            st.session_state.lo_m_lance = True
        if st.session_state.get("lo_m_lance"):
            with st.spinner("Rétro-test en cours..."):
                er = _etude_retro(cle_hist(), debut, fin, " ; ".join(rm.resume()), rm, int(par))
            c1, c2, c3 = st.columns(3)
            with c1:
                U.afficher(chiffre("Vrais tirages acceptés", pct(er.taux_reels), f"{er.acceptes} sur {er.nb}"))
            with c2:
                U.afficher(chiffre("Grilles au hasard acceptées", pct(er.taux_hasard),
                                   f"{entier(er.nb_hasard)} grilles jugées aux mêmes dates"))
            with c3:
                U.afficher(chiffre("Fenêtres tronquées", str(er.tronquees),
                                   "tirages avant octobre 2023 : résultat moins sûr" if er.tronquees else "aucune"))
            st.caption("Ce test décrit le filtre ; il ne mesure pas un pouvoir prédictif et on ne doit pas s'attendre "
                       "à un écart durable entre les deux chiffres.")
            df = pd.DataFrame([{"Date": l.date_tirage.strftime("%d/%m/%Y"), "Tirage": f"{txt(l.numeros)} + {l.chance}",
                                "Verdict": "accepté" if l.valide else "rejeté", "Max éléments communs": l.max_communs,
                                "Raison": l.raison, "Hasard accepté": pct(er.hasard_par_date.get(l.date_tirage, 0)),
                                "Fenêtre tronquée": "oui" if l.tronquee else ""} for l in reversed(er.lignes)])
            st.dataframe(df, hide_index=True, width="stretch")
            telechargements(X.feuilles_retro(er.lignes, er.taux_hasard), "retro_test_loto", "lo_m_x")


@st.cache_data(show_spinner=False)
def _taux(cle: str, T: date, rm_txt: str, _rm, n: int):
    return E.taux_acceptation(hist(), R, T, _rm, n)


def page_etude(h):
    U.bandeau("Étude des comportements", "Ce que la méthode et les filtres retiennent, mesuré sur des grilles au "
                                         "hasard. Rien ici ne prédit un tirage.")
    if not len(h):
        return
    T = reference_par_defaut(h, R)
    t1, t2, t3, t4 = st.tabs(["Taux d'acceptation", "Repères des 3 éléments", "Éléments communs entre tirages",
                              "Grilles rares contre hasard"])
    with t4:
        B.page_rares(cle_hist(), lambda: E.jeu_rares(hist(), R), "lo")
    with t1:
        rm = bloc_methode("lo_m_e", T)
        n = st.selectbox("Grilles au hasard", [5000, 20000, 50000], index=1, key="lo_m_e_n")
        taux = _taux(cle_hist(), T, " ; ".join(rm.resume(T)), rm, int(n))
        U.afficher(chiffre(f"Grilles au hasard acceptées pour le {T:%d/%m/%Y}", pct(taux),
                           f"sur {entier(n)} grilles · méthode : {'active' if rm.actives else 'indifférente'}"))
        st.caption("Avec ma méthode, environ une grille sur cinq passe : la plupart des grilles ont au moins un "
                   "sous-ensemble de 4 éléments déjà sorti hors des fenêtres.")
    with t2:
        rep = reperes()
        st.markdown(f"**Calculés le {rep['calcule_le']}** sur {entier(rep['nb_grilles'])} grilles au hasard, avec "
                    f"{entier(rep['nb_tirages'])} tirages (tirage visé {date.fromisoformat(rep['reference']):%d/%m/%Y}).")
        st.dataframe(pd.DataFrame([
            {"Repère": "Tirages à exactement 3 éléments communs : moyenne", "Valeur": f"{rep['moyenne']:.2f}"},
            {"Repère": "Écart-type", "Valeur": f"{rep['ecart_type']:.2f}"},
            {"Repère": f"Bande moyenne ± {rep['bande']:g} écart-type", "Valeur": f"{rep['min_bande']} à {rep['max_bande']}"},
            {"Repère": "Grilles dans la bande", "Valeur": f"{rep['part_bande']:.1f} %"},
            {"Repère": "8 grilles sur 10 entre", "Valeur": f"{rep['q10']} et {rep['q90']}"},
            {"Repère": f"Plus récent tirage à 3 éléments ≥ {rep['anciennete_mois']} mois", "Valeur": f"{rep['part_anciennete']:.1f} %"},
        ]), hide_index=True, width="stretch")
        if st.button("Recalculer les repères", key="lo_rep_go", type="primary"):
            with st.spinner("Calcul sur 100 000 grilles au hasard..."), cnx() as c:
                A.recalculer_reperes(c, hist(False), R)
            st.rerun()
    with t3:
        d = distribution_paires(h)
        tot = sum(d.values()) or 1
        st.dataframe(pd.DataFrame([{"Éléments communs": k, "Couples de tirages": entier(v), "Part": pct(v / tot, 3)}
                                   for k, v in sorted(d.items(), reverse=True)]), hide_index=True, width="stretch")
        st.caption("Pour chaque couple de tirages du format actuel, le nombre d'éléments communs (numéros + Chance).")
    rappel_passe()


# --- Repères du jour J ------------------------------------------------------------------------------

def _zone_txt(b: int, ht: int) -> str:
    return f"entre {b} et {ht}" if ht < 10 ** 9 else "pas assez de tirages"


def _moy_txt(m: float) -> str:
    return f"{m:.1f}".replace(".", ",")


def envoyer_generateur(T: date, methode):
    """« Envoyer au générateur » : critères sur la moyenne des vrais tirages d'avant T ; « Ma méthode » en plus
    si demandé ; methode == "optimum" : Méthode optimum. Le générateur s'ouvre sur la même date visée."""
    if methode == "optimum":
        poser_optimum(T)
        st.session_state["lo_g_T"] = T
        st.session_state["lo_page"] = "Générateur de grilles"
        return
    poser_moyenne(T)
    if methode:
        poser_methode("lo_c_m", True)
        st.session_state["lo_c_preset"] = PERSO
    st.session_state["lo_g_T"] = T
    st.session_state["lo_page"] = "Générateur de grilles"


def page_jour_j(h):
    U.bandeau("Repères du jour J", "Pour la date choisie, chaque critère calculé sur les vrais tirages publiés avant "
                                   "elle, sans saisir de grille. Ces repères décrivent le passé ; ils ne prédisent pas "
                                   "le tirage.")
    if not len(h):
        return
    st.session_state.setdefault("lo_jj_T", prochain_tirage())
    c1, c2 = st.columns([1, 2])
    T = c1.date_input("Tirage visé (jour J)", min_value=h.dates[1], format="DD/MM/YYYY", key="lo_jj_T",
                      help="Seuls les tirages publiés avant cette date comptent.")
    st.session_state.setdefault("lo_c_m_sec", ReglesMethode.depuis(R).seconds)
    sec = c2.checkbox(TITRE_SECONDS, key="lo_c_m_sec", help=AIDE_SECONDS)
    with st.spinner("Calcul des repères..."):
        zt = zones(T)
        hh = avec_seconds(hist()) if sec else hist()
        zn = zones_niveaux(hh)
        fin = hh.avant(T)
    rm = ReglesMethode.depuis(R)
    st.caption(f"Tirage du {date_longue(T)} : {entier(zt.nb_tirages)} tirages publiés avant cette date "
               f"(et {entier(zt.nb_seconds)} 2nd tirages pour la forme des numéros).")
    ind = "aucune contrainte"
    lignes = []
    cles_niv = {4: "niv4", 3: "niv3", 2: "niv2", 1: "niv1"}
    for n in range(6, -1, -1):
        z = zt.zones.get(cles_niv.get(n, ""))
        if n in rm.rejet_k:
            meth = "rejet direct (aucun tirage accepté)"
        elif rm.mode == "moyenne" and n in rm.niveaux:
            b, ht, _ = zn.zone(fin, n)
            meth = _zone_txt(b, ht)
        else:
            meth = "pas utilisé"
        _, _, m = zn.zone(fin, n)
        moy80 = f"entre {z.bas} et {z.haut}" if z else "pas utilisé"
        rej_o = "rejet direct (aucun tirage accepté)" if n >= 5 else None
        lignes.append({"Critère": f"Tirages passés à {nom_niveau(n)}",
                       "Moyenne des vrais tirages": _moy_txt(z.moyenne if z else m),
                       "Moyenne des tirages (80 %)": moy80, "Ma méthode": meth,
                       "Méthode optimum, base Moyenne": rej_o or moy80,
                       "Méthode optimum, base Indifférent": rej_o or ind, "Indifférent": ind})
    for k, (lib, _) in M.CRITERES.items():
        if k.startswith("niv"):
            continue
        z = zt.zones.get(k)
        if z is None:
            continue
        u = f" {z.unite}" if z.unite else ""
        lignes.append({"Critère": lib, "Moyenne des vrais tirages": _moy_txt(z.moyenne) + u,
                       "Moyenne des tirages (80 %)": f"entre {z.bas} et {z.haut}{u}",
                       "Ma méthode": "pas utilisé", "Méthode optimum, base Moyenne": f"entre {z.bas} et {z.haut}{u}",
                       "Méthode optimum, base Indifférent": ind, "Indifférent": ind})
    zo = zones_opt(T)
    moy_del = moyenne_avec_delais()
    for k, zd in zo.delais.items():
        tr = f"entre {zd.tranche[0]} et {zd.tranche[1]} (tranche la plus chargée)"
        lignes.append({"Critère": f"Délai moyen de retour des {O.nom_groupe(k)} (jours)",
                       "Moyenne des vrais tirages": f"{zd.moyenne:.0f}",
                       "Moyenne des tirages (80 %)": f"entre {zd.bas} et {zd.haut}" if moy_del else
                       "pas utilisé (case décochée)", "Ma méthode": "pas utilisé",
                       "Méthode optimum, base Moyenne": tr, "Méthode optimum, base Indifférent": tr,
                       "Indifférent": ind})
    for k, zm in zo.mois.items():
        lignes.append({"Critère": f"Tirages à {k} numéros communs dans un même mois (le plus chargé)",
                       "Moyenne des vrais tirages": _moy_txt(zm.moyenne),
                       "Moyenne des tirages (80 %)": "pas utilisé", "Ma méthode": "pas utilisé",
                       "Méthode optimum, base Moyenne": f"au plus {O.LIMITES_MOIS[k]}",
                       "Méthode optimum, base Indifférent": f"au plus {O.LIMITES_MOIS[k]}", "Indifférent": ind})
    zmo = zones_motifs(h, T)
    elim = {m: "éliminé d'office" for m in K.elimines_optimum(False)}
    couv = K.COUVERT_MOYENNE
    lignes += K.lignes_jour_j((K.PAIRES2, K.TRIPLET, *FORMES_OPT), zmo,
                              ("Moyenne des tirages (80 %)", "Ma méthode", "Méthode optimum, base Moyenne",
                               "Méthode optimum, base Indifférent", "Indifférent"),
                              {"Moyenne des tirages (80 %)": couv,
                               "Méthode optimum, base Moyenne": {**couv, **elim},
                               "Méthode optimum, base Indifférent": elim})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    st.caption("Moyenne des tirages : la zone où tombent 80 % des vrais tirages. Ma méthode : rejet direct à "
               f"{texte_niveaux(rm.rejet_k)} éléments communs, puis {texte_niveaux(rm.niveaux)} éléments comparés à "
               "la zone des vrais tirages (chaque vrai tirage comparé à tous les autres). Indifférent : le critère "
               "n'écarte aucune grille. Méthode optimum : le rejet direct à 5 éléments ou plus (4 numéros + Chance, "
               "ou 5 numéros), les délais de retour des groupes de 4, 3 et 2 numéros sur leur tranche la plus chargée "
               "(la moitié des vrais tirages, pondérés par la longueur de leur historique) et les limites par mois. "
               "Base Moyenne : en plus de tous les critères de la moyenne des tirages. Base Indifférent : en partant "
               "d'une feuille vierge, seulement ces critères.")
    K.tableau_jour_j((K.PAIRES2, K.TRIPLET, *FORMES_OPT), zmo, T)
    tableau_restantes_methodes(T)
    c1, c2, c3 = st.columns([1, 1, 1])
    c1.button("Envoyer au générateur", key="lo_jj_go", type="primary", width="stretch",
              on_click=envoyer_generateur, args=(T, False),
              help="Ouvre le générateur sur cette date, chaque critère réglé sur la moyenne des tirages. "
                   "Vous pouvez ensuite tout ajuster.")
    c2.button("Envoyer avec Ma méthode en plus", key="lo_jj_go_m", width="stretch",
              on_click=envoyer_generateur, args=(T, True),
              help="Même chose, et la méthode de rareté (Ma méthode) est activée en plus.")
    with c1:
        choix_delais_moyenne("lo_jj")
    c3.button("Envoyer avec la Méthode optimum", key="lo_jj_go_o", width="stretch",
              on_click=envoyer_generateur, args=(T, "optimum"), help=AIDE_OPTIMUM)
    with c3:
        choix_base_optimum("lo_jj")
    rappel_passe()


def page_generateur(h):
    U.bandeau("Générateur de grilles", "Candidates au hasard, filtres de forme, méthode de rareté, filtres des 3 "
                                       "éléments et corrélation, puis classement par rareté et diversification.")
    if not len(h):
        return
    st.session_state.setdefault("lo_g_T", prochain_tirage())
    T = st.date_input("Tirage visé (T)", min_value=h.dates[1], format="DD/MM/YYYY", key="lo_g_T",
                      help="Seuls les tirages d'avant cette date comptent.")
    c = formulaire_criteres(h, T)
    with st.container(key="carte_lo_gen"):
        st.markdown("#### Réglages de la génération")
        c1, c2, c3, c4, c5 = st.columns(5)
        c.nombre = int(c1.number_input("Grilles proposées", 1, 30, int(R.brut["generateur"]["nb_grilles"]), key="lo_g_n"))
        c.candidates = int(c2.selectbox("Candidates", [50000, 100000, 200000, 400000],
                                        index=2, key="lo_g_cand"))
        mc = c3.selectbox("Éléments communs entre deux grilles (max)", [INDIF, 0, 1, 2, 3, 4], index=3, key="lo_g_mc")
        c.max_communs_entre = None if mc == INDIF else int(mc)
        c.classement = c4.selectbox("Classement", ["les_deux", "triplets", "paires", "hasard"], key="lo_g_cl",
                                    format_func={"les_deux": "Triplets et paires", "triplets": "Triplets",
                                                 "paires": "Paires", "hasard": "Au hasard"}.get)
        g = c5.number_input("Graine (0 = au hasard)", 0, 10 ** 9, 0, key="lo_g_graine")
        c.graine = int(g) or None
    st.markdown("**Filtres actifs** : " + " · ".join(c.resume(T)))
    bloc_restantes(c, T, "lo_gen")
    if st.button("Générer les grilles", type="primary", key="lo_g_go"):
        with st.spinner("Génération en cours (quelques secondes)..."):
            try:
                st.session_state.lo_g_res = (T, generer(h, c, R, T, tables(h, T)), c.methode)
            except ValueError as e:
                st.error(str(e))
    res = st.session_state.get("lo_g_res")
    if not res:
        rappel_hasard(h)
        return
    T0, r, rm = res
    st.markdown(f"**{entier(r.valides)} grille(s) valide(s) sur {entier(r.candidates)} candidates** "
                f"(tirage visé {T0:%d/%m/%Y})")
    if r.eliminees:
        st.dataframe(pd.DataFrame([{"Filtre": k, "Candidates éliminées": entier(v)} for k, v in
                                   sorted(r.eliminees.items(), key=lambda kv: -kv[1])]), hide_index=True, width="stretch")
    if r.message:
        st.warning(r.message)
    preuves = []
    for n, gp in enumerate(r.grilles, 1):
        a = analyser_grille(h, gp.numeros, gp.chance, R, T0, rm or ReglesMethode.depuis(R), tables(h, T0))
        if a.methode.fenetres_actives:
            sous = " ; ".join(f"{s.texte} ({', '.join(f'{d:%d/%m/%Y}' for d in s.dates)} : "
                              f"{'+'.join(sum(s.fenetres, [])) or 'hors fenêtres'})" for s in a.sous_ensembles) or "aucun"
        else:
            sous = " ; ".join(f"{s.texte} (sorti le {', '.join(f'{d:%d/%m/%Y}' for d in s.dates)})"
                              for s in a.sous_ensembles) or "aucun"
        verdict = "acceptée" if a.valide else "rejetée"
        preuves.append({"numeros": gp.numeros, "chance": gp.chance, "verdict": verdict, "triplets": gp.triplets,
                        "paires": gp.paires, "nb_trois": gp.nb_trois, "sous_ensembles": sous})
        with st.container(key=f"carte_lo_g_{n}"):
            U.afficher(f'<div class="tirage"><div class="date">Grille {n}</div>{boules(gp.numeros, gp.chance)}'
                       f'<span class="score">{verdict} · {gp.triplets} triplet(s) déjà sorti(s) · paires {gp.paires} · '
                       f'{gp.nb_trois} tirages à 3 éléments</span></div>')
            st.caption("Sous-ensembles de 4 déjà sortis : " + sous)
            c1, c2, c3 = st.columns([1, 1, 2])
            sec = c1.checkbox("2nd tirage", key=f"lo_g_sec_{n}")
            if c2.button("Ajouter à mes grilles jouées", key=f"lo_g_add_{n}"):
                ajouter_jouee(T0, gp.numeros, [gp.chance], sec, 0.0, "generateur")
    if preuves:
        telechargements(X.feuilles_grilles(preuves), f"preuves_grilles_{T0:%Y%m%d}", "lo_g_x")
    rappel_hasard(h)


def page_grilles(h):
    U.bandeau("Mes grilles jouées", "Vos grilles, vérifiées toutes seules après chaque tirage : rang, gain, 2nd "
                                    "tirage, et le budget commun à tous les jeux.")
    hn = hist(False)
    with cnx() as c:
        liste = S.grilles(c, R, hn)
    with st.expander("➕  Ajouter une grille", expanded=not liste):
        c0 = st.columns(3)
        multiple = c0[0].toggle("Grille multiple", key="lo_gj_multiple")
        sec = c0[1].toggle(f"2nd tirage (+{euros(R.prix_second)} par grille simple)", key="lo_gj_sec")
        n7 = c0[2].selectbox("Numéro7", [0.0] + R.prix_numero7, key="lo_gj_n7",
                             format_func=lambda x: "aucun" if not x else euros(x, 0))
        gauche, droite = st.columns([3, 2], gap="large")
        with gauche:
            nums = U.choisir_numeros("lo_jouee", "Numéros joués" + (" (5 à 9)" if multiple else " (5)"),
                                     maxi=9 if multiple else 5, mini=5, options=range(1, 50))
        with droite:
            chs = choisir_chance("jouee", "Numéro Chance" + (" (1 à 10)" if multiple else ""),
                                 maxi=10 if multiple else 1, mini=1)
            jour = st.date_input("Date du tirage (lundi, mercredi ou samedi)", prochain_tirage(), format="DD/MM/YYYY",
                                 key="lo_gj_date")
            prix = None
            if nums and chs:
                try:
                    prix = R.prix(len(nums), len(chs), sec, n7)
                    st.caption(f"Prix : {euros(prix)} ({R.nb_grilles_simples(len(nums), len(chs))} grille(s) simple(s))"
                               + (" · tarif des grilles multiples à vérifier" if multiple else ""))
                except ValueError as e:
                    st.error(str(e))
            if st.button("Enregistrer la grille", type="primary", disabled=prix is None, key="lo_gj_ok"):
                ajouter_jouee(jour, nums, chs, sec, n7, "saisie")
                U.vider("lo_jouee")
                vider_chance("jouee")
                st.rerun()
    if liste:
        t = S.bilan(liste)[0]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            U.afficher(chiffre("Grilles vérifiées", str(t["grilles"]), f"{t['en_attente']} en attente du tirage"))
        with c2:
            U.afficher(chiffre("Total joué", euros(t["investi"])))
        with c3:
            U.afficher(chiffre("Total gagné", euros(t["gagne"])))
        with c4:
            U.afficher(chiffre("Solde", euros(t["solde"]), "", couleur_solde(t["solde"])))
        par = st.radio("Bilan", ["Par mois", "Par jour"], horizontal=True, key="lo_gj_par")
        b = S.bilan(liste, {"Par mois": "mois", "Par jour": "jour"}[par])
        st.dataframe(pd.DataFrame([{"Période": x["periode"], "Grilles": x["grilles"], "Joué": x["investi"],
                                    "Gagné": x["gagne"], "Solde": x["solde"], "En attente": x["en_attente"]} for x in b]),
                     hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.2f €") for k in ("Joué", "Gagné", "Solde")})
        st.markdown("#### Détail")
        for g in liste:
            tn, tc = set(), None
            if g.resultat_connu:
                i = hn.indice(g.date_tirage)
                tn, tc = set(hn.numeros(i)), hn.chance(i)
                rangs = ", ".join(R.libelle_rang(k, c, g.date_tirage) + (f" ×{n}" if n > 1 else "")
                                  for (k, c), n in sorted(g.combos.items(), key=lambda kv: (-kv[0][0], -kv[0][1])))
                etat = f"{g.bons} bon(s) numéro(s){' + Chance' if g.chance_trouvee else ''} · {rangs or 'perdu'}"
                if g.second and g.bons_second is not None:
                    etat += f" · 2nd tirage : {g.bons_second} bon(s) numéro(s)"
                etat += (f" · gain {euros(g.gain_total)}" if g.gain_disponible else " · gain non disponible")
                if g.gain_manuel is not None:
                    etat += " (saisi à la main)"
            else:
                etat = "en attente du tirage"
            c1, c2, c3 = st.columns([7, 1.4, 1])
            opts = (" · multiple" if g.multiple else "") + (" · 2nd tirage" if g.second else "") + \
                   (f" · Numéro7 {euros(g.numero7, 0)}" if g.numero7 else "") + (" · générateur" if g.origine == "generateur" else "")
            gagne = bool(g.resultat_connu and (g.combos or g.combos_second or (g.gain_total or 0) > 0))
            c1.markdown(f'<div class="{U.classe_resultat(g.resultat_connu, gagne)}"><div class="date">'
                        f'{g.date_tirage:%d/%m/%Y}<small>{euros(g.mise)}{opts}'
                        f'</small></div>{boules(g.numeros, None, tn, petite=True, style="", chances=g.chances, chance_tiree=tc)}'
                        f'<span class="score">{U.marque_resultat(g.resultat_connu, gagne)}{html.escape(etat)}</span>'
                        f'</div>', unsafe_allow_html=True)
            if g.resultat_connu:
                with c2.popover("Gain à la main"):
                    v = st.number_input("Montant (€)", 0.0, 1e8, float(g.gain_manuel or 0.0), key=f"lo_gm_{g.id}")
                    if st.button("Enregistrer", key=f"lo_gm_ok_{g.id}"):
                        with cnx() as c:
                            S.saisir_gain(c, g.id, v)
                        st.rerun()
                    if g.gain_manuel is not None and st.button("Revenir au gain FDJ", key=f"lo_gm_x_{g.id}"):
                        with cnx() as c:
                            S.saisir_gain(c, g.id, None)
                        st.rerun()
            if c3.button("Supprimer", key=f"lo_suppr{g.id}"):
                with cnx() as c:
                    S.supprimer_grille(c, g.id)
                st.rerun()
        st.caption("Numéro7 : prix compté dans la mise, gains non suivis ici. « Gain non disponible » : un rang est "
                   "gagné mais le fichier FDJ n'a pas encore le montant ; vous pouvez le saisir à la main.")
    else:
        st.caption("Aucune grille Loto enregistrée.")
    st.markdown("#### Tous les jeux")
    try:
        with cnx() as c:
            tous = S.bilan_tous_jeux(c, RK)
        st.dataframe(pd.DataFrame([{"Jeu": x["jeu"], "Grilles vérifiées": x["grilles"], "Joué": x["investi"],
                                    "Gagné": x["gagne"], "Solde": x["solde"], "En attente": x["en_attente"]}
                                   for x in tous]), hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.2f €") for k in ("Joué", "Gagné", "Solde")})
    except Exception as err:
        st.caption(f"Bilan commun indisponible : {err}")
    st.markdown("#### Budget (commun au Keno, à EuroDreams, à EuroMillions et au Loto)")
    from keno import suivi as SK
    with cnx() as c:
        budget = SK.lire_budget(c, RK)
    c1, c2, c3 = st.columns([2, 2, 1])
    bj = c1.number_input("Maximum par jour (0 = aucun)", 0.0, 10000.0, float(budget["max_par_jour"] or 0), 1.0, key="lo_bj")
    bm = c2.number_input("Maximum par mois (0 = aucun)", 0.0, 100000.0, float(budget["max_par_mois"] or 0), 5.0, key="lo_bm")
    c3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    if c3.button("Enregistrer", key="lo_budget_ok", width="stretch"):
        with cnx() as c:
            SK.fixer_budget(c, bj or None, bm or None)
        st.success("Budget enregistré.")
    with cnx() as c:
        for x in S.alertes_budget(c, RK, prochain_tirage()):
            st.warning(x)


@st.cache_data(show_spinner=False)
def _formes(cle: str, debut: date, fin: date):
    h = hist(False)
    idx = A.periode(h, debut, fin)
    hz = _hasard(20000, 777)[:, :5]
    tir = h.nums[idx]
    return {"pairs": A.comparaison_formes(tir, hz, "pairs"), "bas": A.comparaison_formes(tir, hz, "bas"),
            "somme": A.comparaison_formes(tir, hz, "somme", A.CLASSES_SOMME),
            "consecutifs": A.comparaison_formes(tir, hz, "consecutifs"),
            "max_dizaine": A.comparaison_formes(tir, hz, "max_dizaine")}


def tableau_formes(lignes):
    st.dataframe(pd.DataFrame([{"Valeur": l["valeur"], "Tirages": l["tirages"], "Part des tirages": pct(l["part_tirages"]),
                                "Grilles au hasard": pct(l["part_hasard"])} for l in lignes]),
                 hide_index=True, width="stretch")


def page_stats(h):
    U.bandeau("Statistiques", "Format actuel, période réglable : fréquences et retards, formes, paires et triplets, "
                              "2nd tirage. L'ancien format (6/49) est montré à part.")
    hn = hist(False)
    if not len(hn):
        return
    c1, c2 = st.columns(2)
    debut = c1.date_input("Du", hn.dates[0], hn.dates[0], hn.dates[-1], format="DD/MM/YYYY", key="lo_s_du")
    fin = c2.date_input("Au", hn.dates[-1], hn.dates[0], hn.dates[-1], format="DD/MM/YYYY", key="lo_s_au")
    idx = A.periode(hn, debut, fin)
    st.caption(f"{entier(len(idx))} tirages normaux sur la période.")
    t1, t2, t3, t4, t5 = st.tabs(["Fréquences et retards", "Formes de tirage", "Paires et triplets", "2nd tirage",
                                  "Ancien format (1976-2008)"])
    with t1:
        nums, chs = A.frequences(hn, R, idx)
        df = pd.DataFrame([{"Numéro": x["numero"], "Sorties": x["sorties"], "Attendu": round(x["attendu"], 1),
                            "Retard (tirages)": x["retard"],
                            "Dernière sortie": x["derniere"].strftime("%d/%m/%Y") if x["derniere"] else ""} for x in nums])
        st.bar_chart(df, x="Numéro", y="Sorties", color=VERT)
        st.dataframe(df, hide_index=True, width="stretch")
        dfc = pd.DataFrame([{"Chance": x["chance"], "Sorties": x["sorties"], "Attendu": round(x["attendu"], 1),
                             "Retard (tirages)": x["retard"],
                             "Dernière sortie": x["derniere"].strftime("%d/%m/%Y") if x["derniere"] else ""} for x in chs])
        st.markdown("**Numéro Chance**")
        st.bar_chart(dfc, x="Chance", y="Sorties", color=OR)
        st.dataframe(dfc, hide_index=True, width="stretch")
    with t2:
        f = _formes(cle_hist(), debut, fin)
        for cle, titre in (("pairs", "Numéros pairs"), ("bas", "Numéros bas (1 à 24)"), ("somme", "Somme des 5 numéros"),
                           ("consecutifs", "Paires de numéros qui se suivent"), ("max_dizaine", "Maximum dans une dizaine")):
            st.markdown(f"**{titre}** (tirages réels et 20 000 grilles au hasard)")
            tableau_formes(f[cle])
    with t3:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Triplets d'éléments les plus sortis**")
            st.dataframe(pd.DataFrame(A.top_combinaisons(hn, 3, 30, idx)), hide_index=True, width="stretch")
        with c2:
            st.markdown("**Paires d'éléments les plus sorties**")
            st.dataframe(pd.DataFrame(A.top_combinaisons(hn, 2, 30, idx)), hide_index=True, width="stretch")
        st.markdown("**Chercher une combinaison** (2 à 4 numéros, avec ou sans Chance)")
        cn = U.choisir_numeros("lo_combi", "Numéros", maxi=4, options=range(1, 50), hasard=False)
        cc = choisir_chance("combi", "Chance (facultatif)", 1)
        el = list(cn) + ([case_chance(cc[0])] if cc else [])
        if len(el) >= 2:
            ds = A.chercher_combinaison(hn, el)
            st.write(f"{len(ds)} tirage(s) : " + ", ".join(f"{d:%d/%m/%Y}" for d in ds[:60]))
    with t4:
        f2 = A.frequences_second(hn, R, idx)
        n2 = sum(1 for i in idx if hn.second[i].any())
        st.caption(f"{entier(n2)} tirages avec 2nd tirage sur la période (depuis le 04/11/2019).")
        df2 = pd.DataFrame([{"Numéro": x["numero"], "Sorties": x["sorties"], "Attendu": round(x["attendu"], 1),
                             "Retard (tirages)": x["retard"]} for x in f2])
        st.bar_chart(df2, x="Numéro", y="Sorties", color=VERT)
        st.dataframe(df2, hide_index=True, width="stretch")
    with t5:
        with cnx() as c:
            anc = c.execute("SELECT date_tirage, rang_tirage, numeros, complementaire FROM loto_tirages "
                            "WHERE type = 'ancien' ORDER BY date_tirage DESC, rang_tirage DESC").fetchall()
        st.caption(f"{entier(len(anc))} tirages de l'ancien format (6 numéros + complémentaire). Ils ne servent pas à "
                   "la méthode : ils ne sont pas comparables aux grilles de 5 numéros + Chance.")
        if anc:
            arr = np.array([[int(x) for x in r["numeros"].split(",")] for r in anc])
            fr = [(n, int((arr == n).any(1).sum())) for n in range(1, 50)]
            st.bar_chart(pd.DataFrame(fr, columns=["Numéro", "Sorties"]), x="Numéro", y="Sorties", color=VERT)
            st.dataframe(pd.DataFrame([{"Date": r["date_tirage"], "Tirage du jour": r["rang_tirage"],
                                        "Numéros": r["numeros"].replace(",", " "), "Complémentaire": r["complementaire"]}
                                       for r in anc[:300]]), hide_index=True, width="stretch")
    rappel_passe()


def page_quasi(h):
    U.bandeau("Quasi-répétitions", "Anciens tirages qui partagent 4 éléments ou plus avec un tirage, ou tous les "
                                   "sous-ensembles de 4 éléments d'une grille déjà sortis.")
    if len(h) < 2:
        return
    t1, t2, t3 = st.tabs(["Pour un tirage", "Pour une grille", "Toutes les quasi-répétitions"])
    with t1:
        d = st.selectbox("Tirage", list(reversed(h.dates[1:])), key="lo_q_date",
                         format_func=lambda x: date_longue(x).capitalize())
        i = h.indice(d)
        k = elements_communs(h, h.elements[i:i + 1], i)[0]
        lignes = [j for j in range(i - 1, -1, -1) if k[j] >= 4]
        U.afficher(U.carte(f"Tirage du {date_longue(d)}", boules(h.numeros(i), h.chance(i))))
        st.markdown(f"**{len(lignes)} ancien(s) tirage(s) avec 4 éléments ou plus en commun**")
        for j in lignes:
            mois_ = (d.year - h.dates[j].year) * 12 + d.month - h.dates[j].month - (d.day < h.dates[j].day)
            U.afficher(ligne_tirage(h.dates[j], h.numeros(j), h.chance(j), h.numeros(i), h.chance(j) == h.chance(i),
                                    f"{k[j]} éléments · écart {texte_duree(mois_ // 12, mois_ % 12)}"))
    with t2:
        nums = U.choisir_numeros("lo_quasi", "Vos 5 numéros", maxi=5, mini=5, options=range(1, 50))
        ch = choisir_chance("quasi", "Numéro Chance", 1, 1)
        if len(nums) == 5 and len(ch) == 1:
            T = prochain_tirage()
            a = analyser_grille(h, nums, ch[0], R, T, ReglesMethode.depuis(R), tables(h, T))
            st.caption("Fenêtres de ma méthode pour le prochain tirage : "
                       + " · ".join(f"{n} {t}" for n, t in a.methode.textes(T).items()))
            table_sous_ensembles(a)
    with t3:
        niveau = st.radio("Au moins", [5, 4], horizontal=True, key="lo_q_niv",
                          format_func=lambda x: f"{x} éléments communs")
        q = paires_quasi(h, niveau)
        st.markdown(f"**{entier(len(q))} couple(s) de tirages**")
        st.dataframe(pd.DataFrame([{"Ancien tirage": f"{h.dates[a]:%d/%m/%Y}", "Numéros": f"{txt(h.numeros(a))} + {h.chance(a)}",
                                    "Tirage récent": f"{h.dates[b]:%d/%m/%Y}", "Numéros ": f"{txt(h.numeros(b))} + {h.chance(b)}",
                                    "Éléments communs": e} for a, b, e in sorted(q, key=lambda x: -x[1])[:2000]]),
                     hide_index=True, width="stretch")
    rappel_passe()


def page_regles(h):
    U.bandeau("Règles et avertissements", "Le jeu, la méthode, les valeurs vérifiées et celles à vérifier.")
    st.markdown("#### Avertissements")
    for a in S.avertissements(R, len(h)):
        st.markdown(f"- {a}")
    st.markdown("#### Le jeu (config/loto.yaml)")
    st.dataframe(pd.DataFrame([
        {"Règle": "Format actuel", "Valeur": f"5 numéros sur {R.numeros_total} + 1 Numéro Chance sur {R.chance_total}, depuis le {R.date_debut:%d/%m/%Y}"},
        {"Règle": "Combinaisons", "Valeur": entier(R.combinaisons())},
        {"Règle": "Tirages", "Valeur": f"lundi, mercredi et samedi à {heure(R.heure_tirage)} · jeu jusqu'à {heure(R.heure_limite_jeu)} · résultats dès {heure(R.heure_resultats)}"},
        {"Règle": "Prix d'une grille simple", "Valeur": euros(R.mise)},
        {"Règle": "Option 2nd tirage", "Valeur": f"+{euros(R.prix_second)} (depuis le {R.debut_second:%d/%m/%Y}, mêmes 5 numéros, sans Chance)"},
        {"Règle": "Option Numéro7", "Valeur": " ou ".join(euros(x, 0) for x in R.prix_numero7) + " (gains non suivis)"},
        {"Règle": "Cagnotte", "Valeur": f"{entier(R.valeur('cagnotte_minimale'))} € minimum, +{entier(R.valeur('cagnotte_progression'))} € par tirage sans gagnant"},
        {"Règle": "Plafond de la cagnotte", "Valeur": str(R.valeur("cagnotte_plafond"))},
        {"Règle": "Grilles par bulletin", "Valeur": str(R.valeur("grilles_par_bulletin"))},
        {"Règle": "Grilles maximum en ligne", "Valeur": str(R.valeur("grilles_max_en_ligne"))},
        {"Règle": "Taux de retour aux joueurs", "Valeur": f"{R.taux_retour():.2f} %".replace(".", ",")},
        {"Règle": "Prix des grilles multiples", "Valeur": "calculé grille simple par grille simple (tarif officiel À_VÉRIFIER)"},
    ]), hide_index=True, width="stretch")
    st.markdown("#### Les rangs")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Depuis le 06/03/2017 (9 rangs)**")
        st.dataframe(pd.DataFrame([{"Rang": r, "Combinaison": R.libelle_rang_txt(t),
                                    "Probabilité": f"1 sur {entier(round(1 / R.probabilite_rang(r)))}"}
                                   for r, t in R.textes_rangs().items()]), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Du 06/10/2008 au 04/03/2017 (6 rangs)**")
        st.dataframe(pd.DataFrame([{"Rang": r, "Combinaison": R.libelle_rang_txt(t)}
                                   for r, t in R.textes_rangs(R.date_debut).items()]), hide_index=True, width="stretch")
        st.markdown("**2nd tirage (4 rangs)**")
        st.dataframe(pd.DataFrame([{"Rang": r, "Bons numéros": k} for r, k in R.rangs_second().items()]),
                     hide_index=True, width="stretch")
    st.caption("Tables vérifiées le 02/12/2026 avec les nombres de gagnants des fichiers FDJ.")
    st.markdown("#### Ma méthode de rareté")
    T = reference_par_defaut(hist(False), R)
    for x in ReglesMethode.depuis(R).resume(T):
        st.markdown(f"- {x}")
    st.markdown("- Super Loto et Grand Loto : exclus par défaut (case à cocher sur l'Accueil).\n"
                "- Pour un tirage visé avant octobre 2023, la fenêtre la plus ancienne dépasse le début du format "
                "actuel : l'écran affiche « fenêtre tronquée : résultat moins sûr ».")


CSS_LOTO = """
<style>
:root { --bleu-nuit:#3d0a14; --bleu:#b71c1c; --orange:#c62828; --jaune:#f2c230; --gagne:#0288d1; --gagne-texte:#fff; }
.stApp { background:#fbf4f4; }
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#3d0a14 0%,#9a1528 100%) !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background:rgba(255,255,255,.18) !important; box-shadow:inset 4px 0 0 #4fc3f7 !important; }
.bandeau { background:linear-gradient(110deg,#3d0a14 0%,#b71c1c 60%,#0277bd 100%) !important; }
.bandeau:after { background:radial-gradient(circle,#4fc3f7 0%,rgba(2,119,189,.35) 55%,transparent 72%) !important; }
.boule.tiree { background:radial-gradient(circle at 35% 30%,#ff8a80 0%,#c62828 55%,#5c0a14 100%) !important; }
.boule.trouve { background:radial-gradient(circle at 35% 30%,#ff8a80 0%,#c62828 55%,#5c0a14 100%) !important; color:#fff !important; }
.boule.chance { background:radial-gradient(circle at 35% 30%,#b3e5fc 0%,#0288d1 55%,#01579b 100%);
  color:#fff; font-weight:800; border:2px solid #01579b; }
.boule.chance.trouve { background:radial-gradient(circle at 35% 30%,#b3e5fc 0%,#0288d1 55%,#01579b 100%) !important; color:#fff !important; }
.gagne:has(.chance) { filter:drop-shadow(0 0 4px #c62828) drop-shadow(0 0 1px #c62828); }
.gagne:has(.chance) > .boule { box-shadow:0 0 0 2px #fff, 0 0 0 4px #c62828 !important; }
.gagne:has(.chance)::after { background:#c62828; }
.sep-chance { color:#0277bd; font-weight:800; margin:0 4px; font-size:1.2rem; }
.carte { border-top:3px solid #c62828; }
.logo-keno.lo { font-size:1.6rem; white-space:nowrap; }
.logo-keno.lo span { color:#4fc3f7 !important; }
.stButton > button[kind="primary"], .stFormSubmitButton > button, .stDownloadButton > button {
  background:linear-gradient(90deg,#b71c1c,#e53935) !important; color:#fff !important; border:none !important; }
.stButton > button[kind="secondary"] { border-color:#f0cfcf !important; }
.stTabs [aria-selected="true"] { background:#b71c1c !important; color:#fff !important; }
div[class*="st-key-carte_lo"] { background:#fff; border:1px solid #f0d9d9; border-top:3px solid #c62828;
  border-radius:12px; padding:12px 16px; }
div[class*="st-key-grille"] button[kind="pills"]:hover { border-color:#b71c1c; background:#fdeeee; }
div[class*="st-key-grille"]:not([class*="st-key-grille-etoile"]):not([class*="st-key-grille-rouge"]) button[kind="pillsActive"] {
  background:radial-gradient(circle at 35% 30%,#ff8a80 0%,#c62828 55%,#5c0a14 100%) !important;
  color:#fff !important; border-color:#5c0a14 !important; box-shadow:0 2px 6px rgba(198,40,40,.45) !important; }
div[class*="st-key-grille"]:not([class*="st-key-grille-etoile"]):not([class*="st-key-grille-rouge"]) button[kind="pillsActive"] p { color:#fff !important; }
div[class*="st-key-grille-etoile"] button[kind="pills"] { border-color:#b3e5fc; color:#01579b; }
div[class*="st-key-grille-etoile"] button[kind="pillsActive"] {
  background:radial-gradient(circle at 35% 30%,#b3e5fc 0%,#0288d1 55%,#01579b 100%) !important;
  color:#fff !important; border-color:#01579b !important; }
div[class*="st-key-grille-etoile"] button[kind="pillsActive"] p { color:#fff !important; font-weight:800; }
</style>
"""


def mise_a_jour_auto():
    """À l'ouverture, puis toutes les 20 minutes : rien n'est téléchargé si aucun tirage n'est attendu.
    La première fois : les 2 842 tirages fournis avec l'application, puis les fichiers FDJ (gains réels)."""
    derniere = st.session_state.get("lo_maj_heure")
    if derniere is not None and datetime.now() - derniere <= timedelta(minutes=20):
        return
    with cnx() as c:
        premiere = H.gains_importes(c) == 0
    msg = ("Premier lancement du Loto : chargement de l'historique et des gains FDJ (une à deux minutes)..."
           if premiere else "Vérification des nouveaux tirages du Loto...")
    with st.spinner(msg):
        try:
            with cnx() as c:
                rapports = H.mettre_a_jour(c)
        except Exception as err:      # pas de réseau : l'appli reste utilisable avec la base
            rapports = []
            st.session_state.lo_maj_erreur = str(err)
        if rapports or derniere is None:
            st.session_state.lo_maj = rapports
        try:      # historiques EuroMillions et EuroDreams pour la corrélation (même base)
            from eurodreams import historique as HED
            from eurodreams.db import connecter as connecter_ed
            with connecter_ed() as c:
                HED.mettre_a_jour(c)
        except Exception:
            pass
    st.session_state.lo_maj_heure = datetime.now()


def afficher():
    st.markdown(CSS_LOTO, unsafe_allow_html=True)
    mise_a_jour_auto()
    st.session_state.setdefault("lo_page", "Accueil")
    st.session_state.setdefault("lo_speciaux", bool(R.valeur("inclure_tirages_speciaux")))
    st.session_state.lo_speciaux = st.session_state.lo_speciaux      # gardé quand l'Accueil n'est pas affiché
    garder_reglages(st.session_state["lo_page"])
    h = hist()
    with st.sidebar:
        U.afficher('<div class="logo-keno lo">LO<span>TO</span></div>')
        page = st.radio("Menu Loto", list(PAGES), format_func=PAGES.get, key="lo_page", label_visibility="collapsed")
        st.set_page_config(page_title=f"{page} · Loto", page_icon="🍀")
        st.divider()
        st.caption(f"Historique : {info_historique(h)}")
        st.caption(f"Tirages lundi, mercredi et samedi · jeu jusqu'à {heure(R.heure_limite_jeu)}")
        st.caption(S.AIDE)
    if not len(h):
        st.error("Aucun tirage Loto en base. Utilisez « Mettre à jour maintenant » ou importez le fichier FDJ.")
        if st.session_state.get("lo_maj_erreur"):
            st.caption(f"Détail : {st.session_state.lo_maj_erreur}")
        page_accueil(h)
        return
    {"Accueil": page_accueil, "Recherche de tirages": page_recherche, "Analyser une grille": page_analyse,
     "Rétro-test": page_retro, "Étude des comportements": page_etude, "Repères du jour J": page_jour_j,
     "Générateur de grilles": page_generateur,
     "Mes grilles jouées": page_grilles, "Bilan": lambda h_: B.page_bilan("Loto", "lo"),
     "Statistiques": page_stats, "Quasi-répétitions": page_quasi,
     "Règles et avertissements": page_regles}[page](h)
