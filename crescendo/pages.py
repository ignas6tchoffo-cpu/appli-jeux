"""Pages Streamlit de la rubrique Crescendo (appelée par app.py quand le jeu choisi est Crescendo).

Même organisation que les autres jeux. Chaque critère propose : Indifférent, valeurs choisies, entre deux valeurs,
entre le plus court et le plus long des vrais tirages, autour de la moyenne (intervalle réglable) ou tranche la plus
chargée. Boutons : Ma méthode, Moyenne des tirages, Méthode optimum (base Moyenne ou Indifférent), Tout sur
Indifférent. Rien ici ne change les chances : le seul vrai repère est l'heure (19h, jackpot à 700 000 €).
"""
from __future__ import annotations

import html
import io
from datetime import date, datetime, time, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from keno import bilan as B
from keno import ui as U

from . import config as CF
from . import criteres as K
from . import etude as E
from . import generateur as G
from . import historique as H
from . import suivi as S
from .db import connecter
from .moteur import (Historique, attendus, bons_sur_historique, charger_historique, gain, rendement_theorique,
                     resultat, table_gains)

P = "cr"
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
    "Règles et avertissements": "📘  Règles et avertissements",
}
VIOLET, CORAIL = "#4a148c", "#ff6d00"
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]

CSS_CR = """
<style>
:root { --bleu-nuit:#24093f; --bleu:#5e1fa3; --orange:#ff6d00; --jaune:#ffb300; --gagne:#ff6d00; --gagne-texte:#fff; }
.stApp { background:#f7f3fb; }
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#24093f 0%,#5e1fa3 100%) !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background:rgba(255,255,255,.18) !important; box-shadow:inset 4px 0 0 #ffb300 !important; }
.bandeau { background:linear-gradient(110deg,#24093f 0%,#5e1fa3 60%,#ff6d00 100%) !important; }
.bandeau:after { background:radial-gradient(circle,#ffb300 0%,rgba(255,109,0,.35) 55%,transparent 72%) !important; }
.boule.tiree { background:radial-gradient(circle at 35% 30%,#b388ff 0%,#5e1fa3 55%,#24093f 100%) !important; color:#fff !important; }
.boule.trouve { background:radial-gradient(circle at 35% 30%,#ffcc80 0%,#ff6d00 55%,#bf360c 100%) !important; color:#fff !important; }
.lettre-cr { display:inline-flex; width:36px; height:36px; border-radius:8px; align-items:center; justify-content:center;
  font-weight:800; background:#ffb300; color:#24093f; margin-left:8px; border:2px solid #24093f; }
.lettre-cr.ok { background:#ff6d00; color:#fff; }
.carte { border-top:3px solid #5e1fa3; }
.logo-keno.cr { font-size:1.45rem; white-space:nowrap; }
.logo-keno.cr span { color:#ffb300 !important; }
.stButton > button[kind="primary"], .stFormSubmitButton > button, .stDownloadButton > button {
  background:linear-gradient(90deg,#5e1fa3,#8e24aa) !important; color:#fff !important; border:none !important; }
.stTabs [aria-selected="true"] { background:#5e1fa3 !important; color:#fff !important; }
div[class*="st-key-grille"] button[kind="pillsActive"] {
  background:radial-gradient(circle at 35% 30%,#b388ff 0%,#5e1fa3 55%,#24093f 100%) !important;
  color:#fff !important; border-color:#24093f !important; }
div[class*="st-key-grille"] button[kind="pillsActive"] p { color:#fff !important; }
.alerte-19h { background:#fff3e0; border-left:5px solid #ff6d00; border-radius:10px; padding:.8rem 1rem; margin:.5rem 0; }
</style>
"""


# --- données ------------------------------------------------------------------------------------------------

def cnx():
    return connecter()


def version() -> str:
    with cnx() as c:
        r = c.execute("SELECT COUNT(*), COALESCE(MAX(date_tirage || '-' || heure), ''), "
                      "COALESCE(SUM(r2), 0) FROM cr_tirages").fetchone()
    return f"{r[0]}|{r[1]}|{r[2]}"


@st.cache_resource(show_spinner=False, max_entries=3)
def _hist(v: str) -> Historique:
    with cnx() as c:
        return charger_historique(c)


def hist() -> Historique:
    return _hist(version())


@st.cache_resource(show_spinner=False, max_entries=12)
def _vr(v: str, t: int) -> K.ValeursReelles:
    return K.valeurs_reelles(_hist(v), t)


def vr_de(t: int) -> K.ValeursReelles:
    return _vr(version(), t)


def mise_a_jour_auto():
    """À l'ouverture, puis toutes les 10 minutes le samedi après-midi : rien n'est téléchargé si aucun tirage
    n'est attendu (10 minutes après chaque heure pile, de 13h à 19h)."""
    derniere = st.session_state.get("cr_maj_heure")
    if derniere is not None and datetime.now() - derniere <= timedelta(minutes=10):
        return
    with st.spinner("Vérification des nouveaux tirages Crescendo..."):
        try:
            with cnx() as c:
                rapports = H.mettre_a_jour(c)
        except Exception as err:     # pas de réseau : l'appli reste utilisable avec la base
            rapports = []
            st.session_state.cr_maj_erreur = str(err)
        if rapports:
            st.session_state.cr_maj = rapports
    st.session_state.cr_maj_heure = datetime.now()


# --- affichage commun ---------------------------------------------------------------------------------------------

def boules(numeros, trouves=(), lettre: Optional[str] = None, lettre_ok: bool = False, petite: bool = False) -> str:
    b = U.boules_html(numeros, trouves, petite=petite)
    if lettre:
        b = b[:-6] + f'<span class="lettre-cr{" ok" if lettre_ok else ""}">{html.escape(lettre)}</span></div>'
    return b


def chiffre(titre: str, valeur: str, legende: str = "") -> str:
    return U.carte(titre, f'<div class="chiffre">{html.escape(valeur)}</div>'
                   + (f'<div class="legende">{html.escape(legende)}</div>' if legende else ""))


def jour_fr(d: date) -> str:
    return f"{JOURS[d.weekday()]} {d:%d/%m/%Y}"


def info_historique(h: Historique) -> str:
    if not len(h):
        return "aucun tirage"
    return f"{len(h)} tirages, du {h.dates[0]:%d/%m/%Y} au {h.libelle(len(h) - 1)}"


def etat_jackpot(h: Historique, jour: date) -> Dict[int, int]:
    """Montant du jackpot pour chaque heure du samedi `jour`, d'après les tirages déjà connus ce jour-là."""
    deja = [(int(h.heures[i]), h.jackpot_gagne(i)) for i in range(len(h)) if h.dates[i] == jour]
    deja.sort()
    out = {}
    j = CF.JACKPOT_DEPART
    connus = {hh: g for hh, g in deja}
    for hh in CF.HEURES:
        out[hh] = j
        if hh in connus:
            j = CF.JACKPOT_DEPART if connus[hh] else min(j + CF.JACKPOT_PAS, CF.JACKPOT_MAX)
        else:
            j = min(j + CF.JACKPOT_PAS, CF.JACKPOT_MAX)      # suite possible si personne ne gagne
    return out


def choisir_tirage(cle: str, h: Historique, titre: str = "Tirage visé") -> tuple:
    """Choix du samedi et de l'heure visés. Renvoie (jour, heure, t) avec t = tirages connus avant."""
    pro = CF.prochain_tirage()
    c1, c2 = st.columns([2, 1])
    kj, kh = f"{cle}_jour", f"{cle}_heure"
    if kj in st.session_state:
        jour = c1.date_input(titre, min_value=CF.DEBUT, format="DD/MM/YYYY", key=kj)
    else:
        jour = c1.date_input(titre, pro.date(), min_value=CF.DEBUT, format="DD/MM/YYYY", key=kj)
    if jour.weekday() != 5:
        jour = CF.samedi_suivant(jour)
        c1.caption(f"Le Crescendo se joue le samedi : tirage visé le {jour_fr(jour)}.")
    heures = list(CF.HEURES)
    defaut = heures.index(pro.hour) if jour == pro.date() and pro.hour in heures else len(heures) - 1
    if kh in st.session_state:
        heure = c2.selectbox("Heure", heures, format_func=lambda x: f"{x}h", key=kh)
    else:
        heure = c2.selectbox("Heure", heures, index=defaut, format_func=lambda x: f"{x}h", key=kh)
    t = h.indice_avant(jour, heure)
    return jour, heure, t


# --- éditeur de réglages ------------------------------------------------------------------------------------------

def _k(p: str, *parts) -> str:
    return "_".join([p, *[str(x) for x in parts]])


def charger_reglages(p: str, reg: K.Reglages, vr: Optional[K.ValeursReelles] = None):
    """Recopie un réglage dans les widgets (à appeler dans un on_click, avant l'affichage des widgets)."""
    for m in K.MESURES:
        ch = reg.choix(m.cle)
        st.session_state[_k(p, m.cle, "mode")] = ch.mode
        st.session_state[_k(p, m.cle, "pct")] = int(ch.pct or (50 if ch.mode == "tranche" else 80))
        if ch.mode == "plage":
            if ch.lo is not None:
                st.session_state[_k(p, m.cle, "lo")] = float(ch.lo)
            if ch.hi is not None:
                st.session_state[_k(p, m.cle, "hi")] = float(ch.hi)
        if ch.mode == "valeurs":
            st.session_state[_k(p, m.cle, "val")] = list(ch.valeurs)
        st.session_state[_k(p, m.cle, "vide")] = bool(ch.vide_ok)
    for mo in K.MOTIFS:
        cm = reg.motif(mo.cle)
        st.session_state[_k(p, "mo", mo.cle)] = cm.choix
        st.session_state[_k(p, "mo", mo.cle, "mode")] = cm.delai.mode if cm.delai.mode != "indifferent" else "tranche"
        st.session_state[_k(p, "mo", mo.cle, "pct")] = int(cm.delai.pct or 50)
    st.session_state[_k(p, "nom")] = reg.nom


def preset_boutons(p: str, vr: K.ValeursReelles, avec_titre: bool = True):
    if avec_titre:
        st.markdown("##### Réglages tout prêts")
    cols = st.columns(5)
    st.session_state.setdefault(_k(p, "base"), "moyenne")
    noms = list(K.PRESETS)
    for col, nom in zip(cols, noms):
        col.button(nom, key=_k(p, "preset", nom), width="stretch",
                   on_click=lambda n=nom: charger_reglages(p, K.PRESETS[n](), vr))
    st.caption("Ma méthode : grille déjà sortie à 9 ou 10 rejetée et bons numéros passés dans la zone des vrais "
               "tirages. Moyenne des tirages : chaque critère dans la zone où tombent 80 % des vrais tirages. "
               "Méthode optimum : rejet 9, délais des groupes sur la tranche la plus chargée, limites par mois, "
               "formes extrêmes éliminées ; base Moyenne (plus serrée) ou Indifférent (seulement ces critères).")


def _valeurs_possibles(m: K.Mesure, vr: K.ValeursReelles) -> List[int]:
    bornes = {"pairs": (0, 10), "bas": (0, 10), "diz": (4, 10), "consec": (0, 9), "suite": (1, 10), "blocs2": (0, 5),
              "blocs3": (0, 3), "mult5": (0, 5), "fin3": (0, 5), "finrep": (0, 5), "max": (4, 10), "m6": (0, 31),
              "m7": (0, 31)}
    if m.cle in bornes:
        a, b = bornes[m.cle]
        return list(range(a, b + 1))
    v = [x for x in vr.valeurs.get(m.cle, []) if x == x]
    if not v:
        return []
    return list(range(int(min(v)), int(max(v)) + 1))


def ligne_mesure(p: str, m: K.Mesure, vr: K.ValeursReelles) -> K.Choix:
    modes = list(K.MODES)
    if not m.entier or m.cle == "somme":
        modes = [x for x in modes if x != "valeurs"]
    km = _k(p, m.cle, "mode")
    if st.session_state.get(km) not in modes:
        st.session_state[km] = "indifferent"
    z = K.zone(vr, m.cle)
    c1, c2 = st.columns([2, 3])
    mode = c1.selectbox(m.libelle, modes, format_func=K.MODES.get, key=km)
    ch = K.Choix(mode)
    with c2:
        if mode == "valeurs":
            opts = _valeurs_possibles(m, vr)
            kv = _k(p, m.cle, "val")
            if kv not in st.session_state and z:
                st.session_state[kv] = [v for v in opts if z.p10 <= v <= z.p90]
            st.session_state[kv] = [v for v in st.session_state.get(kv, []) if v in opts]
            ch.valeurs = st.multiselect("Valeurs gardées", opts, key=kv)
        elif mode == "plage":
            a, b = st.columns(2)
            kl, kh = _k(p, m.cle, "lo"), _k(p, m.cle, "hi")
            if kl not in st.session_state:
                st.session_state[kl] = float(z.p10) if z else 0.0
            if kh not in st.session_state:
                st.session_state[kh] = float(z.p90) if z else 0.0
            pas = 1.0 if m.entier else 0.1
            ch.lo = a.number_input("Au moins", step=pas, key=kl)
            ch.hi = b.number_input("Au plus", step=pas, key=kh)
        elif mode in ("moyenne", "tranche"):
            kp = _k(p, m.cle, "pct")
            st.session_state.setdefault(kp, 80 if mode == "moyenne" else 50)
            ch.pct = float(st.slider("Part des vrais tirages gardée (%)", 30, 100, step=5, key=kp))
        if m.cle in ("d9", "d8", "d7", "d6", "g5") and mode != "indifferent":
            kd = _k(p, m.cle, "vide")
            st.session_state.setdefault(kd, True)
            ch.vide_ok = st.checkbox("Garder aussi les grilles qui ne l'ont jamais eu", key=kd)
    info = z.texte(m.unite) if z else "pas assez de vrais tirages"
    garde = f" → garde : {K.texte_choix(ch, vr, m.cle)}" if mode != "indifferent" else ""
    st.caption(f"{m.aide} Vrais tirages : {info}.{garde} {K.AIDES_MODES[mode]}".strip())
    return ch


def ligne_motif(p: str, mo: K.Motif, vr: K.ValeursReelles) -> K.ChoixMotif:
    kc = _k(p, "mo", mo.cle)
    st.session_state.setdefault(kc, "indifferent")
    c1, c2 = st.columns([2, 3])
    choix = c1.selectbox(mo.libelle, list(K.CHOIX_MOTIF), format_func=K.CHOIX_MOTIF.get, key=kc)
    cm = K.ChoixMotif(choix)
    ec = np.array(K.ecarts_motif(vr, mo.cle), dtype=float)
    att = K.attente_motif(vr, mo.cle)
    nb = len(vr.motifs_idx.get(mo.cle, []))
    if choix == "delai":
        with c2:
            modes = [x for x in K.MODES if x not in ("indifferent", "valeurs")]
            kd = _k(p, "mo", mo.cle, "mode")
            if st.session_state.get(kd) not in modes:
                st.session_state[kd] = "tranche"
            mode = st.selectbox("Délai (en tirages) depuis le dernier vrai tirage qui l'avait", modes,
                                format_func=K.MODES.get, key=kd)
            d = K.Choix(mode)
            if mode in ("moyenne", "tranche"):
                kp = _k(p, "mo", mo.cle, "pct")
                st.session_state.setdefault(kp, 50)
                d.pct = float(st.slider("Part des écarts gardée (%)", 30, 100, step=5, key=kp))
            elif mode == "plage":
                a, b = st.columns(2)
                d.lo = a.number_input("Au moins (tirages)", 0, 1000, int(np.percentile(ec, 25)) if len(ec) else 0,
                                      key=_k(p, "mo", mo.cle, "lo"))
                d.hi = b.number_input("Au plus (tirages)", 0, 1000, int(np.percentile(ec, 75)) if len(ec) else 0,
                                      key=_k(p, "mo", mo.cle, "hi"))
            cm.delai = d
    if len(ec):
        txt = (f"{nb} vrais tirages l'ont eu, un tous les {np.mean(ec):.1f} tirages en moyenne (de {int(ec.min())} à "
               f"{int(ec.max())}). Dernier il y a {att} tirage(s).").replace(".", ",", 1)
        if choix == "delai" and att is not None:
            p_ = K.plage(cm.delai, vr, mo.cle, ec)
            if p_:
                dans = p_[0] <= att <= p_[1]
                txt += (f" Délai gardé : {K.fmt(p_[0], True)} à {K.fmt(p_[1], True)} tirages → pour ce tirage, les grilles "
                        f"qui ont ce motif sont {'GARDÉES' if dans else 'ÉLIMINÉES'}.")
    else:
        txt = f"{nb} vrai(s) tirage(s) l'ont eu : pas assez pour un délai."
    st.caption((mo.aide + " " if mo.aide else "") + txt)
    return cm


def editeur(p: str, vr: K.ValeursReelles, ouvert: bool = False) -> K.Reglages:
    """Tous les critères, rangés par famille. Renvoie le réglage choisi."""
    reg = K.Reglages(st.session_state.get(_k(p, "nom"), "Personnalisé"))
    for fam, titre in K.FAMILLES.items():
        mes = [m for m in K.MESURES if m.famille == fam]
        actifs = sum(1 for m in mes if st.session_state.get(_k(p, m.cle, "mode"), "indifferent") != "indifferent")
        with st.expander(f"{titre} ({actifs} actif{'s' if actifs > 1 else ''} sur {len(mes)})", expanded=ouvert):
            for m in mes:
                reg.mesures[m.cle] = ligne_mesure(p, m, vr)
    actifs = sum(1 for mo in K.MOTIFS if st.session_state.get(_k(p, "mo", mo.cle), "indifferent") != "indifferent")
    with st.expander(f"Motifs : 9 ou 8 numéros d'un tirage passé, suites, multiples de 5... ({actifs} actif"
                     f"{'s' if actifs > 1 else ''})", expanded=ouvert):
        st.caption("Pour chaque motif : Indifférent, Éliminer, Imposer, ou Garder avec délai (les grilles qui ont le motif "
                   "sont gardées seulement si le nombre de tirages depuis sa dernière sortie est dans la zone choisie).")
        for mo in K.MOTIFS:
            reg.motifs[mo.cle] = ligne_motif(p, mo, vr)
    return reg


def nom_reglage(reg: K.Reglages) -> str:
    base = st.session_state.get(_k(P, "gen", "nom")) or reg.nom
    return base


# --- pages ------------------------------------------------------------------------------------------------------

def page_accueil(h: Historique):
    U.bandeau("Crescendo", "10 numéros sur 25, 7 tirages chaque samedi de 13h à 19h. Un jeu de hasard : l'appli t'aide "
                           "à choisir et à suivre, sans promettre de gain.")
    pro = CF.prochain_tirage()
    jp = etat_jackpot(h, pro.date())
    c1, c2, c3 = st.columns(3)
    with c1:
        U.afficher(chiffre("Prochain tirage", f"{jour_fr(pro.date())} {pro.hour}h",
                           f"jackpot prévu : {CF.euros(jp[pro.hour], 0)}"))
    with c2:
        U.afficher(chiffre("Tirages en base", str(len(h)), info_historique(h)))
    with c3:
        j19 = jp[19]
        U.afficher(chiffre("Jackpot attendu à 19h", CF.euros(j19, 0), "si personne ne le gagne avant"))
    U.afficher('<div class="alerte-19h"><b>Le seul vrai repère du Crescendo : l\'heure.</b> De 13h à 18h, le jeu rend '
               'environ 0,50 € pour 1 €. À 19h, quand personne n\'a gagné le jackpot, il est partagé entre les autres '
               'gagnants : le tirage de 19h a rendu en moyenne 0,96 €, et environ 1,09 € quand le jackpot était à '
               '700 000 €. Ce n\'est pas un gain garanti : une grille perd environ 3 fois sur 4.</div>')
    if len(h):
        der = h.dates[-1]
        st.markdown(f"##### Tirages du {jour_fr(der)}")
        for i in [i for i in range(len(h)) if h.dates[i] == der][::-1]:
            etat = (f"jackpot {CF.euros(float(h.jackpot[i]), 0)} gagné par {int(h.gagnants[i, 0])} grille(s)"
                    if h.jackpot_gagne(i) else f"jackpot {CF.euros(float(h.jackpot[i]), 0)} non gagné"
                    + (" : partagé entre les gagnants" if int(h.heures[i]) == 19 else ""))
            U.afficher(f"<b>{int(h.heures[i])}h</b> · {etat}" + boules(h.nums[i].tolist(), lettre=h.lettres[i]))
    with st.expander("Mise à jour, import d'un fichier, saisie d'un tirage"):
        if st.button("Mettre à jour maintenant", type="primary"):
            with st.spinner("Téléchargement de l'historique FDJ..."):
                with cnx() as c:
                    r = H.mettre_a_jour(c, forcer=True)
            for x in r:
                (st.error if x.statut == "erreur" else st.success)(x.resume())
        for x in st.session_state.get("cr_maj", []) or []:
            st.caption(x.resume())
        if st.session_state.get("cr_maj_erreur"):
            st.caption(f"Dernière erreur : {st.session_state.cr_maj_erreur}")
        f = st.file_uploader("Importer le fichier FDJ (zip ou csv)", type=["zip", "csv"], key="cr_up")
        if f is not None and st.button("Importer ce fichier"):
            with cnx() as c:
                r = H.importer_contenu(c, f.getvalue(), f"fichier {f.name}")
            (st.error if r.statut == "erreur" else st.success)(r.resume())
        st.markdown("**Saisir un tirage à la main** (si la FDJ tarde ; les lots fixes seront utilisés)")
        c1, c2, c3 = st.columns(3)
        j = c1.date_input("Samedi", CF.samedi_suivant(date.today()) if date.today().weekday() == 5 else
                          date.today() - timedelta(days=(date.today().weekday() - 5) % 7), format="DD/MM/YYYY",
                          key="cr_sai_j")
        hh = c2.selectbox("Heure", CF.HEURES, format_func=lambda x: f"{x}h", key="cr_sai_h")
        le = c3.selectbox("Lettre", CF.LETTRES, key="cr_sai_l")
        nums = U.choisir_numeros("cr_sai", "Les 10 numéros tirés", maxi=10, mini=10, options=range(1, 26), hasard=False)
        if st.button("Enregistrer ce tirage", disabled=len(nums) != 10):
            with cnx() as c:
                r = H.saisir_tirage(c, j, hh, nums, le)
            (st.error if r.statut == "erreur" else st.success)(r.resume())
        with cnx() as c:
            jr = H.journal(c, 10)
        if jr:
            st.dataframe(pd.DataFrame([{"Quand": r["lance_le"], "Source": r["source"], "Ajoutés": r["nb_ajoutes"],
                                        "Statut": r["statut"]} for r in jr]), hide_index=True, width="stretch")


def page_recherche(h: Historique):
    U.bandeau("Recherche de tirages", "Retrouve les tirages qui contiennent tes numéros, par date, heure ou lettre.")
    nums = U.choisir_numeros("cr_rech", "Numéros recherchés (facultatif)", maxi=10, options=range(1, 26))
    c1, c2, c3, c4 = st.columns(4)
    mini = c1.number_input("Au moins ... de ces numéros", 0, max(len(nums), 0), len(nums), key="cr_rech_min")
    hs = c2.multiselect("Heures", CF.HEURES, format_func=lambda x: f"{x}h", key="cr_rech_h")
    ls = c3.multiselect("Lettres", CF.LETTRES, key="cr_rech_l")
    tri = c4.selectbox("Trier par", ["Plus récents", "Plus anciens", "Plus de numéros trouvés"], key="cr_rech_tri")
    du, au = st.columns(2)
    d1 = du.date_input("Du", h.dates[0], h.dates[0], h.dates[-1], format="DD/MM/YYYY", key="cr_rech_du")
    d2 = au.date_input("Au", h.dates[-1], h.dates[0], h.dates[-1], format="DD/MM/YYYY", key="cr_rech_au")
    bons = bons_sur_historique(h, nums) if nums else np.zeros(len(h), int)
    idx = [i for i in range(len(h)) if d1 <= h.dates[i] <= d2 and (not hs or int(h.heures[i]) in hs)
           and (not ls or h.lettres[i] in ls) and (not nums or bons[i] >= mini)]
    if tri == "Plus récents":
        idx = idx[::-1]
    elif tri == "Plus de numéros trouvés":
        idx = sorted(idx, key=lambda i: (-bons[i], -i))
    st.markdown(f"**{len(idx)} tirage(s)**")
    for i in idx[:200]:
        tr = sorted(set(nums) & set(h.nums[i].tolist()))
        U.afficher(f"<b>{h.libelle(i)}</b>" + (f" · {len(tr)} trouvé(s)" if nums else "")
                   + (" · jackpot gagné" if h.jackpot_gagne(i) else "")
                   + boules(h.nums[i].tolist(), tr, h.lettres[i], petite=True))
    if len(idx) > 200:
        st.caption("Seuls les 200 premiers sont affichés.")


def tableau_controle(lignes: List[dict]):
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch",
                 column_config={"": st.column_config.TextColumn(width=30)}, height=35 * (len(lignes) + 1) + 3)


def page_analyse(h: Historique):
    U.bandeau("Analyser une grille", "Ce que ta grille aurait donné sur tous les tirages passés, et comment elle se place "
                                     "par rapport aux vrais tirages, critère par critère.")
    nums = U.choisir_numeros("cr_an", "Ta grille (10 numéros)", maxi=10, mini=10, options=range(1, 26))
    jour, heure, t = choisir_tirage("cr_an", h)
    c1, c2 = st.columns(2)
    lettre = c1.selectbox("Ta lettre (si tu la connais)", ["Inconnue"] + list(CF.LETTRES), key="cr_an_l")
    lettre = None if lettre == "Inconnue" else lettre
    if len(nums) != 10:
        st.info("Choisis 10 numéros.")
        return
    vr = vr_de(t)
    st.markdown(f"Tirage visé : **{jour_fr(jour)} {heure}h** · {t} tirages connus avant.")
    b = bons_sur_historique(h, nums, t)
    att = attendus(t)
    mx = int(b.max()) if t else 0
    cols = st.columns(4)
    with cols[0]:
        U.afficher(chiffre("Meilleur score passé", f"{mx} / 10",
                           f"{int((b == mx).sum())} fois" if t else ""))
    with cols[1]:
        U.afficher(chiffre("Tirages à 7 bons ou plus", str(int((b >= 7).sum())),
                           f"grille au hasard : {sum(att[k] for k in range(7, 11)):.1f}".replace(".", ",")))
    with cols[2]:
        g_tot = sum(gain(h, i, int(b[i]), lettre) for i in range(t))
        U.afficher(chiffre("Gains sur tout l'historique", CF.euros(g_tot), f"pour {t} € misés (1 € par tirage)"))
    with cols[3]:
        ex = h.indice(jour, heure)
        if ex is not None:
            r = resultat(h, ex, nums, lettre)
            U.afficher(chiffre("Résultat de ce tirage", f"{r.bons} bons", CF.euros(r.gain)))
        else:
            U.afficher(chiffre("Bons numéros moyens", f"{b.mean():.2f}".replace(".", ","), "grille au hasard : 4,00"))
    tabs = st.tabs(["Critères", "Bons numéros passés", "Délais", "Gains par heure"])
    with tabs[0]:
        preset_boutons(_k(P, "an"), vr)
        st.caption("Choisis un réglage pour voir si ta grille le respecte. Sans réglage, le tableau montre seulement où se "
                   "place ta grille.")
        with st.expander("Modifier les critères"):
            reg = editeur(_k(P, "an"), vr)
        st.markdown(f"**Réglage : {reg.nom}**")
        lignes = G.controler(h, t, nums, reg, vr)
        ok_tot = all(l[""] != "⛔" for l in lignes)
        (st.success if ok_tot else st.warning)(
            "Ta grille respecte tous les critères actifs." if ok_tot else
            "Ta grille ne respecte pas au moins un critère actif (⛔). Cela ne change pas ses chances.")
        tableau_controle(lignes)
    with tabs[1]:
        st.dataframe(pd.DataFrame([{"Bons numéros": k, "Tirages (ta grille)": int((b == k).sum()),
                                    "Grille au hasard (moyenne)": round(att[k], 1)} for k in range(10, -1, -1)]),
                     hide_index=True, width="stretch")
        hauts = [i for i in range(t) if b[i] >= 7][::-1]
        with st.expander(f"Les {len(hauts)} tirages où elle aurait eu 7 bons ou plus", expanded=bool(hauts)):
            for i in hauts[:100]:
                tr = sorted(set(nums) & set(h.nums[i].tolist()))
                U.afficher(f"<b>{h.libelle(i)}</b> · {len(tr)} bons · {CF.euros(gain(h, i, len(tr), lettre))}"
                           + boules(h.nums[i].tolist(), tr, h.lettres[i], lettre == h.lettres[i], petite=True))
    with tabs[2]:
        lignes = []
        for k in (9, 8, 7, 6):
            idx = [i for i in range(t) if b[i] >= k]
            ec = [y - x for x, y in zip(idx, idx[1:])]
            z = K.zone(vr, f"d{k}")
            lignes.append({"Niveau": f"{k} bons ou plus", "Fois": len(idx),
                           "Tirages depuis la dernière fois": str(t - idx[-1]) if idx else "jamais",
                           "Écart moyen entre deux fois": round(float(np.mean(ec)), 1) if ec else None,
                           "Plus court": min(ec) if ec else None, "Plus long": max(ec) if ec else None,
                           "Vrais tirages (délai depuis leur dernière fois)": z.texte("tirages") if z else "–"})
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
        F = K.mesurer(np.array([nums]), h, t)
        st.dataframe(pd.DataFrame([{"Groupes": f"de {k}", "Délai moyen de ta grille (tirages)": K.fmt(F[f"g{k}"][0]),
                                    "Vrais tirages": (K.zone(vr, f"g{k}").texte("tirages") if K.zone(vr, f"g{k}") else "–")}
                                   for k in (3, 4, 5)]), hide_index=True, width="stretch")
    with tabs[3]:
        lignes = []
        for hh in CF.HEURES:
            idx = [i for i in range(t) if int(h.heures[i]) == hh]
            if not idx:
                continue
            g = sum(gain(h, i, int(b[i]), lettre) for i in idx)
            lignes.append({"Heure": f"{hh}h", "Tirages": len(idx), "Misé": CF.euros(len(idx)), "Gagné": CF.euros(g),
                           "Part récupérée": f"{g / len(idx):.0%}"})
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
        st.caption("Gains réellement versés par la FDJ ce jour-là (lettre au hasard si tu ne l'as pas indiquée : "
                   "1 chance sur 6 d'avoir la bonne).")


def page_retro(h: Historique):
    U.bandeau("Rétro-test", "Chaque réglage est appliqué aux tirages passés avec les seuls tirages d'avant, puis on compte "
                            "les vrais gains. Le hasard sert de référence.")
    c1, c2, c3 = st.columns(3)
    nb = c1.slider("Derniers tirages testés", 30, max(30, len(h) - K.MIN_TIRAGES - 20), min(150, len(h) - 60), step=10,
                   key="cr_rt_nb")
    gr = c2.select_slider("Grilles au hasard par tirage", [1000, 2000, 3000, 5000], 2000, key="cr_rt_g")
    hh = c3.selectbox("Tirages", ["Toutes les heures", "Seulement 19h"], key="cr_rt_h")
    choix = st.multiselect("Réglages à comparer au hasard", list(K.PRESETS)[:-1] + ["Mon réglage du générateur"],
                           default=list(K.PRESETS)[:-1], key="cr_rt_sel")
    if st.button("Lancer le rétro-test", type="primary"):
        regs = []
        for c in choix:
            if c == "Mon réglage du générateur":
                r = st.session_state.get("cr_gen_dernier")
                if r:
                    r = K.Reglages.depuis_json(r)
                    r.nom = "Mon réglage du générateur"
                    regs.append(r)
            else:
                r = K.PRESETS[c]()
                r.nom = c
                regs.append(r)
        barre = st.progress(0.0, "Calcul en cours...")
        res = G.retro_test(h, regs, nb, gr, 19 if hh == "Seulement 19h" else None,
                           progression=lambda x: barre.progress(x, f"Calcul en cours... {x:.0%}"))
        barre.empty()
        st.session_state.cr_rt_res = res
    res = st.session_state.get("cr_rt_res")
    if res:
        st.dataframe(pd.DataFrame([{"Réglage": r.nom, "Tirages": r.tirages, "Grilles gardées": f"{r.part:.1%}".replace(".", ","),
                                    "Bons numéros moyens": round(r.bons, 3), "7 bons ou plus": f"{r.sept:.2%}".replace(".", ","),
                                    "Rendement pour 1 €": f"{r.rendement:.3f} ± {r.marge:.3f}".replace(".", ","),
                                    "Rendement à 19h": f"{r.rendement_19h:.3f}".replace(".", ",") if r.rendement_19h else "–"}
                                   for r in res]), hide_index=True, width="stretch")
        st.caption("Lecture : un réglage ne fait mieux que le hasard que si son rendement dépasse celui du hasard de plus "
                   "que la marge d'erreur (±). Jusqu'ici, aucun ne le fait : tous les tirages se valent. Le rendement "
                   "dépend surtout de l'heure (19h).")


def page_etude(h: Historique):
    U.bandeau("Étude des comportements", "Tout l'historique comparé au hasard : fréquences, reprises, numéros qui se "
                                         "suivent, multiples de 5, finales, heures et lettres.")
    vr = vr_de(len(h))
    tabs = st.tabs(["Résumé", "Heures et jackpot", "Reprises 9/8/7", "Formes", "Motifs et délais", "Fréquences",
                    "Lettres", "Tirages très proches"])
    with tabs[0]:
        k = E.khi2_frequences(h)
        st.markdown(f"""
- **Numéros** : chaque numéro sort 4 fois sur 10. Les écarts entre numéros sont normaux pour le hasard (test des
  fréquences : {k['p']:.0%} de chances d'avoir des écarts au moins aussi grands par pur hasard).
- **Formes** (pairs, petits numéros, somme, suites, multiples de 5, finales) : identiques au hasard.
- **Reprises** : un tirage reprend presque toujours 7 numéros d'un tirage passé, assez souvent 8, rarement 9.
  C'est mécanique avec 10 numéros sur 25, et de plus en plus fréquent à mesure que l'historique grossit.
- **Rétro-test** : aucun réglage ne rend plus que le hasard (voir l'onglet Rétro-test).
- **Le seul vrai repère : l'heure.** À 19h, quand le jackpot n'est pas gagné, il est partagé entre les autres
  gagnants : ce tirage rend presque deux fois plus que les autres (onglet Heures et jackpot).""")
    with tabs[1]:
        st.dataframe(pd.DataFrame(E.par_heure(h)), hide_index=True, width="stretch")
        st.markdown("**Tirage de 19h selon le jackpot à 19h** (connu dès le résultat de 18h)")
        st.dataframe(pd.DataFrame(E.dix_neuf_heures(h)), hide_index=True, width="stretch")
        st.caption("Rendement = ce que rend en moyenne 1 € joué, avec les montants versés ce jour-là. Moyennes sur peu de "
                   "samedis : à prendre comme un ordre de grandeur.")
        with st.expander("Tous les jackpots gagnés"):
            st.dataframe(pd.DataFrame(E.jackpots(h)), hide_index=True, width="stretch")
    with tabs[2]:
        st.dataframe(pd.DataFrame(E.reprises(h, vr)), hide_index=True, width="stretch")
        st.caption("« Reprend 9 numéros » : le tirage partage 9 numéros avec au moins un tirage d'avant. Les écarts sont "
                   "comptés en tirages (7 par samedi).")
        st.markdown("**Numéros repris du tirage précédent**")
        st.dataframe(pd.DataFrame(E.communs_precedent(h)), hide_index=True, width="stretch")
    with tabs[3]:
        comp = E.comparer_mesures(h)
        nom = st.selectbox("Mesure", list(comp), key="cr_et_mes")
        df = pd.DataFrame(comp[nom])
        st.dataframe(df, hide_index=True, width="stretch")
        st.bar_chart(df.set_index("Valeur")[["Vrais tirages", "Hasard"]], color=[VIOLET, CORAIL])
    with tabs[4]:
        st.dataframe(pd.DataFrame(E.motifs_vs_hasard(h, vr)), hide_index=True, width="stretch")
        st.caption("Écart = nombre de tirages entre deux tirages qui ont le motif. « Hasard » = ce qu'on attendrait avec "
                   "des tirages au hasard. Les petites différences sont normales sur ~400 tirages.")
    with tabs[5]:
        df = pd.DataFrame(E.frequences(h))
        st.dataframe(df, hide_index=True, width="stretch")
        st.bar_chart(df.set_index("Numéro")[["Sorties"]], color=VIOLET)
    with tabs[6]:
        st.dataframe(pd.DataFrame(E.lettres(h)), hide_index=True, width="stretch")
    with tabs[7]:
        p = E.proches(h, 9)
        st.markdown(f"**{len(p)} couples de tirages à 9 numéros communs** (aucune combinaison n'est sortie deux fois).")
        st.dataframe(pd.DataFrame(p), hide_index=True, width="stretch")


def page_jour_j(h: Historique):
    U.bandeau("Repères du jour J", "Pour le tirage visé : le jackpot, la valeur du tirage de 19h et la zone de chaque "
                                   "critère, prêts à envoyer au générateur.")
    jour, heure, t = choisir_tirage("cr_jj", h)
    vr = vr_de(t)
    jp = etat_jackpot(h, jour)
    st.markdown(f"#### {jour_fr(jour)} à {heure}h · jackpot : {CF.euros(jp[heure], 0)}")
    tab19 = E.dix_neuf_heures(h)
    if heure == 19:
        ligne = next((x for x in tab19 if x["Jackpot à 19h"] == CF.euros(jp[19], 0)), None)
        if ligne:
            U.afficher(f'<div class="alerte-19h">Avec un jackpot de <b>{ligne["Jackpot à 19h"]}</b> à 19h, ce tirage a '
                       f'rendu en moyenne <b>{str(ligne["Rendement moyen pour 1 €"]).replace(".", ",")} €</b> pour 1 € '
                       f'({ligne["Samedis"]} samedis). Les autres heures rendent environ 0,50 €.</div>')
    else:
        U.afficher('<div class="alerte-19h">De 13h à 18h, le jeu rend environ 0,50 € pour 1 €. Le tirage de 19h rend en '
                   'moyenne presque deux fois plus, surtout quand le jackpot atteint 700 000 €.</div>')
    st.dataframe(pd.DataFrame([{"Heure": f"{hh}h", "Jackpot": CF.euros(j, 0),
                                "Tirage connu": "oui" if h.indice(jour, hh) is not None else "non"}
                               for hh, j in jp.items()]), hide_index=True, width="stretch")
    st.markdown("##### Zones des critères pour ce tirage")
    lignes = []
    regs = {n: f() for n, f in K.PRESETS.items() if n != "Tout sur Indifférent"}
    for m in K.MESURES:
        z = K.zone(vr, m.cle)
        l = {"Critère": m.libelle, "Vrais tirages": z.texte(m.unite) if z else "–"}
        for n, r in regs.items():
            ch = r.choix(m.cle)
            l[n] = K.texte_choix(ch, vr, m.cle) if ch.actif() else "·"
        lignes.append(l)
    for mo in K.MOTIFS:
        ec = K.ecarts_motif(vr, mo.cle)
        att = K.attente_motif(vr, mo.cle)
        l = {"Critère": mo.libelle, "Vrais tirages": (f"un tous les {np.mean(ec):.1f} tirages, dernier il y a {att}"
                                                      if ec else "–").replace(".", ",")}
        for n, r in regs.items():
            cm = r.motif(mo.cle)
            l[n] = K.CHOIX_MOTIF[cm.choix] if cm.choix != "indifferent" else "·"
        lignes.append(l)
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch", height=35 * (len(lignes) + 1) + 3)
    st.markdown("##### Envoyer au générateur")
    def envoyer(n_: str):
        charger_reglages(_k(P, "gen"), K.PRESETS[n_](), vr)
        st.session_state["cr_gen_jour"] = jour
        st.session_state["cr_gen_heure"] = heure
        st.session_state["cr_page"] = "Générateur de grilles"

    cols = st.columns(len(K.PRESETS))
    for col, n in zip(cols, K.PRESETS):
        col.button(f"Envoyer : {n}", key=f"cr_jj_env_{n}", width="stretch", on_click=envoyer, args=(n,))
    st.markdown("##### Grilles restantes pour chaque réglage")
    if st.button("Estimer pour chaque réglage (rapide)", key="cr_jj_est"):
        st.dataframe(pd.DataFrame([{"Réglage": n, "Grilles restantes (estimation)": f"{G.estimer(h, t, r, vr).restantes:,}"
                                    .replace(",", " "), "Sur": "3 268 760"} for n, r in regs.items()]),
                     hide_index=True, width="stretch")


def page_generateur(h: Historique):
    U.bandeau("Générateur de grilles", "Choisis un réglage tout prêt ou règle chaque critère. Les grilles proposées "
                                       "ressemblent aux vrais tirages, sans avoir plus de chances.")
    p = _k(P, "gen")
    if "cr_gen_jour" in st.session_state:
        st.session_state["cr_gen_t_jour"] = st.session_state.pop("cr_gen_jour")
        st.session_state["cr_gen_t_heure"] = st.session_state.pop("cr_gen_heure")
    jour, heure, t = choisir_tirage("cr_gen_t", h)
    vr = vr_de(t)
    preset_boutons(p, vr)
    reg = editeur(p, vr)
    with st.expander("Numéros imposés ou exclus"):
        reg.imposes = U.choisir_numeros("cr_gen_imp", "Numéros imposés", maxi=9, options=range(1, 26), hasard=False)
        reg.exclus = U.choisir_numeros("cr_gen_exc", "Numéros exclus", maxi=15, options=range(1, 26), hasard=False)
        if set(reg.imposes) & set(reg.exclus):
            st.error("Un numéro ne peut pas être à la fois imposé et exclu.")
    actifs = reg.actifs()
    st.markdown(f"**Réglage : {reg.nom}** · {len(actifs)} critère(s) actif(s)"
                + (" : " + ", ".join(actifs[:8]) + (" ..." if len(actifs) > 8 else "") if actifs else ""))
    c1, c2, c3 = st.columns(3)
    nb = c1.number_input("Nombre de grilles", 1, 20, 1, key="cr_gen_nb")
    if c2.button("Générer", type="primary", width="stretch"):
        with st.spinner("Recherche de grilles..."):
            res = G.generer(h, t, reg, int(nb), vr=vr)
        st.session_state.cr_gen_res = res
        st.session_state.cr_gen_dernier = reg.vers_json()
        st.session_state.cr_gen_reg_nom = reg.nom
    if c3.button("Compter exactement les grilles restantes", width="stretch"):
        barre = st.progress(0.0, "Comptage sur 3 268 760 grilles (1 à 2 minutes)...")
        cpt = G.compter(h, t, reg, vr, progression=lambda x: barre.progress(x, f"Comptage... {x:.0%}"))
        barre.empty()
        st.session_state.cr_gen_cpt = (reg.nom, cpt.restantes)
    if st.session_state.get("cr_gen_cpt"):
        n, r = st.session_state.cr_gen_cpt
        st.info(f"{n} : **{r:,}** grilles restantes sur 3 268 760".replace(",", " ")
                + f" ({r / CF.NB_COMBINAISONS:.1%}).".replace(".", ",", 1))
    res = st.session_state.get("cr_gen_res")
    if res:
        if res.message:
            st.warning(res.message)
        st.caption(f"{res.part:.1%}".replace(".", ",") + " des grilles au hasard respectent ce réglage "
                   + f"({res.essais:,} essais).".replace(",", " "))
        for k, g in enumerate(res.grilles):
            st.markdown(f"**Grille {k + 1}**")
            U.afficher(boules(g))
            with st.expander("Contrôle critère par critère"):
                tableau_controle(G.controler(h, t, g, reg, vr))
        st.markdown("##### Enregistrer dans Mes grilles jouées")
        c1, c2, c3 = st.columns(3)
        heures = c1.multiselect("Heures jouées", CF.HEURES, [heure], format_func=lambda x: f"{x}h", key="cr_gen_hs")
        sam = c2.selectbox("Samedis", [1, 2, 3], key="cr_gen_sam")
        c3.metric("Prix", CF.euros(S.mise(heures, sam, len(res.grilles))))
        if st.button("Enregistrer ces grilles", disabled=not heures or not res.grilles):
            with cnx() as c:
                for g in res.grilles:
                    S.ajouter(c, jour, heures, g, sam, origine="generateur",
                              note=B.note_generateur(st.session_state.get("cr_gen_reg_nom", reg.nom)))
            st.success(f"{len(res.grilles)} grille(s) enregistrée(s).")


def page_grilles(h: Historique):
    U.bandeau("Mes grilles jouées", "Tes prises de jeu et leurs résultats tirage par tirage, avec les gains réels.")
    with st.expander("Ajouter une grille jouée", expanded=False):
        nums = U.choisir_numeros("cr_gj", "Les 10 numéros joués", maxi=10, mini=10, options=range(1, 26))
        c1, c2, c3, c4 = st.columns(4)
        sam_def = date.today() if date.today().weekday() == 5 else CF.samedi_suivant()
        j = c1.date_input("Samedi joué (le premier)", sam_def, format="DD/MM/YYYY", key="cr_gj_j")
        journee = c2.checkbox("Journée (13h à 19h)", key="cr_gj_journee")
        heures = list(CF.HEURES) if journee else c2.multiselect("Heures", CF.HEURES, [19], format_func=lambda x: f"{x}h",
                                                                 key="cr_gj_hs")
        sam = c3.selectbox("Samedis consécutifs", [1, 2, 3], key="cr_gj_sam")
        le = c4.selectbox("Lettre du reçu", ["Inconnue"] + list(CF.LETTRES), key="cr_gj_l")
        st.caption(f"Prix : {CF.euros(S.mise(heures, sam))}")
        if st.button("Enregistrer", type="primary", disabled=len(nums) != 10 or not heures):
            try:
                with cnx() as c:
                    S.ajouter(c, j, heures, nums, sam, None if le == "Inconnue" else le)
                U.vider("cr_gj")
                st.success("Grille enregistrée.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))
    with cnx() as c:
        gs = S.grilles(c, h)
    if not gs:
        st.info("Aucune grille enregistrée pour l'instant.")
        return
    connus = [g for g in gs if g.resultats]
    mise = sum(g.mise for g in gs)
    gains = sum(g.gain for g in gs)
    cols = st.columns(3)
    cols[0].metric("Misé", CF.euros(mise))
    cols[1].metric("Gagné", CF.euros(gains))
    cols[2].metric("Solde", CF.euros(gains - mise))
    for g in gs:
        cls = "🏆 " if g.resultat_connu and g.gagnante else ""
        titre = (f"{cls}{jour_fr(g.date_tirage)} · {', '.join(f'{x}h' for x in g.heures)}"
                 + (f" · {g.nb_samedis} samedis" if g.nb_samedis > 1 else "")
                 + f" · misé {CF.euros(g.mise)} · gagné {CF.euros(g.gain)}"
                 + ("" if g.resultat_connu else f" · {len(g.resultats)}/{g.attendus} tirage(s) connus"))
        with st.expander(titre):
            U.afficher(boules(g.numeros, lettre=g.lettre))
            if g.note:
                st.caption(g.note)
            for r in g.resultats:
                U.afficher(f"<b>{h.libelle(r.indice)}</b> · {r.bons} bons · "
                           + (f"lettre {'bonne' if r.lettre_ok else 'pas bonne'} · " if r.lettre_ok is not None else
                              "lettre inconnue (gain moyen) · ")
                           + CF.euros(r.gain) + boules(h.nums[r.indice].tolist(), r.trouves, h.lettres[r.indice],
                                                      bool(r.lettre_ok), petite=True))
            c1, c2, c3 = st.columns(3)
            nl = c1.selectbox("Lettre", ["Inconnue"] + list(CF.LETTRES),
                              index=(["Inconnue"] + list(CF.LETTRES)).index(g.lettre or "Inconnue"), key=f"cr_gj_le_{g.id}")
            if (nl if nl != "Inconnue" else None) != g.lettre:
                with cnx() as c:
                    S.modifier_lettre(c, g.id, None if nl == "Inconnue" else nl)
                st.rerun()
            if c3.button("Supprimer", key=f"cr_gj_del_{g.id}"):
                with cnx() as c:
                    S.supprimer(c, g.id)
                st.rerun()


def page_stats(h: Historique):
    U.bandeau("Statistiques", "Fréquences, retards, heures et lettres sur tout l'historique.")
    n = st.select_slider("Sur les derniers tirages", sorted({min(50, len(h)), min(100, len(h)), min(200, len(h)), len(h)}),
                         len(h), key="cr_st_n",
                         format_func=lambda x: "tout" if x == len(h) else str(x))
    sub = Historique(h.ids[-n:], h.dates[-n:], h.heures[-n:], h.nums[-n:], h.masques[-n:], h.lettres[-n:],
                     h.gagnants[-n:], h.rapports[-n:], h.jackpot[-n:])
    df = pd.DataFrame(E.frequences(sub))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Sorties par numéro**")
        st.bar_chart(df.set_index("Numéro")[["Sorties"]], color=VIOLET)
    with c2:
        st.markdown("**Retard actuel (tirages sans sortir)**")
        st.bar_chart(df.set_index("Numéro")[["Retard (tirages)"]], color=CORAIL)
    st.dataframe(df, hide_index=True, width="stretch")
    st.markdown("**Par heure**")
    st.dataframe(pd.DataFrame(E.par_heure(sub)), hide_index=True, width="stretch")
    st.caption("Un numéro « en retard » n'a pas plus de chances de sortir : chaque tirage est indépendant.")


def page_regles(h: Historique):
    U.bandeau("Règles et avertissements", "Vérifiées sur fdj.fr le 05/12/2026.")
    st.markdown(f"""
- Tu coches **10 numéros parmi 25** ; la FDJ en tire 10. Une **lettre** (S, A, M, E, D ou I) est donnée au hasard à ta
  prise de jeu : tu ne la choisis pas (1 chance sur 6 qu'elle soit la bonne).
- **1 € par grille et par tirage**. **7 tirages chaque samedi**, à 13h, 14h, 15h, 16h, 17h, 18h et 19h. Tu peux jouer
  une ou plusieurs heures, ou toute la journée, sur 1 à 3 samedis.
- Prises de jeu suspendues de 19h00 à 19h05. En point de vente, validation possible jusqu'à juste avant le tirage.
- Une même combinaison ne peut pas être jouée plus de 100 fois par tirage.
""")
    st.dataframe(pd.DataFrame([{"Rang": r, "Bons numéros": CF.nom_rang(r),
                                "Lot": "jackpot (partagé)" if r == 1 else CF.euros(v[2], 0),
                                "Chances": (f"1 sur {round(1 / CF.proba_bons(10)):,}".replace(",", " ") if r == 1 else "")}
                               for r, v in CF.RANGS.items()]), hide_index=True, width="stretch")
    st.markdown(f"""
- **Jackpot** : 100 000 € à 13h, +100 000 € à chaque tirage sans gagnant, jusqu'à 700 000 € à 19h ; il repart à
  100 000 € après un gagnant. **S'il n'est pas gagné à 19h, il est partagé entre les gagnants des rangs 2 à 10** : les
  lots de 19h sont alors 2 à 3 fois plus gros.
- Chances : 1 sur 3,9 de gagner quelque chose ; le jeu rend en moyenne {CF.TRJ_ANNONCE:.1%} des mises (annonce FDJ).
- Sources : [comment jouer]({CF.PAGE_REGLES}) · [résultats]({CF.PAGE_RESULTATS}) · [historique]({CF.PAGE_HISTORIQUE}).

**Avertissement** : le Crescendo est un jeu de hasard. Aucune analyse, aucun réglage de cette application n'augmente
tes chances : ils t'aident à choisir des grilles « comme les vrais tirages » et à suivre ta dépense.
{S.AIDE}
""")


def afficher():
    st.markdown(CSS_CR, unsafe_allow_html=True)
    mise_a_jour_auto()
    st.session_state.setdefault("cr_page", "Accueil")
    h = hist()
    with st.sidebar:
        U.afficher('<div class="logo-keno cr">CRES<span>CENDO</span></div>')
        page = st.radio("Menu Crescendo", list(PAGES), format_func=PAGES.get, key="cr_page",
                        label_visibility="collapsed")
        st.set_page_config(page_title=f"{page} · Crescendo", page_icon="🎵")
        st.divider()
        st.caption(f"Historique : {info_historique(h)}")
        st.caption("7 tirages le samedi, de 13h à 19h · 1 € la grille")
        st.caption(S.AIDE)
    if not len(h):
        st.error("Aucun tirage Crescendo en base. Utilise « Mettre à jour maintenant » ou importe le fichier FDJ.")
        with st.expander("Mise à jour", expanded=True):
            if st.button("Mettre à jour maintenant", type="primary"):
                with cnx() as c:
                    for r in H.mettre_a_jour(c, forcer=True):
                        st.write(r.resume())
                st.rerun()
        return
    {"Accueil": page_accueil, "Recherche de tirages": page_recherche, "Analyser une grille": page_analyse,
     "Rétro-test": page_retro, "Étude des comportements": page_etude, "Repères du jour J": page_jour_j,
     "Générateur de grilles": page_generateur, "Mes grilles jouées": page_grilles,
     "Bilan": lambda h_: B.page_bilan("Crescendo", "cr"), "Statistiques": page_stats,
     "Règles et avertissements": page_regles}[page](h)
