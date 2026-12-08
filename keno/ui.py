"""Habillage de l'interface : couleurs, boules de numéros, cartes et sélection des numéros en cliquant."""
from __future__ import annotations

import html
import random

import streamlit as st

BLEU_NUIT = "#0b1f5c"
BLEU = "#1c3fae"
ORANGE = "#ff7a00"
JAUNE = "#ffc629"

CSS = f"""
<style>
:root {{ --bleu-nuit:{BLEU_NUIT}; --bleu:{BLEU}; --orange:{ORANGE}; --jaune:{JAUNE};
  --gagne:{ORANGE}; --gagne-texte:#fff; }}
.stApp {{ background:#f3f5fb; }}
.block-container {{ padding-top:1.2rem; max-width:1250px; }}
h1, h2, h3 {{ color:var(--bleu-nuit); }}

/* menu latéral */
section[data-testid="stSidebar"] {{ background:linear-gradient(180deg,var(--bleu-nuit) 0%,#142f86 100%); }}
section[data-testid="stSidebar"] * {{ color:#fff !important; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{
  padding:.45rem .7rem; border-radius:10px; margin-bottom:2px; width:100%; transition:background .15s; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background:rgba(255,255,255,.10); }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
  background:rgba(255,198,41,.20); box-shadow:inset 4px 0 0 var(--jaune); }}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display:none; }}
.logo-keno {{ font-size:1.9rem; font-weight:800; letter-spacing:.06em; margin:.2rem 0 1rem; }}
.logo-keno span {{ color:var(--jaune) !important; }}

/* bandeau de page */
.bandeau {{ background:linear-gradient(110deg,var(--bleu-nuit) 0%,var(--bleu) 70%,#2f63e0 100%);
  color:#fff; border-radius:18px; padding:1.3rem 1.6rem; margin-bottom:1.2rem; position:relative; overflow:hidden; }}
.bandeau:after {{ content:""; position:absolute; right:-40px; top:-40px; width:180px; height:180px;
  border-radius:50%; background:radial-gradient(circle,var(--jaune) 0%,var(--orange) 70%); opacity:.9; }}
.bandeau h1 {{ color:#fff; margin:0; font-size:1.9rem; padding:0; position:relative; z-index:1; }}
.bandeau p {{ margin:.35rem 0 0; opacity:.9; position:relative; z-index:1; max-width:75%; }}

/* cartes */
.carte {{ background:#fff; border-radius:16px; padding:1rem 1.2rem; box-shadow:0 2px 10px rgba(11,31,92,.08);
  margin-bottom:.8rem; }}
.carte h4 {{ margin:0 0 .5rem; color:var(--bleu-nuit); font-size:1.05rem; }}
.chiffre {{ font-size:1.8rem; font-weight:800; color:var(--bleu); line-height:1.1; }}
.chiffre.vert {{ color:#13893f; }} .chiffre.rouge {{ color:#c62828; }}
.legende {{ color:#5a6485; font-size:.85rem; }}
div[class*="st-key-carte"] {{ background:#fff; border-radius:16px; padding:1rem 1.2rem;
  box-shadow:0 2px 10px rgba(11,31,92,.08); }}
div[data-testid="stMetric"] {{ background:#fff; border-radius:14px; padding:.7rem 1rem;
  box-shadow:0 2px 10px rgba(11,31,92,.07); }}
div[data-testid="stMetricValue"] {{ color:var(--bleu); font-weight:800; }}

/* boules */
.boules {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; }}
.boule {{ width:36px; height:36px; border-radius:50%; display:inline-flex; align-items:center;
  justify-content:center; font-weight:700; font-size:.95rem; background:#fff; color:var(--bleu-nuit);
  border:2px solid #c9d3f0; box-shadow:0 1px 3px rgba(0,0,0,.08); }}
.boule.tiree {{ background:radial-gradient(circle at 35% 30%,#4f7cff 0%,var(--bleu) 60%,var(--bleu-nuit) 100%);
  color:#fff; border-color:transparent; }}
.boule.trouve {{ background:radial-gradient(circle at 35% 30%,#4f7cff 0%,var(--bleu) 60%,var(--bleu-nuit) 100%);
  color:#fff; border-color:transparent; }}
/* numéro gagnant : couleur du jeu, anneau, halo et coche (couleur --gagne propre à chaque jeu) */
.gagne {{ position:relative; display:inline-flex; margin:0 2px;
  filter:drop-shadow(0 0 4px var(--gagne)) drop-shadow(0 0 1px var(--gagne)); }}
.gagne > .boule {{ transform:scale(1.1); }}
.gagne > .boule:not(.etoile) {{ box-shadow:0 0 0 2px #fff, 0 0 0 4px var(--gagne) !important; }}
.gagne::after {{ content:"✓"; position:absolute; top:-7px; right:-7px; width:17px; height:17px; border-radius:50%;
  background:var(--gagne); color:var(--gagne-texte); font-size:11px; font-weight:900; display:flex;
  align-items:center; justify-content:center; border:2px solid #fff; z-index:2; line-height:1; }}
.boule.petite {{ width:30px; height:30px; font-size:.82rem; }}
.mult {{ display:inline-flex; align-items:center; justify-content:center; padding:0 .6rem; height:30px;
  border-radius:15px; background:#13893f; color:#fff; font-weight:800; margin-left:6px; }}
.mult.x3 {{ background:var(--orange); }} .mult.x5 {{ background:#c62828; }}

.boule.dream {{ background:radial-gradient(circle at 35% 30%,#ff9ad5 0%,#d6249f 55%,#7b1fa2 100%);
  color:#fff; border-color:transparent; }}
.boule.dream.vide {{ background:#fff; color:#7b1fa2; border:2px solid #e3b5f0; }}
.boule.dream.trouve {{ background:radial-gradient(circle at 35% 30%,#ff9ad5 0%,#d6249f 55%,#7b1fa2 100%);
  color:#fff; }}
.sep-dream {{ color:#7b1fa2; font-weight:800; margin:0 2px; }}
.verdict {{ border-radius:16px; padding:1rem 1.3rem; margin-bottom:1rem; color:#fff; }}
.verdict.ok {{ background:linear-gradient(110deg,#0f7a37 0%,#19a34f 100%); }}
.verdict.ko {{ background:linear-gradient(110deg,#a11b1b 0%,#d64545 100%); }}
.verdict h2 {{ color:#fff; margin:0; padding:0; font-size:1.6rem; }}
.verdict p {{ margin:.3rem 0 0; opacity:.95; }}
.logo-keno.ed span {{ color:#ff9ad5 !important; }}
/* liste de tirages */
.tirage {{ background:#fff; border-radius:14px; padding:.7rem 1rem; margin-bottom:.5rem;
  box-shadow:0 1px 6px rgba(11,31,92,.07); display:flex; flex-wrap:wrap; gap:.6rem 1rem; align-items:center; }}
.tirage .date {{ min-width:130px; font-weight:700; color:var(--bleu-nuit); }}
.tirage .date small {{ display:block; font-weight:400; color:#5a6485; }}
.tirage .score {{ margin-left:auto; font-weight:700; color:var(--orange); }}
/* Mes grilles jouées : gagnante, perdue, en attente */
.tirage.gagnante {{ background:#e9f8ef !important; border-left:6px solid #13893f; box-shadow:0 1px 6px rgba(19,137,63,.18); }}
.tirage.gagnante .score {{ color:#0f7a37 !important; }}
.tirage.perdue {{ background:#fafafa !important; }}
.tirage.perdue .score {{ color:#6b7280 !important; font-weight:600; }}
.tirage.attente {{ border-left:6px solid #9aa5c4; }}
.tirage.attente .score {{ color:#5a6485 !important; font-weight:600; font-style:italic; }}

/* grille de numéros cliquables */
div[class*="st-key-grille"] div[data-baseweb="button-group"] {{
  display:grid !important; grid-template-columns:repeat(10, 44px); gap:7px; }}
div[class*="st-key-grille"] button[kind^="pills"] {{
  width:42px; height:42px; min-height:42px; border-radius:50% !important; padding:0 !important;
  justify-content:center; font-weight:700; border:2px solid #c9d3f0; background:#fff; color:var(--bleu-nuit); }}
div[class*="st-key-grille"] button[kind^="pills"] p {{ font-weight:700; font-size:.95rem; }}
div[class*="st-key-grille"] button[kind="pills"]:hover {{ border-color:var(--bleu); background:#eef2ff; }}
/* numéros choisis : couleur du jeu (Keno : bleu ; chaque rubrique la remplace par la sienne) */
div[class*="st-key-grille"] button[kind="pillsActive"] {{
  background:radial-gradient(circle at 35% 30%,#4f7cff 0%,var(--bleu) 60%,var(--bleu-nuit) 100%) !important;
  border-color:transparent !important; color:#fff !important; transform:scale(1.06);
  box-shadow:0 2px 6px rgba(28,63,174,.45); }}
div[class*="st-key-grille"] button[kind="pillsActive"] p {{ color:#fff !important; }}
div[class*="st-key-grille-rouge"] button[kind="pillsActive"] {{
  background:radial-gradient(circle at 35% 30%,#ff8a80 0%,#e53935 60%,#8e0000 100%) !important; color:#fff !important; }}
div[class*="st-key-grille-rouge"] button[kind="pillsActive"] p {{ color:#fff !important; }}
/* N°Dream cliquables (après les règles générales, pour passer devant) */
div[class*="st-key-grille-dream"] div[data-baseweb="button-group"] button[kind="pills"] {{
  border-color:#e3b5f0 !important; color:#7b1fa2 !important; }}
div[class*="st-key-grille-dream"] div[data-baseweb="button-group"] button[kind="pills"] p {{ color:#7b1fa2 !important; }}
div[class*="st-key-grille-dream"] div[data-baseweb="button-group"] button[kind="pillsActive"] {{
  background:radial-gradient(circle at 35% 30%,#ff9ad5 0%,#d6249f 55%,#7b1fa2 100%) !important;
  color:#fff !important; box-shadow:0 2px 6px rgba(214,36,159,.45) !important; }}
div[class*="st-key-grille-dream"] div[data-baseweb="button-group"] button[kind="pillsActive"] p {{ color:#fff !important; }}
div[class*="st-key-grille-dream"] div[data-baseweb="button-group"] {{ grid-template-columns:repeat(5, 44px) !important; }}
@media (max-width: 640px) {{
  div[class*="st-key-grille"] div[data-baseweb="button-group"] {{ grid-template-columns:repeat(7, 40px); gap:6px; }}
  div[class*="st-key-grille"] button[kind^="pills"] {{ width:38px; height:38px; min-height:38px; }}
  .block-container {{ padding-top:3.2rem; }}
  .bandeau {{ padding:1rem 1.1rem; }}
  .bandeau h1 {{ font-size:1.45rem; }}
  .bandeau p {{ max-width:100%; font-size:.92rem; }}
  .chiffre {{ font-size:1.45rem; }}
  .bandeau:after {{ width:110px; height:110px; right:-45px; top:-45px; }}
}}

/* boutons */
.stButton > button[kind="primary"], .stFormSubmitButton > button, .stDownloadButton > button {{
  background:linear-gradient(90deg,var(--orange),#ff9a1f); color:#fff; border:none; font-weight:700;
  border-radius:24px; padding:.45rem 1.3rem; }}
.stButton > button[kind="secondary"] {{ border-radius:24px; border-color:#c9d3f0; color:var(--bleu-nuit); }}
.stButton > button:hover {{ filter:brightness(1.05); }}

/* onglets et tableaux */
.stTabs [data-baseweb="tab-list"] {{ gap:6px; }}
.stTabs [data-baseweb="tab"] {{ background:#fff; border-radius:12px 12px 0 0; padding:.4rem 1rem; }}
.stTabs [aria-selected="true"] {{ background:var(--bleu); color:#fff !important; }}
.stTabs [aria-selected="true"] p {{ color:#fff !important; }}
div[data-testid="stDataFrame"] {{ border-radius:12px; overflow:hidden; box-shadow:0 1px 6px rgba(11,31,92,.07); }}
div[data-testid="stExpander"] details {{ background:#fff; border-radius:12px; border:1px solid #e1e6f5; }}
</style>
"""


def appliquer_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def bandeau(titre: str, texte: str = "") -> None:
    st.markdown(f'<div class="bandeau"><h1>{html.escape(titre)}</h1>'
                + (f"<p>{html.escape(texte)}</p>" if texte else "") + "</div>", unsafe_allow_html=True)


def classe_resultat(connu: bool, gagnante: bool) -> str:
    """Classe CSS d'une ligne de « Mes grilles jouées » : gagnante (vert), perdue (gris) ou en attente."""
    return "tirage " + ("attente" if not connu else "gagnante" if gagnante else "perdue")


def marque_resultat(connu: bool, gagnante: bool) -> str:
    return "🏆 " if connu and gagnante else ""


def boule_span(n, classes: str, gagne: bool = False) -> str:
    """Une boule ; un numéro gagnant garde la couleur du jeu et reçoit anneau, halo et coche."""
    c = " ".join(x for x in f"boule {classes}{' trouve' if gagne else ''}".split())
    b = f'<span class="{c}">{n}</span>'
    return f'<span class="gagne" title="Numéro gagnant">{b}</span>' if gagne else b


def boules_html(numeros, trouves=(), style: str = "tiree", petite: bool = False) -> str:
    t = set(trouves)
    cls = " petite" if petite else ""
    return ('<div class="boules">' + "".join(
        boule_span(n, ("tiree" if n in t else style) + cls, n in t) for n in numeros) + "</div>")


def mult_html(m: int) -> str:
    return f'<span class="mult x{m}">x{m}</span>'


def carte(titre: str, contenu_html: str) -> str:
    return f'<div class="carte"><h4>{html.escape(titre)}</h4>{contenu_html}</div>'


def afficher(html_: str) -> None:
    st.markdown(html_, unsafe_allow_html=True)


def choisir_numeros(cle: str, titre: str = "Cliquez sur les numéros", maxi: int = 10, mini: int = 1,
                    options=None, rouge: bool = False, hasard: bool = True) -> list[int]:
    """Grille de numéros à cliquer. Renvoie la liste triée des numéros choisis (vide si invalide)."""
    options = list(options) if options is not None else list(range(1, 57))
    etat = f"sel_{cle}"
    if st.session_state.pop(f"vider_{cle}", False):
        st.session_state[etat] = []
    st.session_state.setdefault(etat, [])

    def effacer():
        st.session_state[etat] = []

    def au_hasard():
        st.session_state[etat] = sorted(random.sample(options, min(maxi, len(options))))

    with st.container(key=f"grille{'-rouge' if rouge else ''}-{cle}"):
        choix = st.pills(titre, options, selection_mode="multi", key=etat)
    choix = sorted(choix or [])
    c1, c2, c3 = st.columns([3, 1, 1])
    n = len(choix)
    if n > maxi:
        c1.error(f"{n} numéros choisis : {maxi} au maximum. Retirez-en {n - maxi}.")
    else:
        texte = f"**{n}** / {maxi} numéro{'s' if maxi > 1 else ''} choisi{'s' if n > 1 else ''}"
        if mini > 1 and 0 < n < mini:
            texte += f" · il en faut au moins {mini}"
        c1.markdown(texte)
    if hasard:
        c2.button("Au hasard", key=f"hasard_{cle}", on_click=au_hasard, width="stretch")
    c3.button("Effacer", key=f"effacer_{cle}", on_click=effacer, width="stretch")
    if n > maxi or (0 < n < mini):
        return []
    return choix


def vider(cle: str) -> None:
    """Efface la sélection d'une grille de numéros au prochain affichage."""
    st.session_state[f"vider_{cle}"] = True
