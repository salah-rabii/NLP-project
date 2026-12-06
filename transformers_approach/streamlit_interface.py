import html as html_lib
import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

APP_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = APP_DIR / "xlm_roberta_base_multilingual"
MODEL_DIR = ARTIFACT_DIR / "model"
MAX_LENGTH = 256

CATEGORIES = [
    "entertainment",
    "geography",
    "health",
    "politics",
    "science/technology",
    "sports",
    "travel",
]

DISPLAY = {
    "entertainment": "Entertainment",
    "geography": "Geography",
    "health": "Health",
    "politics": "Politics",
    "science/technology": "Science & Technology",
    "sports": "Sports",
    "travel": "Travel",
}

SHORT = {
    "entertainment": "Entert.",
    "geography": "Geog.",
    "health": "Health",
    "politics": "Polit.",
    "science/technology": "Sci/Tech",
    "sports": "Sports",
    "travel": "Travel",
}

EXAMPLES = {
    "Science / technology — English": (
        "Researchers at a leading quantum computing laboratory have demonstrated a new "
        "error-correction architecture that significantly extends qubit coherence times. "
        "By arranging superconducting qubits in a two-dimensional lattice and pairing them "
        "with real-time machine-learning decoders, the team corrected errors faster than they occurred."
    ),
    "Sports — French": (
        "Lors d'une finale palpitante en cinq sets sous les projecteurs du stade, la tête de série "
        "numéro deux a réalisé une remontée remarquable pour remporter son troisième titre du Grand Chelem. "
        "Un ace décisif dans le tie-break a scellé la victoire après près de quatre heures de jeu."
    ),
    "Health — Spanish": (
        "Los investigadores de salud pública destacan el papel fundamental de los ritmos circadianos "
        "en el bienestar cardiovascular y metabólico. Estudios clínicos recientes muestran que horarios "
        "de sueño irregulares pueden alterar la regulación hormonal y aumentar la resistencia a la insulina."
    ),
    "Politics — Italian": (
        "I parlamentari hanno raggiunto un compromesso bipartisan nella tarda serata di giovedì per "
        "approvare la legge annuale sulle infrastrutture e sugli stanziamenti federali, evitando una "
        "chiusura parziale del governo prima della scadenza di mezzanotte."
    ),
    "Travel — Arabic": (
        "يشهد قطاع السياحة تحولاً ملحوظاً نحو السفر البطيء، حيث يفضل المسافرون استكشاف القرى الساحلية "
        "الهادئة والانغماس في الثقافات المحلية بدلاً من البرامج السياحية السريعة في العواصم المزدحمة."
    ),
    "Geography — Darija": (
        "سلسلة جبال الأطلس كتقطع المغرب من الشمال الشرقي للجنوب الغربي وكتفصل بين الساحل الأطلسي "
        "والمناطق الصحراوية، وكتعتبر من أهم المعالم الجغرافية فشمال إفريقيا."
    ),
}

st.set_page_config(
    page_title="Multilingual News Classifier",
    page_icon="◼",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --paper: #F1ECE2;
    --paper-2: #E6DFD1;
    --surface: #F8F4EC;
    --ink: #17140F;
    --ink-2: #3B362D;
    --muted: #7B7364;
    --line: rgba(23, 20, 15, 0.16);
    --line-soft: rgba(23, 20, 15, 0.08);
    --accent: #C54A2C;
    --accent-deep: #8F2F19;
    --ok: #2F6B4F;
    --serif: 'Instrument Serif', 'Times New Roman', Georgia, serif;
    --sans: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
    --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

html, body, [data-testid="stAppViewContainer"], .stApp {
    background: var(--paper) !important;
    color: var(--ink) !important;
}

#MainMenu, header, footer, [data-testid="stToolbar"], [data-testid="stStatusWidget"],
[data-testid="stDecoration"], [data-testid="stHeader"] {
    display: none !important;
    visibility: hidden !important;
}

section[data-testid="stSidebar"] { display: none !important; }

.block-container {
    max-width: 1540px;
    padding: 2.2rem 2.6rem 4rem 2.6rem;
}

html, body, .stApp, [data-testid="stAppViewContainer"] { font-family: var(--sans); }

.mono {
    font-family: var(--mono);
    font-size: 0.68rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted);
}

.masthead {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 1rem;
    padding-bottom: 0.9rem;
    border-bottom: 1.5px solid var(--ink);
}
.masthead .brand {
    font-family: var(--serif) !important;
    font-weight: 400 !important;
    font-size: 1.25rem;
    letter-spacing: 0.02em;
}
.masthead .meta {
    font-family: var(--mono);
    font-size: 0.64rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--muted);
    text-align: right;
}

.hero {
    padding: 3rem 0 2rem 0;
    border-bottom: 1px solid var(--line);
}
.hero-kicker {
    font-family: var(--mono);
    font-size: 0.68rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--accent);
}
.hero-title {
    font-family: var(--serif) !important;
    font-weight: 400 !important;
    font-size: clamp(3rem, 6.4vw, 5.8rem) !important;
    line-height: 0.94 !important;
    letter-spacing: -0.025em !important;
    margin: 0.8rem 0 0 0;
    color: var(--ink);
}
.hero-title em {
    font-family: var(--serif) !important;
    font-style: italic !important;
    font-weight: 400 !important;
    color: var(--accent);
}
.hero-sub {
    max-width: 52ch;
    color: var(--ink-2);
    font-size: 1.02rem;
    line-height: 1.65;
    margin-top: 1.2rem;
}
.hero-langs {
    margin-top: 1.1rem;
    font-family: var(--mono);
    font-size: 0.66rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--muted);
}

.sec-label {
    display: flex;
    align-items: center;
    gap: 0.9rem;
    margin: 0 0 1rem 0;
    font-family: var(--mono);
    font-size: 0.68rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--muted);
}
.sec-label .num { color: var(--accent); }
.sec-label::after {
    content: "";
    flex: 1;
    height: 1px;
    background: var(--line);
}

.stTextArea textarea {
    background: var(--surface) !important;
    color: var(--ink) !important;
    border: 1px solid var(--line) !important;
    border-radius: 2px !important;
    font-family: var(--sans) !important;
    font-size: 0.98rem !important;
    line-height: 1.65 !important;
    padding: 1rem 1.15rem !important;
    box-shadow: none !important;
}
.stTextArea textarea:focus {
    border-color: var(--ink) !important;
    box-shadow: none !important;
}
.stTextArea textarea::placeholder { color: var(--muted) !important; }

div[data-baseweb="select"] > div {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: 2px !important;
    color: var(--ink) !important;
    font-family: var(--mono) !important;
    font-size: 0.78rem !important;
}
div[data-baseweb="popover"] li {
    font-family: var(--mono) !important;
    font-size: 0.76rem !important;
}

section[data-testid="stFileUploaderDropzone"] {
    background: var(--surface) !important;
    border: 1px dashed var(--line) !important;
    border-radius: 2px !important;
}
section[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] span {
    font-family: var(--mono) !important;
    font-size: 0.64rem !important;
    letter-spacing: 0.04em !important;
    color: var(--muted) !important;
}
section[data-testid="stFileUploaderDropzone"] button {
    font-family: var(--mono) !important;
    font-size: 0.64rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    border: 1px solid var(--ink) !important;
    background: transparent !important;
    color: var(--ink) !important;
    border-radius: 2px !important;
}
section[data-testid="stFileUploaderDropzone"] button:hover {
    background: var(--ink) !important;
    color: var(--paper) !important;
}

div.stButton > button {
    font-family: var(--mono) !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    border-radius: 2px !important;
    border: 1px solid var(--ink) !important;
    background: transparent !important;
    color: var(--ink) !important;
    padding: 0.72rem 1.1rem !important;
    transition: background 0.18s ease, color 0.18s ease, border-color 0.18s ease !important;
}
div.stButton > button:hover {
    background: var(--ink) !important;
    color: var(--paper) !important;
    border-color: var(--ink) !important;
}
div.stButton > button[kind="primary"] {
    background: var(--ink) !important;
    color: var(--paper) !important;
}
div.stButton > button[kind="primary"]:hover {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #fff !important;
}

div.stDownloadButton > button,
[data-testid="stDownloadButton"] button {
    font-family: var(--mono) !important;
    font-size: 0.68rem !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    border-radius: 2px !important;
    border: 1px solid var(--ink) !important;
    background: transparent !important;
    color: var(--ink) !important;
    padding: 0.7rem 1rem !important;
}
div.stDownloadButton > button:hover,
[data-testid="stDownloadButton"] button:hover {
    background: var(--ink) !important;
    color: var(--paper) !important;
}

div[data-testid="stSlider"] label p {
    font-family: var(--mono) !important;
    font-size: 0.66rem !important;
    letter-spacing: 0.13em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
}
div[data-testid="stSlider"] div[role="slider"] {
    background: var(--accent) !important;
    box-shadow: none !important;
}

button[data-baseweb="tab"] {
    font-family: var(--mono) !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
    background: transparent !important;
    padding: 0.9rem 1.2rem 0.9rem 0 !important;
}
button[data-baseweb="tab"][aria-selected="true"] { color: var(--ink) !important; }
div[data-baseweb="tab-highlight"] { background: var(--accent) !important; height: 2px !important; }
div[data-baseweb="tab-border"] { background: var(--line) !important; }

.count {
    font-family: var(--mono);
    font-size: 0.66rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
    margin-top: 0.5rem;
}

.device {
    display: inline-flex;
    align-items: center;
    gap: 0.55rem;
    font-family: var(--mono);
    font-size: 0.66rem;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: var(--muted);
    padding-top: 0.35rem;
}
.device .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--ok);
    box-shadow: 0 0 0 3px rgba(47, 107, 79, 0.15);
}
.device b { color: var(--ink); font-weight: 500; }

.reading {
    position: relative;
    border: 1px solid var(--line);
    background: var(--surface);
    padding: 1.7rem 1.8rem 1.6rem;
    border-radius: 2px;
}
.reading::before {
    content: "";
    position: absolute;
    top: -1px;
    left: -1px;
    width: 64px;
    height: 3px;
    background: var(--accent);
}
.reading-kicker {
    font-family: var(--mono);
    font-size: 0.64rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--muted);
}
.reading-cat {
    font-family: var(--serif);
    font-size: clamp(2.2rem, 4.4vw, 3.6rem);
    line-height: 1;
    letter-spacing: -0.015em;
    margin: 0.55rem 0 0.8rem 0;
    color: var(--ink);
}
.reading-conf {
    display: flex;
    align-items: baseline;
    gap: 0.3rem;
}
.reading-conf .big {
    font-family: var(--serif);
    font-size: 2.5rem;
    line-height: 1;
    color: var(--ink);
}
.reading-conf .pct {
    font-family: var(--serif);
    font-size: 1.3rem;
    color: var(--accent);
}
.reading-conf .lbl {
    margin-left: 0.5rem;
    font-family: var(--mono);
    font-size: 0.64rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--muted);
}
.reading-rule {
    height: 1px;
    background: var(--line);
    margin: 1.4rem 0 1.1rem;
}
.read-meta {
    margin-top: 1.4rem;
    font-family: var(--mono);
    font-size: 0.62rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
}
.read-meta .warn { color: var(--accent); }

.probs {
    display: flex;
    flex-direction: column;
    gap: 0.85rem;
    margin-top: 1.1rem;
}
.prob-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.35rem;
}
.prob-head .name { font-size: 0.9rem; color: var(--ink-2); }
.prob-head .val {
    font-family: var(--mono);
    font-size: 0.7rem;
    color: var(--muted);
}
.prob-row.top .prob-head .name { color: var(--ink); font-weight: 500; }
.prob-track {
    height: 6px;
    background: var(--paper-2);
    overflow: hidden;
}
.prob-fill {
    display: block;
    height: 100%;
    background: var(--ink-2);
    transform-origin: left center;
    transform: scaleX(0);
    animation: grow 0.9s cubic-bezier(0.2, 0.7, 0.2, 1) both;
}
.prob-row.top .prob-fill { background: var(--accent); }
@keyframes grow { to { transform: scaleX(1); } }

.empty {
    border: 1px dashed var(--line);
    padding: 2.4rem 2.2rem;
    background: transparent;
}
.empty-q {
    font-family: var(--serif);
    font-style: italic;
    font-size: 1.55rem;
    line-height: 1.3;
    color: var(--ink-2);
}
.empty-note {
    margin-top: 0.8rem;
    font-family: var(--mono);
    font-size: 0.64rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
    line-height: 1.8;
}

.notice {
    border-left: 3px solid var(--accent);
    background: rgba(197, 74, 44, 0.07);
    padding: 0.8rem 1rem;
    font-size: 0.9rem;
    color: var(--ink-2);
}

.stat-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1px;
    background: var(--line);
    border: 1px solid var(--line);
    margin: 0.4rem 0 0.9rem;
}
.stat { background: var(--surface); padding: 1.35rem 1.25rem; }
.stat-num {
    font-family: var(--serif);
    font-size: 2.7rem;
    line-height: 1;
    color: var(--ink);
}
.stat-num span { font-size: 1.15rem; color: var(--accent); }
.stat-lbl {
    margin-top: 0.55rem;
    font-family: var(--mono);
    font-size: 0.62rem;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: var(--muted);
}
.meta-line {
    font-family: var(--mono);
    font-size: 0.64rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 2.2rem;
    line-height: 1.9;
}

.ledger { width: 100%; border-collapse: collapse; }
.ledger th {
    font-family: var(--mono);
    font-size: 0.62rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
    text-align: left;
    padding: 0.6rem 0.6rem;
    border-bottom: 1.5px solid var(--ink);
    font-weight: 400;
}
.ledger td {
    padding: 0.72rem 0.6rem;
    border-bottom: 1px solid var(--line-soft);
    vertical-align: middle;
}
.ledger td.num {
    font-family: var(--mono);
    font-size: 0.8rem;
    color: var(--ink-2);
    white-space: nowrap;
}
.language-name { font-family: var(--serif); font-size: 1.12rem; }
.lang-code {
    font-family: var(--mono);
    font-size: 0.62rem;
    color: var(--muted);
    margin-left: 0.5rem;
    letter-spacing: 0.08em;
}
.mini {
    display: inline-block;
    height: 4px;
    background: var(--accent);
    margin-left: 0.65rem;
    vertical-align: middle;
    max-width: 80px;
}

.cm-wrap { overflow-x: auto; padding-bottom: 0.4rem; }
.cm {
    display: grid;
    grid-template-columns: 96px repeat(7, minmax(64px, 1fr));
    gap: 2px;
    min-width: 700px;
}
.cm .head {
    font-family: var(--mono);
    font-size: 0.58rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--muted);
    padding: 0.5rem 0.35rem;
    display: flex;
    align-items: flex-end;
}
.cm .rowlabel {
    font-family: var(--serif);
    font-size: 0.98rem;
    padding: 0.5rem 0.35rem;
    display: flex;
    align-items: center;
    color: var(--ink-2);
}
.cm .cell {
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: var(--mono);
    font-size: 0.72rem;
    min-height: 46px;
    border-radius: 1px;
}

.prose p {
    font-size: 1.02rem;
    line-height: 1.75;
    color: var(--ink-2);
    max-width: 74ch;
    margin: 0 0 1rem 0;
}
.prose h3 {
    font-family: var(--serif) !important;
    font-weight: 400 !important;
    font-size: 1.7rem !important;
    letter-spacing: -0.01em;
    margin: 2rem 0 0.7rem 0;
    color: var(--ink);
}
.cat-list {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1px;
    background: var(--line);
    border: 1px solid var(--line);
    margin: 1rem 0 2rem;
    max-width: 720px;
}
.cat-item {
    background: var(--surface);
    padding: 0.85rem 1rem;
    display: flex;
    align-items: baseline;
    gap: 0.8rem;
}
.cat-item .n {
    font-family: var(--mono);
    font-size: 0.6rem;
    color: var(--accent);
    letter-spacing: 0.1em;
}
.cat-item .t { font-family: var(--serif); font-size: 1.15rem; }
.cat-item:nth-child(7) { grid-column: 1 / -1; }

.colophon {
    margin-top: 3.5rem;
    padding-top: 1rem;
    border-top: 1.5px solid var(--ink);
    display: flex;
    justify-content: space-between;
    gap: 1rem;
    flex-wrap: wrap;
    font-family: var(--mono);
    font-size: 0.62rem;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: var(--muted);
}

.splash {
    position: fixed;
    inset: 0;
    z-index: 999999;
    background: var(--paper);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}
.splash-grain {
    position: absolute;
    inset: 0;
    opacity: 0.05;
    pointer-events: none;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.6'/%3E%3C/svg%3E");
}
.splash-inner {
    position: relative;
    z-index: 2;
    text-align: center;
    padding: 0 3rem;
}
.splash-kicker {
    font-family: var(--mono);
    font-size: 0.66rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: var(--accent);
    opacity: 0;
    animation: fadeUp 0.8s 0.15s both;
}
.splash-title {
    display: flex;
    justify-content: center;
    gap: 0.28em;
    font-family: var(--serif);
    font-weight: 400;
    font-size: clamp(3.2rem, 15vw, 9rem);
    line-height: 0.86;
    letter-spacing: -0.035em;
    margin: 1.1rem 0 0.5rem;
    color: var(--ink);
}
.splash-title .a {
    display: block;
    opacity: 0;
    animation: reveal 0.95s 0.3s both;
}
.splash-title .b {
    display: block;
    font-style: italic;
    color: var(--accent);
    opacity: 0;
    animation: reveal 0.95s 0.5s both;
}
.splash-sub {
    font-family: var(--serif);
    font-style: italic;
    font-size: clamp(1.1rem, 2.2vw, 1.55rem);
    color: var(--ink-2);
    opacity: 0;
    animation: fadeUp 0.8s 0.85s both;
}
.splash-langs {
    margin-top: 1.7rem;
    font-family: var(--mono);
    font-size: 0.64rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--muted);
    opacity: 0;
    animation: fadeUp 0.8s 1.15s both;
}
.splash-bar {
    width: min(380px, 62vw);
    height: 2px;
    background: var(--line);
    margin: 2.7rem auto 0;
    overflow: hidden;
}
.splash-bar span {
    display: block;
    height: 100%;
    width: 0;
    background: var(--accent);
    animation: load 2.5s 0.3s cubic-bezier(0.4, 0, 0.2, 1) forwards;
}
.splash-foot {
    position: absolute;
    bottom: 2rem;
    left: 0;
    right: 0;
    text-align: center;
    font-family: var(--mono);
    font-size: 0.6rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--muted);
    opacity: 0;
    animation: fadeUp 0.8s 1.5s both;
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes reveal {
    from { opacity: 0; transform: translateY(55%); clip-path: inset(0 0 100% 0); }
    to { opacity: 1; transform: translateY(0); clip-path: inset(0 0 -12% 0); }
}
@keyframes load { to { width: 100%; } }

@media (max-width: 760px) {
    .block-container { padding: 1.4rem 1.1rem 3rem; }
    .masthead { flex-direction: column; align-items: flex-start; }
    .stat-grid { grid-template-columns: repeat(2, 1fr); }
    .cat-list { grid-template-columns: 1fr; }
}
</style>
"""

SPLASH_HTML = """
<div class="splash">
    <div class="splash-grain"></div>
    <div class="splash-inner">
        <div class="splash-kicker">SIB-200 &middot; Multilingual news classification</div>
        <div class="splash-title"><span class="a">Multilingual </span><span class="b">News Classifier</span></div>
        <div class="splash-sub">Seven topics. Six languages. One reading.</div>
        <div class="splash-langs">English &middot; Fran&ccedil;ais &middot; Espa&ntilde;ol &middot; Italiano &middot; &#1575;&#1604;&#1593;&#1585;&#1576;&#1610;&#1577; &middot; &#1575;&#1604;&#1583;&#1575;&#1585;&#1580;&#1577;</div>
        <div class="splash-bar"><span></span></div>
    </div>
    <div class="splash-foot">Fine-tuned XLM-RoBERTa &middot; opening the desk</div>
</div>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def show_onboarding():
    if st.session_state.get("onboarded"):
        return
    placeholder = st.empty()
    placeholder.markdown(SPLASH_HTML, unsafe_allow_html=True)
    time.sleep(3)
    placeholder.empty()
    st.session_state["onboarded"] = True


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        if torch.backends.mps.is_available():
            return torch.device("mps")
    except Exception:
        pass
    return torch.device("cpu")


@st.cache_resource(show_spinner=False)
def load_model(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.config.id2label = {int(k): v for k, v in model.config.id2label.items()}
    model.config.label2id = {v: k for k, v in model.config.id2label.items()}
    device = pick_device()
    model.to(device).eval()
    num_params = sum(p.numel() for p in model.parameters())
    return model, tokenizer, device, num_params


@st.cache_data(show_spinner=False)
def load_json(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


@torch.no_grad()
def predict(text, model, tokenizer, device, max_length):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    raw_ids = tokenizer(
        text, truncation=False, add_special_tokens=False, verbose=False
    )["input_ids"]
    tokens_total = len(raw_ids)
    tokens_read = min(tokens_total, max_length - 2)

    inputs = {key: value.to(device) for key, value in inputs.items()}
    logits = model(**inputs).logits
    probabilities = torch.softmax(logits, dim=-1).squeeze(0).float().cpu().numpy()
    predicted_id = int(probabilities.argmax())
    id2label = model.config.id2label
    return {
        "predicted_category": id2label[predicted_id],
        "confidence": float(probabilities[predicted_id]),
        "probabilities": {
            id2label[index]: float(probabilities[index])
            for index in range(len(probabilities))
        },
        "tokens_read": tokens_read,
        "tokens_total": tokens_total,
        "truncated": tokens_total > tokens_read,
    }


def load_example():
    choice = st.session_state.get("example_pick")
    if choice in EXAMPLES:
        st.session_state["article"] = EXAMPLES[choice]


def handle_upload():
    uploaded = st.session_state.get("uploader")
    if uploaded is not None:
        st.session_state["article"] = uploaded.getvalue().decode("utf-8", errors="ignore")


def clear_article():
    st.session_state["article"] = ""
    st.session_state.pop("last_result", None)


def masthead(device):
    st.markdown(
        f"""
        <div class="masthead">
            <div class="brand">Multilingual News Classifier</div>
            <div class="meta">XLM-RoBERTa &middot; 7 topics &middot; 6 languages &middot; {html_lib.escape(str(device))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">A reading room for the multilingual press</div>
            <h1 class="hero-title">What is this <em>story</em> about?</h1>
            <p class="hero-sub">Paste an article in any of six languages. A fine-tuned XLM-RoBERTa
            reads it and files it under one of seven desks. No language selection, no keywords,
            no rules just the text.</p>
            <div class="hero-langs">English &middot; Fran&ccedil;ais &middot; Espa&ntilde;ol &middot; Italiano &middot; &#1575;&#1604;&#1593;&#1585;&#1576;&#1610;&#1577; &middot; &#1575;&#1604;&#1583;&#1575;&#1585;&#1580;&#1577;</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def result_html(result, top_k):
    ordered = sorted(result["probabilities"].items(), key=lambda item: -item[1])[:top_k]
    top_category = result["predicted_category"]
    top_label = html_lib.escape(DISPLAY.get(top_category, top_category))

    rows = []
    for rank, (category, probability) in enumerate(ordered):
        name = html_lib.escape(DISPLAY.get(category, category))
        row_class = "prob-row top" if rank == 0 else "prob-row"
        rows.append(
            f"<div class='{row_class}'>"
            f"<div class='prob-head'><span class='name'>{name}</span>"
            f"<span class='val'>{probability * 100:.1f}%</span></div>"
            f"<div class='prob-track'><span class='prob-fill' "
            f"style='width:{probability * 100:.2f}%;animation-delay:{rank * 0.06:.2f}s'></span></div>"
            f"</div>"
        )

    if result["truncated"]:
        read_line = (
            f"Read {result['tokens_read']} of {result['tokens_total']} tokens "
            f"<span class='warn'>&middot; tail truncated</span>"
        )
    else:
        read_line = f"Read all {result['tokens_read']} tokens"

    return (
        f"<div class='reading'>"
        f"<div class='reading-kicker'>Predicted topic</div>"
        f"<div class='reading-cat'>{top_label}</div>"
        f"<div class='reading-conf'><span class='big'>{result['confidence'] * 100:.1f}</span>"
        f"<span class='pct'>%</span><span class='lbl'>confidence</span></div>"
        f"<div class='reading-rule'></div>"
        f"<div class='reading-kicker'>Distribution</div>"
        f"<div class='probs'>{''.join(rows)}</div>"
        f"<div class='read-meta'>{read_line}</div>"
        f"</div>"
    )


def empty_result_html():
    return (
        "<div class='empty'>"
        "<div class='empty-q'>&ldquo;Paste a story. The desk will read it.&rdquo;</div>"
        "<div class='empty-note'>The predicted desk, its confidence, and the full<br>"
        "distribution will appear here.</div>"
        "</div>"
    )


def render_classify(model, tokenizer, device, max_length, top_k):
    st.markdown(
        "<div class='sec-label'><span class='num'>01</span> The submission</div>",
        unsafe_allow_html=True,
    )

    rail_left, rail_mid, rail_right = st.columns([2, 2, 3])
    with rail_left:
        max_length = st.slider("Max tokens", 64, 512, max_length, 32)
    with rail_mid:
        top_k = st.slider("Classes shown", 3, 7, top_k)
    with rail_right:
        st.markdown(
            f"<div class='device'><span class='dot'></span> model loaded &middot; <b>{html_lib.escape(str(device))}</b></div>",
            unsafe_allow_html=True,
        )

    left, right = st.columns([5, 6], gap="large")

    with left:
        st.selectbox(
            "Example",
            ["— choose an example —"] + list(EXAMPLES.keys()),
            key="example_pick",
            on_change=load_example,
            label_visibility="collapsed",
        )
        article = st.text_area(
            "Article",
            key="article",
            height=300,
            label_visibility="collapsed",
            placeholder="Paste a news article in English, French, Spanish, Italian, Arabic, or Darija.",
        )
        st.file_uploader(
            "Or upload a text file",
            type=["txt", "md"],
            key="uploader",
            on_change=handle_upload,
        )
        st.markdown(
            f"<div class='count'>{len(article.split())} words &middot; {len(article)} characters</div>",
            unsafe_allow_html=True,
        )

        action, reset = st.columns([3, 1])
        classify = action.button(
            "Classify article",
            type="primary",
            use_container_width=True,
            key="classify_btn",
        )
        reset.button(
            "Clear",
            on_click=clear_article,
            use_container_width=True,
            key="clear_btn",
        )

        if classify:
            if article.strip():
                with st.spinner("Reading..."):
                    st.session_state["last_result"] = predict(
                        article, model, tokenizer, device, max_length
                    )
            else:
                st.markdown(
                    "<div class='notice'>There is nothing to read yet. Paste an article first.</div>",
                    unsafe_allow_html=True,
                )

    with right:
        st.markdown(
            "<div class='sec-label'><span class='num'>02</span> The reading</div>",
            unsafe_allow_html=True,
        )
        if "last_result" in st.session_state:
            st.markdown(
                result_html(st.session_state["last_result"], top_k),
                unsafe_allow_html=True,
            )
            st.download_button(
                "Download reading as JSON",
                data=json.dumps(st.session_state["last_result"], ensure_ascii=False, indent=2),
                file_name="M_News_Classifier.json",
                mime="application/json",
                use_container_width=True,
            )
        else:
            st.markdown(empty_result_html(), unsafe_allow_html=True)


def stat_grid(metrics):
    test = metrics["test_metrics"]
    stats = [
        (test["accuracy"], "Test accuracy"),
        (test["macro_f1"], "Macro F1"),
        (test["precision_macro"], "Macro precision"),
        (test["recall_macro"], "Macro recall"),
    ]
    cells = []
    for value, label in stats:
        cells.append(
            f"<div class='stat'><div class='stat-num'>{value * 100:.1f}<span>%</span></div>"
            f"<div class='stat-lbl'>{label}</div></div>"
        )
    return f"<div class='stat-grid'>{''.join(cells)}</div>"


def ledger_html(metrics):
    rows = []
    for value in metrics["per_language_test_metrics"].values():
        name = html_lib.escape(value["language"])
        code = html_lib.escape(value["lang_code"])
        accuracy = value["accuracy"] * 100
        macro_f1 = value["macro_f1"] * 100
        rows.append(
            f"<tr><td><span class='language-name'>{name}</span>"
            f"<span class='lang-code'>{code}</span></td>"
            f"<td class='num'>{value['num_samples']}</td>"
            f"<td class='num'>{accuracy:.1f}%<span class='mini' style='width:{accuracy * 0.7:.0f}px'></span></td>"
            f"<td class='num'>{macro_f1:.1f}%<span class='mini' style='width:{macro_f1 * 0.7:.0f}px'></span></td></tr>"
        )
    return (
        "<table class='ledger'><thead><tr><th>Language</th><th>Samples</th>"
        "<th>Accuracy</th><th>Macro F1</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def confusion_html(confusion):
    maximum = float(confusion.values.max()) or 1.0
    parts = ["<div class='cm-wrap'><div class='cm'>", "<div class='head'></div>"]
    for category in CATEGORIES:
        parts.append(f"<div class='head'>{html_lib.escape(SHORT[category])}</div>")
    for true_category in CATEGORIES:
        parts.append(f"<div class='rowlabel'>{html_lib.escape(SHORT[true_category])}</div>")
        for predicted_category in CATEGORIES:
            count = int(confusion.loc[true_category, predicted_category])
            alpha = 0.06 + 0.86 * (count / maximum)
            text_color = "#F1ECE2" if alpha > 0.55 else "#17140F"
            parts.append(
                f"<div class='cell' style='background:rgba(197,74,44,{alpha:.3f});color:{text_color}'>{count}</div>"
            )
    parts.append("</div></div>")
    return "".join(parts)


def render_performance():
    metrics_path = ARTIFACT_DIR / "evaluation_metrics.json"
    if not metrics_path.exists():
        st.markdown(
            "<div class='notice'>No evaluation_metrics.json was found next to the model.</div>",
            unsafe_allow_html=True,
        )
        return

    metrics = load_json(str(metrics_path))
    st.markdown(
        "<div class='sec-label'><span class='num'>03</span> The ledger</div>",
        unsafe_allow_html=True,
    )
    st.markdown(stat_grid(metrics), unsafe_allow_html=True)

    test_samples = sum(
        value["num_samples"] for value in metrics["per_language_test_metrics"].values()
    )
    best_validation = metrics["best_validation_metric"] * 100
    inference_ms = metrics["test_inference_ms_per_sample"]
    training_minutes = metrics["training_time_seconds"] / 60
    st.markdown(
        f"<div class='meta-line'>Held-out test set &middot; {test_samples} articles &middot; "
        f"best validation macro-F1 {best_validation:.1f}% &middot; "
        f"{inference_ms:.2f} ms per article &middot; trained in {training_minutes:.1f} min</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='sec-label'><span class='num'>04</span> By language</div>",
        unsafe_allow_html=True,
    )
    st.markdown(ledger_html(metrics), unsafe_allow_html=True)

    confusion_path = ARTIFACT_DIR / "confusion_matrix.csv"
    if confusion_path.exists():
        st.markdown(
            "<div class='sec-label' style='margin-top:2.4rem'><span class='num'>05</span> Confusion, overall</div>",
            unsafe_allow_html=True,
        )
        confusion = pd.read_csv(confusion_path, index_col=0)
        st.markdown(confusion_html(confusion), unsafe_allow_html=True)


def render_about(model, tokenizer, device, num_params):
    st.markdown(
        "<div class='sec-label'><span class='num'>06</span> The method</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""<div class="prose">
<p>This desk is a fine-tuned <b>FacebookAI/xlm-roberta-base</b> sequence classifier. It reads the raw text, tokenizes it into at most {MAX_LENGTH} subword pieces, and produces seven probabilities &mdash; one per topic. There is no keyword list, no stemming, and no language detector; XLM-R&rsquo;s shared multilingual vocabulary carries the language signal itself.</p>
<h3>Training</h3>
<p>The model was trained jointly on the official SIB-200 training splits of English, French, Spanish, Italian, Arabic, and Darija. Model selection used the pooled validation split with macro-F1, and the test split was touched only once, for the final ledger. The saved weights are the best validation checkpoint, not the last epoch.</p>
<h3>The seven desks</h3>
</div>""",
        unsafe_allow_html=True,
    )

    items = []
    for index, category in enumerate(CATEGORIES, start=1):
        items.append(
            f"<div class='cat-item'><span class='n'>{index:02d}</span>"
            f"<span class='t'>{html_lib.escape(DISPLAY[category])}</span></div>"
        )
    st.markdown(f"<div class='cat-list'>{''.join(items)}</div>", unsafe_allow_html=True)

    st.markdown(
        f"""<div class="prose">
<h3>The fine print</h3>
<p>Only the first {MAX_LENGTH} subword tokens are read; longer articles are truncated on the right. The model predicts the <i>topic</i> only &mdash; it does not detect or report the language. Confidence is the softmax value of the winning class, not a guarantee of correctness. Parameters: {num_params:,}. Device: {html_lib.escape(str(device))}. Tokenizer: {html_lib.escape(type(tokenizer).__name__)}.</p>
</div>""",
        unsafe_allow_html=True,
    )

    if st.button("Replay the opening", key="replay_intro"):
        st.session_state.pop("onboarded", None)
        st.rerun()


def main():
    inject_css()
    show_onboarding()

    if not MODEL_DIR.exists():
        st.error(f"Model directory not found: {MODEL_DIR}")
        st.stop()

    try:
        model, tokenizer, device, num_params = load_model(str(MODEL_DIR))
    except Exception as error:
        st.error(f"Could not load the model from {MODEL_DIR}: {error}")
        st.stop()

    masthead(device)
    hero()

    classify_tab, performance_tab, about_tab = st.tabs(
        ["Classify", "Performance", "About"]
    )

    with classify_tab:
        render_classify(model, tokenizer, device, MAX_LENGTH, 7)

    with performance_tab:
        render_performance()

    with about_tab:
        render_about(model, tokenizer, device, num_params)

    st.markdown(
        """
        <div class="colophon">
            <span>Multilingual News Classifier</span>
            <span>SIB-200 &middot; XLM-RoBERTa base</span>
            <span>Local inference &middot; no cloud</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
