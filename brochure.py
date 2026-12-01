'''
Breast cancer awareness booklet, shown in a pop-up dialog from app.py.

The booklet itself lives in brochure.html: a self-contained page with the
3D page-turn animation (it needs JavaScript, so it runs in an embedded
component rather than through st.markdown). Edit the pages there.
'''
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

BOOKLET = (Path(__file__).parent / "brochure.html").read_text(encoding="utf-8")

STYLE = """
<style>
div[role="dialog"] { background: #fafaf8; border-radius: 16px; }
div[role="dialog"] h2 { font-family: var(--serif); font-weight: 600; }
div[role="dialog"] iframe { display: block; }

/* the pop-up trigger, top right of the results column */
.st-key-guide .stButton { display: flex; justify-content: flex-end; }
.st-key-guide button {
    background: var(--red-soft) !important; border: 1px solid #efdcdc !important; border-radius: 99px !important;
    min-height: 2.3rem !important; padding: 0 1rem !important; transition: background 0.15s ease, transform 0.15s ease;
}
.st-key-guide button p, .st-key-guide button span { color: var(--red) !important; font-size: 0.85rem !important; font-weight: 500; }
.st-key-guide button:hover { background: #f1dede !important; transform: translateY(-1px); }
</style>
"""


@st.dialog("Breast cancer awareness", width="large")
def show_brochure():
    components.html(BOOKLET, height=600)


def brochure_button():
    '''The pill that opens the booklet. Call it where the trigger should appear.'''
    st.markdown(STYLE, unsafe_allow_html=True)
    with st.container(key="guide"):
        if st.button("Breast cancer awareness guide", icon=":material/auto_stories:", key="open_guide"):
            show_brochure()
