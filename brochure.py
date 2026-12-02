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
/* no panel: only the booklet, its controls and the close button float over a dimmed, blurred page */
[data-testid="stDialog"] { background: transparent !important; }
[data-testid="stDialog"] > div {
    background: rgba(26, 14, 38, 0.5) !important;
    backdrop-filter: blur(7px) saturate(0.85); -webkit-backdrop-filter: blur(7px) saturate(0.85);
}
[data-testid="stDialog"] [role="dialog"] {
    background: transparent !important; box-shadow: none !important; border: none !important;
    padding: 0 !important; overflow: visible !important;
}
[data-testid="stDialog"] [role="dialog"] > div:first-child { display: none !important; }   /* title bar */
[data-testid="stDialog"] [role="dialog"] > div { padding: 0 !important; }
[data-testid="stDialog"] iframe { display: block; }
[data-testid="stDialog"] button[aria-label="Close"] {
    position: absolute; top: 4px; right: 4px; z-index: 5; width: 40px; height: 40px; border-radius: 50%;
    background: #fff !important; color: #261d33 !important; box-shadow: 0 6px 20px rgba(26, 14, 38, 0.4);
    display: grid; place-items: center; transition: transform 0.15s ease;
}
[data-testid="stDialog"] button[aria-label="Close"]:hover { transform: rotate(90deg); }

/* the pop-up trigger, top right of the results column */
.st-key-guide .stButton { display: flex; justify-content: flex-end; }
.st-key-guide button {
    background: var(--accent-soft) !important; border: 1px solid #e2d5f1 !important; border-radius: 99px !important;
    min-height: 2.3rem !important; padding: 0 1rem !important; transition: background 0.15s ease, transform 0.15s ease;
}
.st-key-guide button p, .st-key-guide button span { color: var(--accent) !important; font-size: 0.85rem !important; font-weight: 500; }
.st-key-guide button:hover { background: #e9dcf6 !important; transform: translateY(-1px); }
</style>
"""


@st.dialog("Breast cancer awareness", width="large")
def show_brochure():
    components.html(BOOKLET, height=640)


def brochure_button():
    '''The pill that opens the booklet. Call it where the trigger should appear.'''
    st.markdown(STYLE, unsafe_allow_html=True)
    with st.container(key="guide"):
        if st.button("Breast cancer awareness guide", icon=":material/auto_stories:", key="open_guide"):
            show_brochure()
