'''
GIS map of nearby hospitals with breast cancer care or mammography, shown in a
pop-up dialog from app.py.

The map lives in hospital_map.html: a Leaflet page that looks up facilities
live from OpenStreetMap (Overpass API), so nothing here is hard-coded. Change
the place the map opens on via DEFAULT at the top of its script.
'''
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

MAP_PAGE = (Path(__file__).parent / "hospital_map.html").read_text(encoding="utf-8")

STYLE = """
<style>
/* the two pills sit side by side at the top right of the results column */
.st-key-pills [data-testid="stHorizontalBlock"] { justify-content: flex-end; gap: 0.5rem; flex-wrap: wrap; }
.st-key-pills [data-testid="stColumn"] { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }
.st-key-gis button {
    background: var(--accent-soft) !important; border: 1px solid #e2d5f1 !important; border-radius: 99px !important;
    min-height: 2.3rem !important; padding: 0 1rem !important; transition: background 0.15s ease, transform 0.15s ease;
}
.st-key-gis button p, .st-key-gis button span { color: var(--accent) !important; font-size: 0.85rem !important; font-weight: 500; }
.st-key-gis button:hover { background: #e9dcf6 !important; transform: translateY(-1px); }
</style>
"""


@st.dialog("Screening centres near you", width="large")
def show_map():
    components.html(MAP_PAGE, height=640)


def map_button():
    '''The pill that opens the hospital map. Call it where the trigger should appear.'''
    st.markdown(STYLE, unsafe_allow_html=True)
    with st.container(key="gis"):
        if st.button("Find mammogram centres", icon=":material/location_on:", key="open_map"):
            show_map()
