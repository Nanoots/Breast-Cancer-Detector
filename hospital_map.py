'''
GIS map of nearby hospitals with breast cancer care or mammography, shown in a
pop-up dialog from app.py.

The map lives in hospital_map.html, a Leaflet page on free OpenStreetMap tiles.
Region 12 facilities come from region12_hospitals.json (saved from OpenStreetMap
by fetch_region12.py) so they show instantly; places outside the region are
looked up live.
'''
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

HERE = Path(__file__).parent


def map_page():
    '''The map page with the saved Region 12 facilities filled in. Read on each open, so edits show without a restart.'''
    page = (HERE / "hospital_map.html").read_text(encoding="utf-8")
    data_file = HERE / "region12_hospitals.json"
    places = json.loads(data_file.read_text(encoding="utf-8")) if data_file.exists() else []
    # facilities that offer mammography, with notes and a source when there is one (kept by hand in mammogram_sites.json)
    mammo_file = HERE / "mammogram_sites.json"
    mammo = {m["name"]: m for m in json.loads(mammo_file.read_text(encoding="utf-8"))} if mammo_file.exists() else {}
    for p in places:
        m = mammo.pop(p["name"], None)
        if m:
            p.update(mammo={"note": m["note"], "source": m.get("source")},
                     website=p.get("website") or m.get("website"), phone=p.get("phone") or m.get("phone"))
    # listed sites missing from the saved OpenStreetMap data (or outside the region) carry their own location
    for m in mammo.values():
        if "lat" in m and "lon" in m:
            places.append({"name": m["name"], "lat": m["lat"], "lon": m["lon"], "tier": "general",
                           "addr": m.get("addr"), "phone": m.get("phone"), "website": m.get("website"),
                           "mammo": {"note": m["note"], "source": m.get("source")}})
    data = json.dumps(places, ensure_ascii=False).replace("</", "<\\/")
    return page.replace("/*REGION_DATA*/[]", data, 1)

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
    # widen only this dialog (the booklet keeps its size), so the map gets the room
    st.markdown('<style>[role="dialog"]:has(.st-key-mapdlg) { width: min(1180px, 96vw) !important; max-width: none !important; }</style>',
                unsafe_allow_html=True)
    with st.container(key="mapdlg"):
        components.html(map_page(), height=680)


def map_button():
    '''The pill that opens the hospital map. Call it where the trigger should appear.'''
    st.markdown(STYLE, unsafe_allow_html=True)
    with st.container(key="gis"):
        if st.button("Find mammogram centres", icon=":material/location_on:", key="open_map"):
            show_map()
