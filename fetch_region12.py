'''
Download Region 12 (SOCCSKSARGEN) hospitals and breast/imaging clinics from
OpenStreetMap and save them to region12_hospitals.json, which the hospital map
loads instantly instead of waiting on the slow public Overpass servers.

Run it again whenever you want fresher data:  python fetch_region12.py
'''
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
QUERY = '''[out:json][timeout:120];
area["boundary"="administrative"]["name"~"^Soccsksargen",i]->.r;
(
  nwr["amenity"~"^(hospital|clinic|doctors)$"](area.r);
  nwr["healthcare"~"^(hospital|clinic|doctor|centre)$"](area.r);
);
out center tags;'''
OUT = Path(__file__).parent / "region12_hospitals.json"

BREAST = re.compile(r"oncolog|mammo|breast|cancer", re.I)
IMAGING = re.compile(r"radiolog|imaging|diagnostic|x-?ray|ultrasound", re.I)


def fetch():
    body = urllib.parse.urlencode({"data": QUERY}).encode()
    for url in SERVERS:
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": "breast-cancer-detector-school-project/1.0"})
            with urllib.request.urlopen(req, timeout=180) as res:
                return json.load(res)["elements"]
        except Exception as e:  # slow or down: try the next mirror
            print(f"{url}: {e}", file=sys.stderr)
    sys.exit("All Overpass servers failed.")


def main():
    places, seen = [], set()
    for el in fetch():
        t = el.get("tags", {})
        lat, lon = el.get("lat", el.get("center", {}).get("lat")), el.get("lon", el.get("center", {}).get("lon"))
        name = t.get("name")
        if not name or lat is None or name.lower() in seen:
            continue
        text = " ".join(t.get(k, "") for k in ("healthcare:speciality", "name", "name:en", "description"))
        tier = "breast" if BREAST.search(text) else "imaging" if IMAGING.search(text) else "general"
        is_hospital = "hospital" in (t.get("amenity", ""), t.get("healthcare", ""))
        if not is_hospital and tier == "general":
            continue  # ordinary clinics are too many to be useful here
        seen.add(name.lower())
        addr = " ".join(filter(None, [t.get("addr:housenumber"), t.get("addr:street"),
                                      t.get("addr:city") or t.get("addr:municipality")]))
        places.append({
            "name": name, "lat": round(lat, 6), "lon": round(lon, 6), "tier": tier,
            "addr": addr or None, "phone": t.get("phone") or t.get("contact:phone"),
            "website": t.get("website") or t.get("contact:website"),
            "osm": f"{el['type']}/{el['id']}",
        })
    places.sort(key=lambda p: (["breast", "imaging", "general"].index(p["tier"]), p["name"]))
    OUT.write_text(json.dumps(places, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {k: sum(p["tier"] == k for p in places) for k in ("breast", "imaging", "general")}
    print(f"Saved {len(places)} facilities to {OUT.name}: {counts}")


if __name__ == "__main__":
    main()
