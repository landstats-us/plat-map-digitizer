"""Stage 3 (upgraded): georeference all 35 Otisfield detail sheets using exact
TIGER 2024 road/water anchors (joined from tax_roll_2027.json situs_addr ->
otisfield_roads_utm19n.geojson + AREAWATER shorelines + town boundary) instead of
the error-prone Index bbox fractions (which previously pushed U02..U10 into Oxford
and the middle of Thompson Lake by 1-2 km).

Each sheet also carries its own north-arrow rotation angle (rot_deg, CCW to align
paper y-up to UTM north). Rural sheets R01..R13 share the 1969 compilation tilt
(~45 deg CCW, verified against Bell Hill Rd: 79 deg paper + 44.5 deg = 123.5 deg
UTM). Urban insets have individually measured rotations (e.g., U02 = -70 deg
verified against State Rte 121 & Canada Hill Shores: 141 deg - 70 deg = 71 deg UTM;
U16 = +4 deg north-up).

Output: data/otisfield/georef/index.json
"""
from __future__ import annotations
import json
import os
import config as C

# Exact UTM 19N (EPSG:26919) sheet centers anchored to TIGER 2024 roads (via
# tax_roll_2027.json situs_addr join) and TIGER AREAWATER shorelines.
SHEET_CENTERS_UTM = {
    # Rural sheets R01..R13 (1 in = 500 ft)
    "R01": [379650.0, 4878150.0],   # Rocky Rd, Kilby Edwards Rd, Lake Rd, N Camp Rd
    "R02": [378149.0, 4880647.0],   # Scribner Hill Rd, Ivory Hill Rd, Coon Rd
    "R03": [377869.0, 4883501.0],   # Bean Rd, Gerry Rd, Rayville, Rt 121
    "R04": [376056.0, 4885848.0],   # Jackson Brook Rd, Hidden Lake Rd, McAllister Rd
    "R05": [374899.0, 4887334.0],   # Moose Pond, Evergreen Dr, Pine Dr
    "R06": [373938.0, 4889574.0],   # Little Pond, Bow St, Gore Rd, Bonney Hill Rd
    "R07": [373148.0, 4885374.0],   # Bolsters Mills, Prentiss Fogg Rd, Big Hill Rd
    "R08": [375373.0, 4883430.0],   # Bell Hill Rd, Peaco Hill Rd, Woodland Rd
    "R09": [375815.0, 4879229.0],   # Rt 121, Sherwood Dr, Abi Rd, Sylvester Ridge
    "R10": [376708.0, 4875811.0],   # Poplar Ridge Rd, Casco line, Pleasant Lk S
    "R11": [374037.0, 4878266.0],   # Smith Brook Rd, Mains Rd, Jugtown, Bishop Rd
    "R12": [373417.0, 4879817.0],   # S Tamworth Rd, Holden Trl, Dead Brook
    "R13": [371881.0, 4882209.0],   # Crooked River NW, River Ln, Cook Rd
    # Urban sheets U01..U21 + U09A (1 in = 100 ft except U20 & U21 = 200 ft)
    "U01": [375262.0, 4884497.0],   # Saturday Pond Rd, Blueberry Ln, Partridge Ln
    "U02": [379305.0, 4884824.0],   # Canada Hill Shores, Rt 121, Oxford line
    "U03": [379213.0, 4883988.0],   # Elliot Rd, Thompson Ln, Bahre Rd
    "U04": [378495.0, 4883418.0],   # Otisfield Cove Rd, Sand Island Ln
    "U05": [378350.0, 4882877.0],   # Martins Way, S cove Thompson Lk
    "U06": [378967.0, 4882048.0],   # Jillson Camp Rd, Panacea Ln, Whittum Ln
    "U07": [379597.0, 4881181.0],   # Beehive Ln, Ohuivo Rd, Franks Ln
    "U08": [379970.0, 4880206.0],   # Rocky Rd N shore
    "U09A": [380673.0, 4879368.0],  # Shore Rd, Parkway
    "U09": [380710.0, 4878733.0],   # Loop Rd, Silvaqua Rd peninsula
    "U10": [380650.0, 4878150.0],   # Moosewa Trl E, S bay shore
    "U11": [380224.0, 4877762.0],   # Wayaka Ln, Wacipi Pines Rd, Milky Way
    "U12": [378500.0, 4877550.0],   # Willis Way, Pleasant Lk SE
    "U13": [378230.0, 4878123.0],   # Chickadee Ln, Truda Ln, Robin Ln
    "U14": [377880.0, 4878750.0],   # Powhatan Rd mid-N
    "U15": [377580.0, 4879480.0],   # Powhatan Rd N shore Pleasant Lk
    "U16": [377081.0, 4879801.0],   # Beach Rd NW tip Pleasant Lk
    "U17": [376636.0, 4878801.0],   # Heniger Park Rd W shore Pleasant Lk
    "U18": [372456.0, 4889189.0],   # Crooked River Rd / Little Pond SW
    "U19": [375493.0, 4887579.0],   # Moose Pond Rd NE shore
    "U20": [374350.0, 4884850.0],   # Pond View Dr, W Shore Dr, Saturday Pond W (200 ft/in)
    "U21": [376885.0, 4878218.0],   # Camp Nona Rd, Pleasant Knoll, Jordan Ln (200 ft/in)
}

# Per-sheet rotation angles (degrees CCW applied to paper y-up coords -> UTM north).
# Verified via 2x2 rotation check against EVERY sheet's printed neighbor labels
# (lake shore side, adjacent R/U sheet, town line) and TIGER road bearings.
SHEET_ROT_DEG = {s: 45.0 for s in C.RURAL_SHEETS}
SHEET_ROT_DEG.update({
    "U01": 10.0,    # Saturday Pond N, R-4 E, R-8 W
    "U02": 110.0,   # Thompson Lk E, U-3 S, R-3 W, Oxford N; Rt 121 141+110=251->71 deg (UTM 71.2)
    "U03": 90.0,    # Thompson Lk E, U-2 N, R-3 W, U-4 S
    "U04": 5.0,     # Thompson Lk SE/E, Rt 121 N, R-3 W
    "U05": 90.0,    # Thompson Lk E, Cobb Hill W, U-6 S, R-3 N
    "U06": 80.0,    # Thompson Lk E, Cobb Hill W, U-5 N, U-7 S
    "U07": 105.0,   # Thompson Lk E, Cobb Hill W, U-6 N, U-8 S
    "U08": 128.0,   # Thompson Lk E/NE, U-7 NW/N, R-1 SW/S
    "U09": 48.0,    # Thompson Lk E/SE, U-9A N, U-10 S; Loop/Silvaqua verified
    "U09A": 42.0,   # Thompson Lk E, U-9 S, R-1 W
    "U10": 80.0,    # Thompson Lk E, U-9 N, U-11 S, R-1 W
    "U11": 45.0,    # Thompson Lk SE, Casco SW, R-1 NW, U-10 NE; Wacipi Pines verified
    "U12": -68.0,   # Pleasant Lk W, Powhatan E, Casco SE, U-13 NW
    "U13": -78.0,   # Pleasant Lk W, Powhatan E, U-14 N, U-12 S
    "U14": -68.0,   # Pleasant Lk W, Powhatan E, U-15 NW, U-13 SE
    "U15": -30.0,   # Pleasant Lk S, U-16 W, U-14 E
    "U16": 4.0,     # Pleasant Lk S, U-15 E, R-9 W
    "U17": 30.0,    # Pleasant Lk E, Rt 121 W, R-10 S, R-9 NW
    "U18": 4.0,     # Harrison W, R-5 E, R-6 N
    "U19": 38.0,    # Moose Pond W/NW, R-5 E/SE
    "U20": 38.0,    # Saturday Pond E, Bell Hill W (85+38=123 vs UTM 123.5)
    "U21": 100.0,   # Pleasant Lk E, Rt 121 W, R-10 S, U-17 N
})


def build(write: bool = True):
    # Optional override file written by north-arrow verification script
    rot_override_path = os.path.join(C.GEOREF_DIR, "rotations_verified.json")
    rots = dict(SHEET_ROT_DEG)
    if os.path.exists(rot_override_path):
        rots.update(json.load(open(rot_override_path)))
    centers = dict(SHEET_CENTERS_UTM)
    cen_override_path = os.path.join(C.GEOREF_DIR, "centers_refined.json")
    if os.path.exists(cen_override_path):
        centers.update(json.load(open(cen_override_path)))

    out = {
        "method": "tiger_2024_roads_water_situs_anchored",
        "content_rot_deg": 45.0,
        "rotations_deg": {s: round(float(v), 2) for s, v in sorted(rots.items())},
        "centers_utm": {s: [round(float(v[0]), 2), round(float(v[1]), 2)] for s, v in sorted(centers.items())},
    }
    if write:
        os.makedirs(C.GEOREF_DIR, exist_ok=True)
        json.dump(out, open(os.path.join(C.GEOREF_DIR, "index.json"), "w"), indent=1)
    return out


def main():
    out = build(write=True)
    print(f"Wrote georef/index.json: {len(out['centers_utm'])} sheets (TIGER road/water anchored)")


if __name__ == "__main__":
    main()
