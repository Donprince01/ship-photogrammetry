"""Shared settings for the Turva photogrammetry pipeline."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEO_DIR = ROOT / "data" / "videos"      # downloaded videos (shared by every data set)
PHOTO_DIR = ROOT / "data" / "photos"      # put your own reference photos here (jpg/png)
# Frames, masks, contact sheets and the manifest live in a data set folder.
# Default "data2" (rebuilt input, Nov 2026); TURVA_DATA=data uses the first set.
DATA_DIR = ROOT / os.environ.get("TURVA_DATA", "data2")
FRAME_DIR = DATA_DIR / "frames"           # extracted frames, one folder per shot
MASK_DIR = DATA_DIR / "masks"             # ship masks, mirrors FRAME_DIR
SHEET_DIR = DATA_DIR / "contact_sheets"
MANIFEST = DATA_DIR / "manifest.json"     # frames that survived masking, per shot
# Metashape project + exports. Override with TURVA_WORK (e.g. a local disk inside the VM).
WORK_DIR = Path(os.environ.get("TURVA_WORK", ROOT / "work"))

# Videos: id, optional start/end in seconds (None = whole video).
VIDEOS = [
    {"id": "g4bAEaRdmnA", "start": 24},   # Rajavartiolaitos: VL Turva
    {"id": "kzPVXWsR3RA"},                # turning in Helsinki harbour
    {"id": "7Zu2H4cpkBQ", "start": 136},  # Mobimar skimmer onboard
    {"id": "2wvUV9YMxco"},
    {"id": "C-kt0kA8Kuw"},
    {"id": "Gnhy2iix_HU"},                # leaving quay, Mariehamn 2023
    {"id": "_s09kXATX3o"},                # interior tour (mostly filtered out)
    {"id": "eXJ6greXrks"},
    {"id": "K2n2bKFGdoY"},
    {"id": "peXo3LIOoSw"},                # ice trials 2016
    # Local file, not on YouTube: the whole crew documentary "Pohjantähden alla"
    # (42 min). Masking keeps only the
    # frames that show Turva (helicopter views of the helideck around 33-36 min).
    # step1 skips it because the file already exists. Data set "data" used only the
    # 33:30-35:40 cut ("pohjantahden_heli").
    {"id": "pohjantahden_full"},
]

# The documentary is mostly other vessels, crew and interiors: only these shots
# (checked in data2/contact_sheets/_kept_pohjantahden_full.jpg) show Turva.
KEEP_DOC_SHOTS = {f"pohjantahden_full_s{n:03d}" for n in (
    1, 12, 52, 54, 69, 299, 563,          # Turva underway, side/bow views
    55, 341, 567, 74,                     # superstructure, mast, deck gear from on deck
    57, 311, 323, 324,                    # helideck seen from the bridge
    473, 478, 485, 489, 497, 512,         # from the helicopter (helideck, whole ship)
    493,                                  # bow-on through the helicopter camera
    303, 566,                             # Turva behind a person (person cut from mask)
)}


class _RejectSet(set):
    """REJECT_SHOTS plus every documentary shot that is not in KEEP_DOC_SHOTS."""

    def __contains__(self, shot):
        return super().__contains__(shot) or (
            str(shot).startswith("pohjantahden_full_") and shot not in KEEP_DOC_SHOTS)


# Shots to throw away after looking at the contact sheets, e.g. "kzPVXWsR3RA_s003".
REJECT_SHOTS: set[str] = _RejectSet({
    "peXo3LIOoSw_s001",   # ice trials: this is FNS Louhi, not Turva
    # reference photos, checked in data/contact_sheets/_photos_overview.jpg
    # other vessels / not photos of the real ship:
    "photo_994987__s1200x0_q80_noupscale",            # #13 patrol boat
    "photo_JSCI0015_b", "photo_JSCI0016_b",           # #33/#34 RIB / outboards
    "photo_JSCI0023_b", "photo_JSCI0037",             # #35/#40 patrol boats (PV 183)
    "photo_JSCI0038",                                 # #41 boat drawing
    "photo_Partiovene",                               # #46 different vessel
    "photo_JSCI0036",                                 # #39 scale model in display case
    "photo_Bild6081_b2",                              # #16 brochure image (probably a render)
    # Shots rejected in data set "data" for bad masks (speckle, crowds, quay) are
    # not listed here: data2 uses cleaned masks, so they are judged again.
    # data2 review (data2/contact_sheets/_kept__s.jpg):
    "Gnhy2iix_HU_s005",   # NOT Turva: Viking Line / cruise ships in Mariehamn (also in data set 1!)
    "eXJ6greXrks_s009",   # different, smaller boat
    "_s09kXATX3o_s002", "_s09kXATX3o_s009", "_s09kXATX3o_s010",           # crowds, railings
    "g4bAEaRdmnA_s012", "g4bAEaRdmnA_s014", "g4bAEaRdmnA_s023",           # deck close-ups,
    "g4bAEaRdmnA_s024", "g4bAEaRdmnA_s027",                               # ceremony, no structure
    "Gnhy2iix_HU_s001", "Gnhy2iix_HU_s002",                               # dark / other bow
    # photos, data2 review (data2/contact_sheets/_kept_photo_.jpg):
    "photo_9_Turva_TM_TeroTuominen",                                       # small patrol boat
    "photo_11713719_1613393322250369_1234979395523830758_o",              # person, no ship
    "photo_11717346_1611160265807008_8136417202220801521_o",              # crowd at launch
    "photo_11754869_1613393272250374_5098268463050516841_o",              # unidentified blue bow
    "photo_11_Turva_TM_TeroTuominen",                                      # quay crane in mask
    "photo_Bild6080_b", "photo_DSCF2557", "photo_IMG_2054", "photo_IMG_2211",
    "photo_JSCI0029", "photo_JSCI0030", "photo_JSCI0031",
    "photo_news-19-04", "photo_Raja_info_0220_ohisalo_2",
    # online photos (data/downloads/online-2026-11-28, see SOURCES.tsv), data2 review:
    "photo_commons_Romantika_and_Turva_in_Tallinn_Bay_Tallinn_8_September_2016",   # mask on ferry
    "photo_commons_Turva_and_Romantika_in_Tallinn_Bay_Tallinn_8_September_2016",   # mask on ferry
    "photo_commons_Turva__Helsinki__2019__01_", "photo_commons_Turva__Helsinki__2019__02_",  # Viking Line
    "photo_flickr_32360551010",                    # the OLD Turva (black hull, 1977)
    "photo_commons_Finnish_Border_Guard_taking_over_ship_with_helicopter_demonstration",   # helicopter only
    "photo_commons_Turva_IMO_9650377_S_Helsinki_14-03-2025__1_",                    # quay crane in mask
    "photo_commons_Turva_Lippujuhlan_päivän_2017_laivastoesittely_5_vene",         # RIB on a wall
    "photo_commons_Turva_Lippujuhlan_päivän_2017_laivastoesittely_9_Super_Puma_H215_OH-HVQ",  # mast + rotor only
    "photo_flickr_32360550270", "photo_flickr_32360550620",   # dressed bow/aft deck: only rails/flags masked
})

# Frame extraction
SAMPLE_EVERY_S = 0.4        # one candidate window per 0.4 s; sharpest frame in it is kept
MIN_SHOT_S = 1.0            # ignore shots shorter than this
MAX_FRAMES_PER_SHOT = 150
MIN_SHARPNESS = 40.0        # Laplacian variance on 720p-normalised grey image
MIN_CHANGE = 2.0            # mean abs pixel diff (0-255) to previous kept frame; drops duplicates
SCENE_CUT_CORR = 0.55       # histogram correlation below this = new shot

# Masking
MIN_SHIP_AREA = 0.03        # ship must cover >= 3% of the frame
MASK_DILATE_PX = 4          # grow mask slightly so hull edges are kept
YOLO_MODEL = str(ROOT / "models" / "yolo11x-seg.pt")
SAM_MODEL = str(ROOT / "models" / "sam2.1_l.pt")

# Ship identity: used for output file names (<name>.obj, <name>_report.json)
SHIP_NAME = "turva"

# Shared binaries (COLMAP, OpenMVS); other ship projects point here too.
TOOLS_DIR = ROOT / "tools"

# Known dimensions of VL Turva (verify against an official source)
SHIP_LENGTH_M = 95.9
SHIP_BEAM_M = 17.4

# Metashape
# Shots used by step 4. The per-shot test (step4_pershot.py, 2026-11-26) found these the
# only ones that reconstruct a plausible part of the hull; the rest are flat telephoto
# views (fitted focal length 6000-56000 px) or collapse. None = every shot in the manifest.
# Override with TURVA_SHOTS="shotA,shotB" or TURVA_SHOTS=all.
USE_SHOTS: list[str] | None = [
    "2wvUV9YMxco_s005", "2wvUV9YMxco_s006", "7Zu2H4cpkBQ_s000", "_s09kXATX3o_s015",
    "_s09kXATX3o_s016", "eXJ6greXrks_s007", "kzPVXWsR3RA_s000", "g4bAEaRdmnA_s001",
]
_env_shots = os.environ.get("TURVA_SHOTS")
if _env_shots:
    USE_SHOTS = None if _env_shots == "all" else [x.strip() for x in _env_shots.split(",") if x.strip()]
# Lens model per shot: only f, cx, cy, k1 are fitted. Short video shots with a full lens
# model "explain away" depth with distortion terms.
LENS_FIXED_PARAMS = ["K2", "K3", "K4", "P1", "P2", "B1", "B2"]
METASHAPE_LICENSE_DIR = r"C:\Program Files\Agisoft\Metashape Pro"
KEYPOINT_LIMIT = 60000
TIEPOINT_LIMIT = 10000
# 1 = ultra, 2 = high, 4 = medium, 8 = low. Override with TURVA_QUALITY.
# Without a GPU start with 4; high is roughly 4x slower.
DEPTH_DOWNSCALE = int(os.environ.get("TURVA_QUALITY", 2))
