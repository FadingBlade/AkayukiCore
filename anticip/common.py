"""Shared definitions for the anticipation net (design 5, Prompt 6)."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in (ROOT, ROOT / "tools"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import akayuki_paths as P  # noqa: E402

LABELLER_VERSION = 3              # 2: clash zone from the blade's direction, deaths linked to causes
                                  # 3: own style + opponent sword per reading (anticip/blades.py)

# threatened body zone (design 5.1; same order as studio/framecode.py ZONES, 0 = no attack)
ZONES = ("none", "head", "torso", "left_arm", "right_arm", "legs")
Z = {z: i for i, z in enumerate(ZONES)}
LETHAL_ZONES = (Z["head"], Z["torso"])        # a head / chest slash kills outright (game_notes.md)

# the 7 fighter keypoints of Prompt 3 (pose/common.py KPTS); left / right = the character's own
KPTS = ("head", "chest", "hips", "left_hand", "right_hand", "hilt", "tip")
K = {k: i for i, k in enumerate(KPTS)}

# contacts follow the game (docs/game_notes.md "Wounds and bleeding", gap report "New: wounds")
#   bleed_start      your blood bar starts to drain (limb slash, head/chest graze, stab); one wound = one event
#   killed_outright  death screen with the bar still (nearly) full: head or chest slash
#   bled_out         death screen with the bar empty: the result of EARLIER wounds, not a new cut
#   clash            blades meet
CONTACT_KINDS = ("bleed_start", "killed_outright", "clash")   # end a swing as a contact
TERMINAL_KINDS = ("bled_out",)                                # end the exchange, outcome of the swing unknown

# auxiliary inputs per frame (design 5.1 "aux", plus opponent stagger and two "reader ok" flags)
AUX_COLS = (
    "opp_height",              # |hips - head| / crop side
    "opp_dx", "opp_dy",        # opponent chest - crop centre, / crop side
    "tip_dx", "tip_dy",        # opponent blade tip - opponent chest, / crop side
    "hilt_dx", "hilt_dy",      # opponent hilt - opponent chest, / crop side
    "opp_poise",               # 0..1, Prompt 4
    "opp_stagger",             # 0/1, Prompt 4
    "pose_ok",                 # 1 = the pose model found the opponent this frame
    "hud_ok",                  # 1 = the HUD readers had a value this frame
    "gap_dx", "gap_dy",        # opponent chest - YOUR chest, / crop side: range decides many misses
)
AUX_DIM = len(AUX_COLS)

# tip path: positions at +0, +18.75, ..., +150 ms (9 points), relative to the opponent's chest NOW,
# in crop sides (the clip crop is 0.3 of the game height; recorder CLIP_WIN)
PATH_STEPS = 9
PATH_MS = 150.0
CLIP_WIN = 0.3

CROP = 96

MODELS = P.MODELS
SESSIONS = P.SESSIONS
HELDOUT = P.HELDOUT
SYNTH_DIR = P.ROOT / "debug" / "anticip_synth"       # gitignored: regenerable synthetic sessions
CACHE = P.ROOT / "debug" / "anticip_cache"           # gitignored: frame arrays, DINOv2 embeddings
