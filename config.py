# ─────────────────────────────────────────────────────────────────────────────
# config.py
# Shared colors and palettes. Import in any script that makes figures.
# ─────────────────────────────────────────────────────────────────────────────

# Viridis-inspired quantitative palette (low → high)
VIRIDIS_QUANT = ["#8380C6", "#B680D8", "#DB91C9", "#F3AEAD", "#FFD396", "#FCFF8B"]

# Pastel palette for categorical subsystem colors (KO frequency plots)
PASTEL_PALETTE = [
    "#fe9393",  # Powder Blush
    "#feca8b",  # Apricot Cream
    "#fcff9c",  # Cream
    "#b4ffa5",  # Tea Green
    "#81f3ff",  # Electric Aqua
    "#86b4ff",  # Baby Blue Ice
    "#a798fe",  # Periwinkle
    "#feacfe",  # Mauve
]

# Condition colors
COLOR_AEROBIC   = VIRIDIS_QUANT[3]   # "#F3AEAD" salmon
COLOR_ANAEROBIC = VIRIDIS_QUANT[1]   # "#B680D8" purple

# Module colors (eCAT / pCAT / ANA)
COLOR_ECAT = VIRIDIS_QUANT[0]   # "#8380C6" blue-purple
COLOR_PCAT = VIRIDIS_QUANT[2]   # "#DB91C9" pink
COLOR_ANA  = VIRIDIS_QUANT[4]   # "#FFD396" orange

COLORS_MOD = {"eCAT": COLOR_ECAT, "pCAT": COLOR_PCAT, "ANA": COLOR_ANA}

# KI pathway group colors
KI_GROUP_COLORS = {
    "Shared oxidative": VIRIDIS_QUANT[0],
    "Weimberg":         VIRIDIS_QUANT[1],
    "Dahms":            VIRIDIS_QUANT[3],
    "Arabinose":        VIRIDIS_QUANT[4],
}

KI_GROUPS = {
    "XYLOR":   "Shared oxidative",
    "XYLLN":   "Shared oxidative",
    "DXYLTD":  "Shared oxidative",
    "2D3DDAD": "Weimberg",
    "2OGSAD":  "Weimberg",
    "2DDARAA": "Dahms",
    "GLAC":    "Dahms",
    "ARAI":    "Arabinose",
    "RBK_L1":  "Arabinose",
    "RBP4E":   "Arabinose",
}

KI_ORDER = ["XYLOR", "XYLLN", "DXYLTD", "2D3DDAD", "2OGSAD",
            "2DDARAA", "GLAC", "ARAI", "RBK_L1", "RBP4E"]

SUGARS  = [("glc__D", "Glucose"), ("xyl__D", "Xylose"), ("arab__L", "Arabinose")]
MODULES = ["eCAT", "pCAT", "ANA"]