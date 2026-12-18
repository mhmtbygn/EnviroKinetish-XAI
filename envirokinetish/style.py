"""Unified Nature-style figure palette and settings for all EnviroKinetish figures.

Flat colours, thin dark-grey axes, outward ticks, frameless legends, Arial-
compatible font (Liberation Sans), soft blue-white-red diverging map and a
white-to-plum sequential map.  Colour pairs used for binary contrasts (safe /
harmful) are blue / red, which stay distinguishable under deuteranopia."""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

PAL = {
    "teal": "#2A8DB5",      # main series (Nature-style cyan-blue)
    "plum": "#9C2A6B",      # second series
    "orange": "#F0961C",    # third series
    "blue": "#3B6EB4",
    "green": "#4F9A5E",
    "purple": "#7B5EA7",
    "yellow": "#E8B931",
    "red": "#C23B4E",
    "grey": "#8C8C8C",
    "light": "#D9D9D9",
    "dark": "#2B2B2B",
}
SAFE, HARM, PARA, UNCERTAIN = PAL["teal"], PAL["red"], PAL["orange"], PAL["purple"]
GROUP_COLORS = {"Atmosphere": PAL["purple"], "Water": PAL["teal"], "Sediment": "#A8784C", "Soil": PAL["orange"],
                "Groundwater": "#2F9C8F", "Biota": PAL["green"], "Daughter": PAL["plum"]}
DIV = LinearSegmentedColormap.from_list("ek_div", ["#2F6FAE", "#9CC3E0", "#F7F7F7", "#E7A6AE", "#B2283F"])
SEQ = LinearSegmentedColormap.from_list("ek_seq", ["#FBF4F8", "#E6B6CF", "#C05C93", "#9C2A6B", "#4A0F31"])
SEQ_TEAL = LinearSegmentedColormap.from_list("ek_seq_teal", ["#F3F9FC", "#A9D3E6", "#2A8DB5", "#145673"])
CYCLE = [PAL[k] for k in ("teal", "plum", "orange", "green", "purple", "grey", "blue", "yellow")]


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": "#333333", "axes.labelcolor": "#222222",
        "xtick.color": "#333333", "ytick.color": "#333333", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=CYCLE), "lines.linewidth": 1.2, "lines.markersize": 3.5,
        "legend.frameon": False, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "patch.linewidth": 0.5, "hatch.linewidth": 0.5, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "image.cmap": "ek_seq",
    })
    for cm in (DIV, SEQ, SEQ_TEAL):
        try:
            mpl.colormaps.register(cm)
        except ValueError:
            pass
