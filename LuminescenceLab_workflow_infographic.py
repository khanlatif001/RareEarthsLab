from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "assets"
OUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
})


def box(ax, xy, wh, title, bullets, edge, header=None, title_color="white",
        fontsize=11):
    x, y = xy
    w, h = wh
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="white", edgecolor=edge, linewidth=1.5
    ))
    if header is None:
        header_h = 0.47
        ax.add_patch(FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=edge, edgecolor=edge, linewidth=0
        ))
        ax.text(x + 0.025, y + h - header_h / 2, title,
                va="center", ha="left", color=title_color,
                fontsize=fontsize, fontweight="bold")
    else:
        ax.text(x + 0.025, y + h - 0.26, title,
                va="center", ha="left", color=edge,
                fontsize=fontsize, fontweight="bold")
    top = y + h - (0.58 if header is None else 0.58)
    for i, text in enumerate(bullets):
        ax.text(x + 0.028, top - i * 0.22, text,
                va="top", ha="left", color="#263238", fontsize=8.4,
                linespacing=1.18)


def arrow(ax, p1, p2, color="#455A64", width=1.8):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=16,
        linewidth=width, color=color
    ))


fig, ax = plt.subplots(figsize=(12, 9), dpi=300)
ax.set_xlim(0, 12)
ax.set_ylim(0, 9)
ax.axis("off")
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# Header
ax.add_patch(FancyBboxPatch(
    (0.55, 8.32), 10.9, 0.48, boxstyle="round,pad=0.012,rounding_size=0.05",
    facecolor="#17365D", edgecolor="#17365D"
))
ax.text(6, 8.56, "LuminescenceLab: analysis and reporting workflow",
        ha="center", va="center", color="white", fontsize=18, fontweight="bold")
ax.text(6, 8.15,
        "Rare-earth luminescence, transition analysis and XEOL light-yield calculations",
        ha="center", va="center", color="#455A64", fontsize=10.5)

# Main horizontal pipeline
box(ax, (0.55, 6.62), (3.25, 1.12), "1  Experimental data input",
    ["Upload TXT, CSV or DAT spectra", "Single or multiple spectra; 2-column data",
     "Wavelength, wavenumber or photon-energy axis"],
    "#1976D2", fontsize=11)
box(ax, (4.38, 6.62), (3.25, 1.12), "2  Spectral preprocessing",
    ["Validate, sort and de-duplicate points", "Automatic axis recognition",
     "Savitzky–Golay smoothing and plotting controls"],
    "#00897B", fontsize=11)
box(ax, (8.21, 6.62), (3.25, 1.12), "3  Peak analysis",
    ["Local-maxima detection", "Prominence, distance and height thresholds",
     "Peak position, width and integrated areas"],
    "#6A1B9A", fontsize=11)

arrow(ax, (3.80, 7.18), (4.34, 7.18), "#455A64")
arrow(ax, (7.63, 7.18), (8.17, 7.18), "#455A64")
arrow(ax, (9.84, 6.62), (9.84, 6.18), "#455A64")

# Branch panel
branch_y = 3.73
branch_h = 2.30
branch_x = [0.55, 3.58, 6.61, 9.64]
branch_w = 2.81

box(ax, (branch_x[0], branch_y), (branch_w, branch_h),
    "4A  Transition identification", [
        "Carnall energy-level database",
        "Pairwise transition energies",
        "Ion and tolerance controls",
        "Peak-to-transition matching",
    ], "#2E7D32", fontsize=10.2)

box(ax, (branch_x[1], branch_y), (branch_w, branch_h),
    "4B  Judd–Ofelt analysis", [
        "Absorption-band integration",
        "Oscillator strengths",
        "Omega(2), Omega(4), Omega(6); derived quantities",
        "Radiative probabilities / lifetime",
    ], "#512DA8", fontsize=10.2)

box(ax, (branch_x[2], branch_y), (branch_w, branch_h),
    "4C  CIE chromaticity", [
        "CIE 1931 2° standard observer",
        "Wavelength integration",
        "XYZ tristimulus values",
        "xy coordinates and CIE diagram",
    ], "#EF6C00", fontsize=10.2)

box(ax, (branch_x[3], branch_y), (branch_w, branch_h),
    "4D  XEOL light yield", [
        "Sample/reference spectra",
        "Detector-response correction",
        "X-ray attenuation correction",
        "Relative, apparent or absolute yield",
    ], "#C62828", fontsize=10.2)

# Branch arrows from peak box
for x in [1.96, 4.99, 8.02, 11.05]:
    ax.add_patch(FancyArrowPatch(
        (9.84, 6.18), (x, branch_y + branch_h),
        connectionstyle="arc3,rad=0", arrowstyle="-|>",
        mutation_scale=14, linewidth=1.35, color="#455A64"
    ))

# Caution callout
ax.add_patch(FancyBboxPatch(
    (0.55, 2.93), 11.90, 0.54, boxstyle="round,pad=0.012,rounding_size=0.03",
    facecolor="#FFF8E1", edgecolor="#F9A825", linewidth=1.2
))
ax.text(0.78, 3.20,
        "Interpretation note:",
        ha="left", va="center", fontsize=9.5, fontweight="bold", color="#795548")
ax.text(2.35, 3.20,
        "Transition matching compares peak energies with pairwise level differences; "
        "assignments require database completeness and experimental validation.",
        ha="left", va="center", fontsize=9.1, color="#4E342E")

# Results/export
box(ax, (0.55, 1.62), (11.90, 0.97), "5  Results, visualization and export", [
    "Annotated spectra  •  peak tables  •  transition assignments  •  CIE diagram",
    "CSV numerical data  •  JSON reports  •  publication-quality PNG figures",
], "#007C91", fontsize=11)

# arrows to results
for x in [1.96, 4.99, 8.02, 11.05]:
    arrow(ax, (x, branch_y), (x, 2.59), "#455A64")

# Footer
ax.add_patch(FancyBboxPatch(
    (0.55, 0.42), 11.90, 0.72, boxstyle="round,pad=0.012,rounding_size=0.04",
    facecolor="#17365D", edgecolor="#17365D"
))
ax.text(6.0, 0.78,
        "LuminescenceLab — Streamlit computational interface",
        ha="center", va="center", color="white", fontsize=13.5, fontweight="bold")
ax.text(6.0, 0.58,
        "Workflow reflects the implemented app modules and user controls",
        ha="center", va="center", color="#DCE6F1", fontsize=9)

plt.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)

svg_path = OUT_DIR / "LuminescenceLab_workflow_publication.svg"
png_path = OUT_DIR / "LuminescenceLab_workflow_publication.png"
fig.savefig(svg_path, format="svg", bbox_inches="tight")
fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
print(svg_path)
print(png_path)
