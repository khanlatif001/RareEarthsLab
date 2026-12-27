from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
import textwrap


OUT_DIR = Path(__file__).resolve().parent / "assets"
OUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
})

TOP_BOX_TITLE_FONTSIZE = 16.5
TOP_BOX_BULLET_FONTSIZE = 9.2


def box(ax, xy, wh, title, bullets, edge, header=None, title_color="white",
        fontsize=11, bullet_fontsize=9.6):
    x, y = xy
    w, h = wh
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="white", edgecolor=edge, linewidth=1.5
    ))
    if header is None:
        header_h = 0.68 if "\n" in title else 0.53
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
    top = y + h - (header_h + 0.08 if header is None else 0.58)
    body_h = h - (header_h if header is None else 0.58) - 0.24
    wrap_width = max(20, int(w * 13.5))
    wrapped_lines = []
    for text in bullets:
        parts = textwrap.wrap(
            text, width=wrap_width, break_long_words=False,
            break_on_hyphens=False
        ) or [text]
        wrapped_lines.append(parts)

    line_count = sum(len(parts) for parts in wrapped_lines)
    line_spacing = min(0.23, body_h / max(line_count - 1, 1))
    current_line = 0
    for parts in wrapped_lines:
        for part_index, part in enumerate(parts):
            ax.text(
                x + 0.028,
                top - current_line * line_spacing,
                ("• " if part_index == 0 else "  ") + part,
                va="top", ha="left", color="#263238",
                fontsize=bullet_fontsize, linespacing=1.18
            )
            current_line += 1


def arrow(ax, p1, p2, color="#455A64", width=1.8):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=22,
        linewidth=width + 2.0, color="#CFD8DC", zorder=3
    ))
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=22,
        linewidth=width, color=color, zorder=4
    ))


fig, ax = plt.subplots(figsize=(12, 7.15), dpi=300)
ax.set_xlim(0, 12.7)
ax.set_ylim(1.95, 9)
ax.axis("off")
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# Header
ax.add_patch(FancyBboxPatch(
    (0.55, 8.32), 11.90, 0.48, boxstyle="round,pad=0.012,rounding_size=0.05",
    facecolor="#17365D", edgecolor="#17365D"
))
ax.text(6.50, 8.56, "LuminescenceLab: PL and XEOL Data Analysis Workflow",
        ha="center", va="center", color="white", fontsize=22, fontweight="bold")

# Main horizontal pipeline
box(ax, (0.55, 6.75), (3.733, 1.32), "1  Experimental Data Input",
    ["Upload TXT/CSV/DAT single/multiple spectral data",
     r"1ˢᵗ column: Wavelength (nm) / wavenumber (cm$^{-1}$) / photon energy (eV)", " 2ⁿᵈ column: Intensity (counts)"],
    "#1976D2", fontsize=TOP_BOX_TITLE_FONTSIZE,
    bullet_fontsize=TOP_BOX_BULLET_FONTSIZE)
box(ax, (4.633, 6.75), (3.733, 1.32), "2  Spectral Preprocessing",
    ["Validate, sort and de-duplicate points", "Automatic axis recognition",
     "Savitzky–Golay smoothing and plotting controls"],
    "#00897B", fontsize=TOP_BOX_TITLE_FONTSIZE,
    bullet_fontsize=TOP_BOX_BULLET_FONTSIZE)
box(ax, (8.717, 6.75), (3.733, 1.32), "3  Peak Analysis",
    ["Local-maxima detection", "Prominence, distance and height thresholds",
     "Peak position, width and integrated areas"],
    "#6A1B9A", fontsize=TOP_BOX_TITLE_FONTSIZE,
    bullet_fontsize=TOP_BOX_BULLET_FONTSIZE)

arrow(ax, (4.283, 7.41), (4.633, 7.41), "#455A64", width=3.0)
arrow(ax, (8.367, 7.41), (8.717, 7.41), "#455A64", width=3.0)
arrow(ax, (10.5835, 6.75), (10.5835, 6.05), "#455A64", width=3.0)

# Branch panel
branch_y = 3.73
branch_h = 2.30
branch_x = [0.55, 3.58, 6.61, 9.64]
branch_w = 2.81

box(ax, (branch_x[0], branch_y), (branch_w, branch_h),
    "4A  4f–4f Transition\nIdentification", [
        "Rare earth energy level database",
        "Pairwise electronic transition energies",
        "Ion and tolerance controls",
        "Peak to electronic transition matching",
    ], "#2E7D32", fontsize=13.2, bullet_fontsize=11.5)

box(ax, (branch_x[1], branch_y), (branch_w, branch_h),
    "4B  Judd–Ofelt Analysis", [
        "Emission line integration",
        "Absorption band integration",
        "Oscillator strengths",
        r"Omega parameters ($\Omega_2$, $\Omega_4$, $\Omega_6$)",
        "Radiative probabilities / lifetime",
        "Intrinsic quantum yield",
    ], "#512DA8", fontsize=13.2, bullet_fontsize=11.5)

box(ax, (branch_x[2], branch_y), (branch_w, branch_h),
    "4C  CIE Chromaticity", [
        "CIE 1931 2° standard observer",
        "Wavelength integration",
        "XYZ tristimulus values",
        "XY color coordinates",
        "CIE diagram",
    ], "#EF6C00", fontsize=13.2, bullet_fontsize=11.5)

box(ax, (branch_x[3], branch_y), (branch_w, branch_h),
    "4D  XEOL Light Yield", [
        "Sample/reference spectra",
        "Detector response correction",
        "X-ray attenuation correction",
        "Relative or absolute light yield",
    ], "#C62828", fontsize=13.2, bullet_fontsize=11.5)

# Branch arrows from peak box
for x in [1.96, 4.99, 8.02, 11.05]:
    ax.add_patch(FancyArrowPatch(
        (10.5835, 6.05), (x, branch_y + branch_h),
        connectionstyle="arc3,rad=0", arrowstyle="-|>",
        mutation_scale=22, linewidth=5.0, color="#CFD8DC", zorder=3
    ))
    ax.add_patch(FancyArrowPatch(
        (10.5835, 6.05), (x, branch_y + branch_h),
        connectionstyle="arc3,rad=0", arrowstyle="-|>",
        mutation_scale=20, linewidth=3.0, color="#455A64", zorder=4
    ))

# Results/export
box(ax, (0.55, 2.05), (11.90, 1.10), "5  Results and export data", [
    "Annotated spectra  •  Detected peaks table  •  Electronic transitions assignment  •  CIE chromaticity diagram   •  Judd–Ofelt parameters table", 
    "XEOL light yield  •  JSON reports  •  Publication quality PNG figures",
], "#007C91", fontsize=15.0, bullet_fontsize=12.0)

# arrows to results
for x in [1.96, 4.99, 8.02, 11.05]:
    arrow(ax, (x, branch_y), (x, 3.15), "#455A64", width=3.0)

plt.subplots_adjust(left=0.02, right=0.98, top=1.0, bottom=0.0)

svg_path = OUT_DIR / "LuminescenceLab_workflow_publication.svg"
png_path = OUT_DIR / "LuminescenceLab_workflow_publication.png"
fig.savefig(svg_path, format="svg", bbox_inches="tight")
fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
print(svg_path)
print(png_path)
