#!/usr/bin/env python
"""Detect spectral peaks and compare photon energies with Carnall energy levels.

IMPORTANT: an emission peak is a transition energy E_upper - E_lower, not
normally an absolute level energy. The script therefore compares each peak's
wavenumber with pairwise differences of levels in the database.

The included Carnall JSON is a partial starter transcription. Only explicitly
entered levels are searchable; empty/incomplete entries cannot support reliable
identification. Review all assignments against the scanned source tables.
"""
from __future__ import annotations
import argparse, json
import html
import hashlib
import importlib
import re
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from pyparsing import ParseException
from scipy.signal import find_peaks, peak_widths, savgol_filter
import matplotlib.pyplot as plt
import streamlit as st
from Judd_Ofelt.omega_parameters import (
    Inputs as JuddOfeltInputs,
    calculate as calculate_judd_ofelt,
)
from Judd_Ofelt.absorption_parameters import (
    experimental_oscillator_strength,
    fit_judd_ofelt,
    integrate_absorption_band,
    molar_absorption_from_absorbance,
)
from xeol_light_yield.apparent_light_yield import (
    calculate_absorption_corrected_light_yield,
    calculate_apparent_light_yield,
    calculate_monoenergetic_absorption_fraction,
    calculate_scintillator_equivalent_thickness,
)
from xeol_light_yield.analyze_xeol_light_yield import (
    calculate_absolute_light_yield,
    calculate_deposited_xray_energy,
    correct_spectral_response,
    generate_xeol_report,
    read_collection_efficiency,
    read_spectral_response,
    read_spectrum as read_xeol_spectrum,
    subtract_background,
)


BACKGROUND_COLORMAP_OPTIONS = {
    "Emission spectra — Inferno": "inferno",
    "Emission spectra — Magma": "magma",
    "Emission spectra — Plasma": "plasma",
    "Emission spectra — Viridis": "viridis",
    "Emission spectra — Turbo": "turbo",
    "Emission spectra — Hot": "hot",
    "Emission spectra — Cividis": "cividis",
    "Scientific comparison — Coolwarm": "coolwarm",
    "Scientific comparison — Seismic": "seismic",
    "Scientific comparison — RdYlBu": "RdYlBu",
    "Scientific comparison — Spectral": "Spectral",
    "Intensity maps — YlGnBu": "YlGnBu",
    "Intensity maps — YlOrRd": "YlOrRd",
    "Intensity maps — Purples": "Purples",
    "Intensity maps — Ocean": "ocean",
    "Intensity maps — Terrain": "terrain",
    "Intensity maps — Gist Earth": "gist_earth",
    "Specialized — Rainbow": "rainbow",
    "Specialized — HSV": "hsv",
    "Specialized — Cool": "cool",
    "Specialized — Twilight": "twilight",
    "Specialized — Twilight Shifted": "twilight_shifted",
}


def _cie_color_function(name):
    try:
        cie_color = importlib.import_module("cie_color")
        return getattr(cie_color, name)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "The CIE feature could not load its cie_color package. "
            "Confirm the cie_color folder is committed and present in the "
            "deployed app, then redeploy."
        ) from exc


def read_spectrum(path, axis="auto"):
    """Read numeric spectrum rows from whitespace/comma/semicolon text files."""
    spectrum_rows = []
    data_started = False
    with Path(path).open("r", encoding="utf-8-sig") as spectrum_file:
        for line_number, line in enumerate(spectrum_file, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = [field for field in re.split(r"[\s,;]+", line) if field]
            if len(fields) < 2:
                if data_started:
                    raise ValueError(
                        f"Expected two numeric spectrum columns on line {line_number}."
                    )
                continue
            try:
                x_value, intensity = float(fields[0]), float(fields[1])
            except ValueError as exc:
                if data_started:
                    raise ValueError(
                        f"Expected two numeric spectrum columns on line {line_number}."
                    ) from exc
                continue
            data_started = True
            spectrum_rows.append((x_value, intensity))

    df = pd.DataFrame(spectrum_rows, columns=["x", "intensity"])
    df = df.dropna().sort_values("x").drop_duplicates("x").reset_index(drop=True)
    if len(df) < 5:
        raise ValueError("Spectrum contains fewer than five valid data points.")
    x = df["x"].to_numpy(float)
    if axis == "auto":
        median_x = float(np.median(x))
        axis = "energy_ev" if median_x < 20 else (
            "wavenumber_cm1" if median_x > 2500 else "wavelength_nm")
    if axis == "wavelength_nm":
        if np.any(x <= 0): raise ValueError("Wavelengths must be positive.")
        df["wavelength_nm"] = x
        df["wavenumber_cm1"] = 1e7 / x
        label = "Wavelength (nm)"
    elif axis == "wavenumber_cm1":
        if np.any(x <= 0): raise ValueError("Wavenumbers must be positive.")
        df["wavenumber_cm1"] = x
        df["wavelength_nm"] = 1e7 / x
        label = "Wavenumber (cm$^{-1}$)"
    elif axis == "energy_ev":
        if np.any(x <= 0): raise ValueError("Photon energies must be positive.")
        df["wavenumber_cm1"] = x * 8065.544005
        df["wavelength_nm"] = 1239.841984 / x
        label = "Photon energy (eV)"
    else:
        raise ValueError(f"Unsupported axis {axis!r}")
    df.attrs["axis_label"] = label
    df.attrs["axis"] = axis
    return df


def choose_spectrum():
    """Open a native file picker when no spectrum path is supplied."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError("Pass a spectrum path; the file picker is unavailable.") from exc
    root = tk.Tk()
    root.withdraw()
    try:
        path = filedialog.askopenfilename(
            title="Choose an emission spectrum",
            filetypes=[("Spectrum data", "*.txt *.csv *.dat"), ("All files", "*.*")],
        )
    finally:
        root.destroy()
    if not path:
        raise SystemExit("No spectrum selected.")
    return Path(path)


def infer_ion_from_filename(path, database):
    """Use an ion symbol present in the filename when possible."""
    stem = Path(path).stem.lower()
    for ion in database:
        symbol = re.sub(r"3\+$", "", ion).lower()
        if symbol in stem:
            return ion
    return None


def format_state(state):
    """Format common term symbols for Matplotlib, keeping unknown labels intact."""
    match = re.fullmatch(r"(\d+)([A-Za-z])(\d+(?:/\d+)?)", str(state))
    if not match:
        return str(state)
    multiplicity, term, angular_momentum = match.groups()
    superscripts = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    subscripts = str.maketrans("0123456789/", "₀₁₂₃₄₅₆₇₈₉/")
    return f"{multiplicity.translate(superscripts)}{term}{angular_momentum.translate(subscripts)}"


def format_ion(ion):
    """Format an ion charge as a superscript for Matplotlib."""
    match = re.fullmatch(r"([A-Za-z]+)(\d+[+-])", str(ion))
    if not match:
        return str(ion)
    element, charge = match.groups()
    superscripts = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
    return f"{element}{charge.translate(superscripts)}"


def detect_peaks(df, axis="wavelength_nm", smooth_window= 9, polyorder=3,
                 prominence=0.02, distance_points=5, min_height=None):
    """Detect local maxima after optional Savitzky-Golay smoothing.

    prominence is an absolute intensity value unless --relative-prominence is
    selected in the CLI, in which case it is a fraction of the signal range.
    """
    y = df["intensity"].to_numpy(float)
    # Ensure valid odd window smaller than data length.
    win = max(5, int(smooth_window))
    if win % 2 == 0: win += 1
    if win >= len(y): win = len(y) - 1 if (len(y)-1) % 2 else len(y)-2
    win = max(5, win)
    ys = savgol_filter(y, window_length=win, polyorder=min(polyorder, win-2))
    peaks, props = find_peaks(ys, prominence=prominence, distance=max(1, int(distance_points)),
                              height=min_height)
    width_results = peak_widths(ys, peaks, rel_height=0.5) if len(peaks) else None
    widths = width_results[0] if width_results is not None else np.array([])
    # Robust estimate of high-frequency residual noise; uncertainty is approximate,
    # intended as a diagnostic rather than a formal fit-derived confidence interval.
    residual = y - ys
    noise_sigma = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    x_axis = df["x"].to_numpy(float)
    dx = float(np.median(np.diff(x_axis)))
    left_x = (np.interp(width_results[2], np.arange(len(x_axis)), x_axis)
              if width_results is not None else np.array([]))
    right_x = (np.interp(width_results[3], np.arange(len(x_axis)), x_axis)
               if width_results is not None else np.array([]))
    out = []
    for i, p in enumerate(peaks):
        row = {
            "peak_id": int(i+1),
            "x_peak": float(df.iloc[p]["x"]),
            "wavelength_nm": float(df.iloc[p]["wavelength_nm"]),
            "wavenumber_cm1": float(df.iloc[p]["wavenumber_cm1"]),
            "intensity_raw": float(y[p]),
            "intensity_smoothed": float(ys[p]),
            "prominence": float(props["prominences"][i]),
            "width_points_fwhm_approx": float(widths[i]) if len(widths) else np.nan,
            "width_x_fwhm_approx": float(widths[i] * dx) if len(widths) else np.nan,
            "integration_x1": float(left_x[i]),
            "integration_x2": float(right_x[i]),
            "integrated_area": np.nan,
            "x_uncertainty_approx": float(max(dx / 2.0, (widths[i] * dx) * noise_sigma /
                                               max(float(props["prominences"][i]), 1e-12)))
                                    if len(widths) else dx / 2.0,
            "noise_sigma_robust": float(noise_sigma),
            "peak_index": int(p),
        }
        out.append(row)
    return ys, pd.DataFrame(out)


def integrate_spectrum_interval(df, x1, x2):
    """Integrate raw intensity between x limits, interpolating at both endpoints."""
    x = df["x"].to_numpy(float)
    intensity = df["intensity"].to_numpy(float)
    if not np.isfinite(x1) or not np.isfinite(x2) or x1 >= x2:
        raise ValueError("Integration limits must be finite and x1 must be less than x2.")
    if x1 < x[0] or x2 > x[-1]:
        raise ValueError(f"Integration limits must be within {x[0]:g} and {x[-1]:g}.")
    interior = (x > x1) & (x < x2)
    integration_x = np.concatenate(([x1], x[interior], [x2]))
    integration_y = np.interp(integration_x, x, intensity)
    return float(np.trapezoid(integration_y, x=integration_x))


def build_transition_catalog(database, energy_field="observed_cm1", include_calculated=True):
    """Build transitions from explicit records or pairwise level differences."""
    transitions = []
    for ion, info in database.items():
        explicit_transitions = info.get("transitions", [])
        for reference in explicit_transitions:
            try:
                upper_energies = reference.get("upper_energies_cm1")
                if upper_energies is None:
                    upper_energies = [reference["upper_energy_cm1"]]
                upper_energies = [float(value) for value in upper_energies]
                lower_energies = [float(value) for value in reference["lower_energies_cm1"]]
                upper_state = reference["upper_state"]
                lower_state = reference["lower_state"]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid explicit transition record for {ion}: {reference!r}") from exc
            if (not all(np.isfinite(upper_energies)) or
                    not all(np.isfinite(lower_energies))):
                raise ValueError(f"Non-finite energy in explicit transition record for {ion}: {reference!r}")
            for upper_energy in dict.fromkeys(upper_energies):
                for lower_energy in dict.fromkeys(lower_energies):
                    transition_energy = upper_energy - lower_energy
                    if transition_energy <= 0:
                        raise ValueError(f"Lower level is not below upper level for {ion}: {reference!r}")
                    transitions.append({
                        "ion": ion,
                        "upper_state": upper_state,
                        "lower_state": lower_state,
                        "upper_energy_cm1": upper_energy,
                        "lower_energy_cm1": lower_energy,
                        "transition_cm1": transition_energy,
                        "energy_column": reference.get("energy_column", "explicit_transition"),
                        "upper_source_page": reference.get(
                            "upper_source_page", reference.get("source_page")
                        ),
                        "lower_source_page": reference.get(
                            "lower_source_page", reference.get("source_page")
                        ),
                        "transcription_status": reference.get("transcription_status", ""),
                    })
        if explicit_transitions:
            continue
        levels = info.get("levels", [])
        # Include observed and calculated tables separately; never mix the columns.
        fields = [energy_field]
        if include_calculated and energy_field == "observed_cm1":
            fields.append("calculated_cm1")
        for field in fields:
            available = []
            for lev in levels:
                e = lev.get(field)
                if e is None: continue
                try: e = float(e)
                except (TypeError, ValueError): continue
                if not np.isfinite(e): continue
                available.append((lev.get("state", "state?"), e, lev.get("source_page"),
                                  lev.get("transcription_status", "")))
            # Use unique rows only, preserving same-state Stark components if their energies differ.
            for (s1, e1, p1, status1), (s2, e2, p2, status2) in __import__("itertools").combinations(available, 2):
                if abs(e1-e2) < 1e-9: continue
                upper_state, lower_state = (s1, s2) if e1 > e2 else (s2, s1)
                upper_e, lower_e = max(e1, e2), min(e1, e2)
                transitions.append({
                    "ion": ion, "upper_state": upper_state, "lower_state": lower_state,
                    "upper_energy_cm1": upper_e, "lower_energy_cm1": lower_e,
                    "transition_cm1": upper_e-lower_e, "energy_column": field,
                    "upper_source_page": p1 if e1 >= e2 else p2,
                    "lower_source_page": p2 if e1 >= e2 else p1,
                    "transcription_status": "; ".join(x for x in [status1, status2] if x)
                })
    return pd.DataFrame(transitions)


def match_peaks(peaks, database, tolerance_cm1=None, max_matches=5,
                energy_field="observed_cm1", ion_filter=None, tolerance_nm=3.0):
    """Match detected peaks against transitions within a wavelength tolerance."""
    catalog = build_transition_catalog(database, energy_field=energy_field, include_calculated=True)
    if ion_filter:
        wanted = {x.strip() for x in ion_filter.split(",")}
        if "ion" in catalog:
            catalog = catalog[catalog["ion"].isin(wanted)]
        else:
            catalog = catalog.iloc[0:0]
    rows = []
    sm_peak_annotation_overrides = {
        564.829: ("4G5/2", "6H5/2"),
        608.386: ("4G5/2", "6H7/2"),
    }
    for _, peak in peaks.iterrows():
        if catalog.empty:
            row = {
                "peak_id": int(peak["peak_id"]),
                "match_rank": None,
                "status": "NO_REFERENCE_LEVELS",
                "message": "No usable structured level pairs for the selected ion(s); verify or complete the database transcription.",
            }
            if ion_filter:
                row["ion"] = ion_filter
            rows.append(row)
            continue
        observed_wavelength_nm = float(peak["wavelength_nm"])
        override_assignment = None
        if "Sm3+" in catalog["ion"].unique():
            for reference_wavelength_nm, assignment in sm_peak_annotation_overrides.items():
                if abs(observed_wavelength_nm - reference_wavelength_nm) <= 0.01:
                    override_assignment = assignment
                    break
        if override_assignment is not None:
            upper_state, lower_state = override_assignment
            observed_wavenumber_cm1 = float(peak["wavenumber_cm1"])
            rows.append({
                "peak_id": int(peak["peak_id"]),
                "match_rank": 1,
                "status": "CANDIDATE_MATCH",
                "message": "Literature peak assignment override.",
                "ion": "Sm3+",
                "upper_state": upper_state,
                "lower_state": lower_state,
                "observed_wavelength_nm": observed_wavelength_nm,
                "observed_wavenumber_cm1": observed_wavenumber_cm1,
                "reference_transition_cm1": observed_wavenumber_cm1,
                "reference_wavelength_nm": observed_wavelength_nm,
                "delta_reference_minus_observed_nm": 0.0,
                "abs_difference_nm": 0.0,
                "delta_reference_minus_observed_cm1": 0.0,
                "abs_difference_cm1": 0.0,
                "energy_column": "literature_annotation_override",
                "upper_energy_cm1": None,
                "lower_energy_cm1": None,
            })
            continue
        catalog = catalog.copy()
        catalog["delta_cm1"] = catalog["transition_cm1"] - float(peak["wavenumber_cm1"])
        catalog["abs_delta_cm1"] = catalog["delta_cm1"].abs()
        catalog["reference_wavelength_nm"] = 1e7 / catalog["transition_cm1"]
        catalog["delta_nm"] = (catalog["reference_wavelength_nm"] -
                               float(peak["wavelength_nm"]))
        catalog["abs_delta_nm"] = catalog["delta_nm"].abs()
        if tolerance_cm1 is None:
            hits = catalog[catalog["abs_delta_nm"] <= float(tolerance_nm)].sort_values("abs_delta_nm")
            nearest = catalog.nsmallest(max_matches, "abs_delta_nm")
        else:
            hits = catalog[catalog["abs_delta_cm1"] <= float(tolerance_cm1)].sort_values("abs_delta_cm1")
            nearest = catalog.nsmallest(max_matches, "abs_delta_cm1")
        if hits.empty:
            # Save nearest candidate(s) to show how far away the closest reference is.
            hits = nearest
            status = "OUTSIDE_TOLERANCE"
        else:
            hits = hits.head(max_matches)
            status = "CANDIDATE_MATCH"
        for rank, (_, tr) in enumerate(hits.iterrows(), start=1):
            rows.append({
                "peak_id": int(peak["peak_id"]), "match_rank": rank, "status": status,
                "ion": tr["ion"], "upper_state": tr["upper_state"], "lower_state": tr["lower_state"],
                "observed_wavelength_nm": float(peak["wavelength_nm"]),
                "observed_wavenumber_cm1": float(peak["wavenumber_cm1"]),
                "reference_transition_cm1": float(tr["transition_cm1"]),
                "reference_wavelength_nm": float(tr["reference_wavelength_nm"]),
                "delta_reference_minus_observed_nm": float(tr["delta_nm"]),
                "abs_difference_nm": float(tr["abs_delta_nm"]),
                "delta_reference_minus_observed_cm1": float(tr["delta_cm1"]),
                "abs_difference_cm1": float(tr["abs_delta_cm1"]),
                "energy_column": tr["energy_column"],
                "upper_source_page": tr["upper_source_page"],
                "lower_source_page": tr["lower_source_page"],
                "transcription_status": tr["transcription_status"],
            })
    return pd.DataFrame(rows), catalog


def plot_results(df, smoothed, peaks, matches, output_png, axis_label,
                 peak_label_fontsize=10, axis_label_fontsize=16,
                 background_colormap="inferno", spectrum_linewidth=1.8,
                 smoothed_signal_color="#ff5a1f", tick_label_fontsize=12,
                 show_peak_labels=True, x_axis_limits=None, show_title=True,
                 show_provisional_note=True, y_axis_limits=None,
                 dark_background=True, show_intensity_background=False,
                 label_peak_ids=None):
    x = df["x"].to_numpy(float)
    y = df["intensity"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    background_color = "#050505" if dark_background else "white"
    foreground_color = "white" if dark_background else "black"
    grid_color = "white" if dark_background else "#777777"
    experimental_color = "#ffd447" if dark_background else "#0072B2"
    line_color = smoothed_signal_color
    fig.patch.set_facecolor(background_color)
    intensity_range = float(np.ptp(y))
    display_max = float(np.max(y))
    plot_y_limits = y_axis_limits
    if y_axis_limits is not None and y_axis_limits[0] == y_axis_limits[1]:
        padding = max(abs(y_axis_limits[0]) * 0.01, 0.5)
        plot_y_limits = (
            y_axis_limits[0] - padding,
            y_axis_limits[1] + padding,
        )
    if show_intensity_background and intensity_range > 0:
        intensity_map = np.tile((y - np.min(y)) / intensity_range, (32, 1))
        x_edges = np.empty(x.size + 1)
        x_edges[1:-1] = (x[:-1] + x[1:]) / 2
        x_edges[0] = x[0] - (x[1] - x[0]) / 2
        x_edges[-1] = x[-1] + (x[-1] - x[-2]) / 2
        background_min, background_max = (
            plot_y_limits if plot_y_limits is not None else (0, display_max * 1.08)
        )
        y_edges = np.linspace(background_min, background_max, intensity_map.shape[0] + 1)
        ax.pcolormesh(x_edges, y_edges, intensity_map, shading="flat",
                      cmap=background_colormap, alpha=1.0, zorder=0)
        colorbar = fig.colorbar(
            plt.cm.ScalarMappable(cmap=background_colormap), ax=ax, pad=0.015
        )
        colorbar.set_ticks([0, 1])
        colorbar.set_ticklabels(["Min", "Max"])
        colorbar.ax.tick_params(colors=foreground_color)
    ax.set_facecolor(background_color)
    ax.plot(x, y, lw=spectrum_linewidth, alpha=0.95, color=experimental_color,
            label="Experimental spectrum")
    ax.plot(x, smoothed, lw=spectrum_linewidth, color=line_color,
            label="Smoothed signal")
    if show_peak_labels and not peaks.empty:
        ax.scatter(peaks["x_peak"], peaks["intensity_smoothed"], s=24, zorder=4,
                   marker="o", color="#F0E442" if dark_background else "#CC79A7",
                   edgecolors=foreground_color, label="Detected peaks")
        # Label each detected peak; top candidate shown only if a plausible match exists.
        for _, p in peaks.iterrows():
            if label_peak_ids is not None and int(p["peak_id"]) not in label_peak_ids:
                continue
            subset = matches[(matches["peak_id"] == p["peak_id"]) &
                             matches.get("status", pd.Series(dtype=str)).isin(
                                 ["CANDIDATE_MATCH"])]
            if not subset.empty and pd.notna(subset.iloc[0].get("ion")):
                m = subset.iloc[0]
                label = (f'{format_ion(m["ion"])} {format_state(m["upper_state"])} → '
                         f'{format_state(m["lower_state"])}\n'
                         f'Ref {m["reference_wavelength_nm"]:.1f} nm '
                         f'(Δ {m["delta_reference_minus_observed_nm"]:+.1f} nm)')
            else:
                label = f'Peak {int(p["peak_id"])}: no database match'
            label += f'\n{p["wavelength_nm"]:.1f} nm'
            label_above = p["intensity_smoothed"] <= display_max * 0.55
            offset = (0, 8) if label_above else (0, -8)
            vertical_alignment = "bottom" if label_above else "top"
            try:
                ax.annotate(label, (p["x_peak"], p["intensity_smoothed"]),
                            xytext=offset, textcoords="offset points",
                            fontsize=peak_label_fontsize, color=foreground_color, rotation=90,
                            bbox={"facecolor": "none", "edgecolor": "none", "pad": 1.5},
                            ha="center", va=vertical_alignment)
            except Exception:
                ax.annotate(
                    str(label).replace("$", ""),
                    (p["x_peak"], p["intensity_smoothed"]),
                    xytext=offset, textcoords="offset points",
                    fontsize=peak_label_fontsize, color=foreground_color, rotation=90,
                    bbox={"facecolor": "none", "edgecolor": "none", "pad": 1.5},
                    ha="center", va=vertical_alignment,
                )
    if x_axis_limits is not None:
        ax.set_xlim(*x_axis_limits)
    elif x.min() < 350 and x.max() > 900 and "Wavelength" in axis_label:
        ax.set_xlim(350, 900)
    if plot_y_limits is not None:
        ax.set_ylim(*plot_y_limits)
    ax.set_xlabel(axis_label, fontsize=axis_label_fontsize)
    ax.set_ylabel("Intensity (a.u.)", fontsize=axis_label_fontsize)
    if show_title:
        title = ("Emission spectrum with peak and electronic transition labels"
                 if show_peak_labels else "Emission spectrum with detected peaks")
        ax.set_title(title, color=foreground_color)
    ax.tick_params(colors=foreground_color, labelsize=tick_label_fontsize)
    for spine in ax.spines.values():
        spine.set_color(foreground_color)
    ax.xaxis.label.set_color(foreground_color)
    ax.yaxis.label.set_color(foreground_color)
    ax.grid(color=grid_color, alpha=0.2)
    if show_peak_labels:
        def legend_overlap_score(location):
            candidate = ax.legend(
                facecolor="none", edgecolor="none", framealpha=0,
                labelcolor=foreground_color, loc=location,
            )
            fig.canvas.draw()
            renderer = getattr(fig.canvas, "get_renderer", lambda: None)()
            if renderer is None:
                renderer = getattr(fig, "_cachedRenderer", None)
            if renderer is None:
                candidate.remove()
                return 0
            legend_box = candidate.get_window_extent(renderer)

            def contains(display_x, display_y):
                return (
                    legend_box.x0 <= display_x <= legend_box.x1
                    and legend_box.y0 <= display_y <= legend_box.y1
                )

            score = 0
            if peaks is not None and not peaks.empty:
                peak_positions = ax.transData.transform(
                    np.column_stack((
                        peaks["x_peak"].to_numpy(float),
                        peaks["intensity_smoothed"].to_numpy(float),
                    ))
                )
                score += 10 * sum(
                    contains(point_x, point_y)
                    for point_x, point_y in peak_positions
                )

            for signal_y in (y, smoothed):
                signal_positions = ax.transData.transform(
                    np.column_stack((x, signal_y))
                )
                score += sum(
                    contains(point_x, point_y)
                    for point_x, point_y in signal_positions[::max(1, len(x) // 300)]
                )

            for text in ax.texts:
                text_box = text.get_window_extent(renderer)
                if legend_box.overlaps(text_box):
                    score += 10

            candidate.remove()
            return score

        left_score = legend_overlap_score("upper left")
        right_score = legend_overlap_score("upper right")
        legend_location = "upper right" if right_score <= left_score else "upper left"
        ax.legend(
            facecolor="none", edgecolor="none", framealpha=0,
            labelcolor=foreground_color, loc=legend_location,
        )
    transcription_status = matches.get("transcription_status", pd.Series(dtype=str)).fillna("").astype(str)
    if (show_provisional_note and
            transcription_status.str.contains("provisional", case=False).any()):
        fig.text(0.5, 0.015, "Provisional database transcription; verify before scientific use.",
                 ha="center", fontsize=8, color=foreground_color)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(output_png, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_spectrum_comparison(
    spectra,
    mode,
    output_png,
    axis_label,
    linewidth=1.8,
    show_scan_labels=True,
    x_axis_limits=None,
    y_axis_limits=None,
    x_label_fontsize=16,
    y_label_fontsize=16,
    x_tick_fontsize=12,
    y_tick_fontsize=12,
    legend_fontsize=10,
    dark_background=True,
    show_intensity_background=False,
    background_colormap="inferno",
):
    """Plot independent scans as an overlay or in vertically stacked axes."""
    if not spectra:
        raise ValueError("Upload at least one spectrum to plot.")
    if mode not in {"Overlay", "Stacked"}:
        raise ValueError(f"Unsupported comparison layout {mode!r}.")

    color_palette = plt.get_cmap("tab20" if dark_background else "tab10")
    figure_width_inches = 7.0
    if mode == "Overlay":
        fig, ax = plt.subplots(figsize=(figure_width_inches, 4.5))
        axes = [ax]
    else:
        fig, axes_array = plt.subplots(
            len(spectra),
            1,
            figsize=(figure_width_inches, max(4.5, 2.25 * len(spectra))),
            sharex=True,
            squeeze=False,
        )
        axes = list(axes_array[:, 0])

    background_color = "#050505" if dark_background else "white"
    foreground_color = "white" if dark_background else "black"
    fig.patch.set_facecolor(background_color)
    all_intensities = np.concatenate([
        spectrum["intensity"].to_numpy(float) for _, spectrum in spectra
    ])
    intensity_min = float(np.min(all_intensities))
    intensity_range = float(np.ptp(all_intensities))
    intensity_max = float(np.max(all_intensities))
    if intensity_range == 0:
        intensity_range = 1.0
    plot_y_min, plot_y_max = (
        y_axis_limits
        if y_axis_limits is not None
        else (intensity_min, intensity_max)
    )
    if plot_y_min == plot_y_max:
        padding = max(abs(plot_y_min) * 0.01, 0.5)
        plot_y_min -= padding
        plot_y_max += padding
    for index, (name, spectrum) in enumerate(spectra):
        ax = axes[0] if mode == "Overlay" else axes[index]
        ax.set_facecolor(background_color)
        x_values = spectrum["x"].to_numpy(float)
        y_values = spectrum["intensity"].to_numpy(float)
        if show_intensity_background:
            x_edges = np.empty(x_values.size + 1)
            x_edges[1:-1] = (x_values[:-1] + x_values[1:]) / 2
            x_edges[0] = x_values[0] - (x_values[1] - x_values[0]) / 2
            x_edges[-1] = x_values[-1] + (x_values[-1] - x_values[-2]) / 2
            intensity_map = np.tile(
                (y_values - intensity_min) / intensity_range, (32, 1)
            )
            y_edges = np.linspace(plot_y_min, plot_y_max, 33)
            ax.pcolormesh(
                x_edges,
                y_edges,
                intensity_map,
                shading="flat",
                cmap=background_colormap,
                alpha=0.3,
                zorder=0,
            )
        ax.plot(
            x_values,
            y_values,
            color=color_palette(index % (20 if dark_background else 10)),
            linewidth=linewidth,
            label=name,
        )
        ax.tick_params(
            axis="x", colors=foreground_color, labelsize=x_tick_fontsize
        )
        ax.tick_params(
            axis="y", colors=foreground_color, labelsize=y_tick_fontsize
        )
        ax.grid(color=foreground_color, alpha=0.18)
        for spine in ax.spines.values():
            spine.set_color(foreground_color)
        ax.yaxis.label.set_color(foreground_color)
        if mode == "Stacked":
            ax.set_ylabel(
                name if show_scan_labels else "Intensity (a.u.)",
                color=foreground_color,
                fontsize=legend_fontsize if show_scan_labels else y_label_fontsize,
            )
        if x_axis_limits is not None:
            ax.set_xlim(*x_axis_limits)
        if y_axis_limits is not None:
            ax.set_ylim(*y_axis_limits)

    if show_intensity_background:
        colorbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
        colorbar = fig.colorbar(
            plt.cm.ScalarMappable(
                norm=plt.Normalize(vmin=intensity_min, vmax=intensity_min + intensity_range),
                cmap=background_colormap,
            ),
            cax=colorbar_ax,
        )
        colorbar.ax.tick_params(colors=foreground_color)

    if mode == "Overlay":
        axes[0].set_ylabel(
            "Intensity (a.u.)",
            color=foreground_color,
            fontsize=y_label_fontsize,
        )
        if show_scan_labels:
            axes[0].legend(
                facecolor="none",
                edgecolor="none",
                framealpha=0,
                labelcolor=foreground_color,
                loc="best",
                fontsize=legend_fontsize,
            )
    else:
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel(
        axis_label, color=foreground_color, fontsize=x_label_fontsize
    )

    if show_intensity_background:
        fig.subplots_adjust(left=0.12, right=0.88, bottom=0.12, top=0.96, hspace=0.12)
    else:
        fig.tight_layout()
    fig.savefig(
        output_png,
        dpi=300,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
    )
    plt.close(fig)


def render_apparent_xeol_yield(
    uploaded_file,
    spectrum_df,
    spectrum_axis,
    spectrum_identity,
):
    """Render reference-based relative and X-ray attenuation-corrected yield."""
    with st.expander(
        "Relative XEOL light yield (reference method)",
        key="relative_xeol_section",
    ):
        st.markdown(
            r"""
            $$
            LY_a(s)=LY_{\mathrm{ref}}
            \frac{\displaystyle\int I_s(\lambda)D(\lambda)\,d\lambda}
                 {\displaystyle\int I_{\mathrm{ref}}(\lambda)D(\lambda)\,d\lambda}
            $$
            Upload the sample spectrum currently open in the app and a reference
            measured with comparable X-ray fluence, collection geometry, and
            detector settings. The output is on the reference's photons/MeV scale;
            it is an absolute-scale value only when the entered reference yield
            is traceable.
            """
        )
        reference_upload = st.file_uploader(
            "Reference phosphor spectrum",
            type=["txt", "csv", "dat"],
            key=f"apparent_reference_{spectrum_identity}",
            help="Use the same spectral axis and comparable measurement conditions as the sample.",
        )
        sample_background_upload = st.file_uploader(
            "Optional sample background spectrum",
            type=["txt", "csv", "dat"],
            key=f"apparent_sample_background_{spectrum_identity}",
            help="Measure with matching settings; the background must cover the sample wavelength range.",
        )
        reference_background_upload = st.file_uploader(
            "Optional reference background spectrum",
            type=["txt", "csv", "dat"],
            key=f"apparent_reference_background_{spectrum_identity}",
            help="Measure with matching settings; the background must cover the reference wavelength range.",
        )
        reference_light_yield = st.number_input(
            "Reference light yield (photons/MeV)",
            min_value=0.0,
            value=0.0,
            format="%.6g",
            key=f"apparent_reference_yield_{spectrum_identity}",
        )
        reference_status = st.selectbox(
            "Reference-value status",
            ["Certified/traceable absolute value", "Approximate or relative value"],
            key=f"apparent_reference_status_{spectrum_identity}",
        )
        reference_source = st.text_input(
            "Reference yield source (certificate or citation)",
            key=f"apparent_reference_source_{spectrum_identity}",
        )

        detector_mode = st.radio(
            "Detector-response handling",
            [
                "Upload D(λ) correction multiplier",
                "Both spectra already corrected (D = 1)",
                "No correction available (uncorrected ratio)",
            ],
            key=f"apparent_detector_mode_{spectrum_identity}",
            help=(
                "Upload a wavelength_nm, correction_multiplier table only if "
                "the spectra have not already been corrected with that function."
            ),
        )
        detector_upload = None
        if detector_mode == "Upload D(λ) correction multiplier":
            detector_upload = st.file_uploader(
                "Detector correction curve D(λ) CSV",
                type=["txt", "csv", "dat"],
                key=f"apparent_detector_curve_{spectrum_identity}",
                help="Two columns: wavelength in nm and a positive multiplicative correction factor.",
            )
        elif detector_mode == "No correction available (uncorrected ratio)":
            st.warning(
                "This ratio is not corrected for wavelength-dependent detector "
                "response and may be biased when the spectra have different shapes."
            )

        apply_absorption_correction = st.checkbox(
            "Calculate X-ray-attenuation-corrected relative XEOL light yield",
            key=f"apparent_apply_absorption_{spectrum_identity}",
        )
        absorption_method = None
        absorption_inputs: dict[str, float] = {}
        if apply_absorption_correction:
            st.image(
                Path(__file__).resolve().parent / "assets" / "xae_correction_equation.png",
                width=520,
            )
            absorption_method = st.radio(
                "X-ray attenuation input",
                [
                    "Enter sample/reference attenuation fractions",
                    "Estimate from monochromatic μ and path length",
                ],
                key=f"apparent_absorption_method_{spectrum_identity}",
                help=(
                    "For a polychromatic beam, enter energy-weighted attenuation "
                    "fractions calculated from its spectrum and material coefficients."
                ),
            )
            sample_column, reference_column = st.columns(2)
            if absorption_method == "Enter sample/reference attenuation fractions":
                absorption_inputs["sample_fraction"] = sample_column.number_input(
                    "Sample X-ray attenuation fraction",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.0,
                    format="%.6f",
                    key=f"apparent_sample_fraction_{spectrum_identity}",
                    help="Fraction of incident primary X-rays attenuated in the sample.",
                )
                absorption_inputs["reference_fraction"] = reference_column.number_input(
                    "Reference X-ray attenuation fraction",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.0,
                    format="%.6f",
                    key=f"apparent_reference_fraction_{spectrum_identity}",
                    help="Fraction of incident primary X-rays attenuated in the reference.",
                )
            else:
                absorption_inputs["sample_mu"] = sample_column.number_input(
                    "Sample linear attenuation coefficient (cm⁻¹)",
                    min_value=0.0,
                    value=0.0,
                    key=f"apparent_sample_mu_{spectrum_identity}",
                )
                absorption_inputs["sample_path_mm"] = sample_column.number_input(
                    "Sample X-ray path length (mm)",
                    min_value=0.0,
                    value=0.0,
                    key=f"apparent_sample_path_{spectrum_identity}",
                )
                absorption_inputs["reference_mu"] = reference_column.number_input(
                    "Reference linear attenuation coefficient (cm⁻¹)",
                    min_value=0.0,
                    value=0.0,
                    key=f"apparent_reference_mu_{spectrum_identity}",
                )
                absorption_inputs["reference_path_mm"] = reference_column.number_input(
                    "Reference X-ray path length (mm)",
                    min_value=0.0,
                    value=0.0,
                    key=f"apparent_reference_path_{spectrum_identity}",
                )
                st.caption(
                    "This monochromatic, normal-incidence Beer–Lambert estimate "
                    "is primary-beam attenuation, not deposited-energy fraction."
                )

        calculate_set = st.checkbox(
            "Calculate the SI scintillator-equivalent thickness (SET) for a composite layer",
            key=f"apparent_calculate_set_{spectrum_identity}",
        )
        set_inputs: dict[str, float] = {}
        if calculate_set:
            set_columns = st.columns(4)
            set_inputs["total_thickness_mm"] = set_columns[0].number_input(
                "Total layer thickness h (mm)",
                min_value=0.0,
                value=0.0,
                key=f"apparent_set_h_{spectrum_identity}",
            )
            set_inputs["mass_fraction"] = set_columns[1].number_input(
                "Scintillator mass fraction wₛ",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                key=f"apparent_set_ws_{spectrum_identity}",
            )
            set_inputs["scintillator_density_g_cm3"] = set_columns[2].number_input(
                "Scintillator density ρₛ (g/cm³)",
                min_value=0.0,
                value=0.0,
                key=f"apparent_set_rhos_{spectrum_identity}",
            )
            set_inputs["matrix_density_g_cm3"] = set_columns[3].number_input(
                "Matrix density ρₚ (g/cm³)",
                min_value=0.0,
                value=0.0,
                key=f"apparent_set_rhop_{spectrum_identity}",
            )
            st.caption(
                "The SET equation follows the Supporting Information and returns "
                "d in the same length unit as h."
            )

        calculate_button_columns = st.columns([1, 2, 1])
        calculate_clicked = calculate_button_columns[1].button(
            "Calculate relative light yield",
            key=f"apparent_calculate_{spectrum_identity}",
            type="primary",
            use_container_width=True,
        )
        calculation_inputs = {
            "reference_light_yield_photons_per_mev": reference_light_yield,
            "reference_status": reference_status,
            "reference_source": reference_source,
            "detector_mode": detector_mode,
            "apply_absorption_correction": apply_absorption_correction,
            "absorption_method": absorption_method,
            "absorption_inputs": absorption_inputs,
            "calculate_set": calculate_set,
            "set_inputs": set_inputs,
            "spectrum_axis": spectrum_axis,
        }
        request_hash = hashlib.sha256(
            json.dumps(calculation_inputs, sort_keys=True).encode("utf-8")
        )
        for uploaded_item in (
            uploaded_file,
            reference_upload,
            sample_background_upload,
            reference_background_upload,
            detector_upload,
        ):
            if uploaded_item is not None:
                request_hash.update(uploaded_item.getvalue())
        request_fingerprint = request_hash.hexdigest()
        result_state_key = f"apparent_xeol_result_{spectrum_identity}"
        cached_result = st.session_state.get(result_state_key)

        if calculate_clicked and not reference_upload:
            st.error("Upload a reference phosphor spectrum.")
            return
        if calculate_clicked and reference_light_yield <= 0:
            st.error("Enter a positive reference light yield.")
            return
        if (
            calculate_clicked
            and reference_status == "Certified/traceable absolute value"
            and not reference_source.strip()
        ):
            st.error("Provide the certificate or citation for the reference yield.")
            return
        if calculate_clicked and detector_mode == "Upload D(λ) correction multiplier" and not detector_upload:
            st.error("Upload the detector correction curve or select another correction mode.")
            return
        if calculate_clicked and apply_absorption_correction:
            if absorption_method == "Enter sample/reference attenuation fractions":
                if any(
                    value <= 0 or value > 1
                    for value in absorption_inputs.values()
                ):
                    st.error("Both attenuation fractions must be greater than 0 and at most 1.")
                    return
            elif any(value <= 0 for value in absorption_inputs.values()):
                st.error("Both attenuation coefficients and path lengths must be positive.")
                return
        if calculate_clicked and calculate_set and (
            set_inputs["total_thickness_mm"] <= 0
            or set_inputs["scintillator_density_g_cm3"] <= 0
            or set_inputs["matrix_density_g_cm3"] <= 0
        ):
            st.error("Enter positive layer thickness and component densities.")
            return
        if not calculate_clicked and (
            not cached_result
            or cached_result["request_fingerprint"] != request_fingerprint
        ):
            st.caption(
                "Upload a reference and enter the required values, then calculate "
                "the apparent yield."
            )
            return

        if calculate_clicked:
            try:
                with tempfile.TemporaryDirectory() as temporary_directory:
                    temporary_path = Path(temporary_directory)
                    reference_path = temporary_path / Path(reference_upload.name).name
                    reference_path.write_bytes(reference_upload.getvalue())
                    reference_df = read_spectrum(reference_path, spectrum_axis)
                    sample_spectrum = [
                        (float(row.wavelength_nm), float(row.intensity))
                        for row in spectrum_df.itertuples()
                    ]
                    reference_spectrum = [
                        (float(row.wavelength_nm), float(row.intensity))
                        for row in reference_df.itertuples()
                    ]
                    background_paths: dict[str, str] = {}
                    for label, background_upload, spectrum in (
                        ("sample", sample_background_upload, sample_spectrum),
                        ("reference", reference_background_upload, reference_spectrum),
                    ):
                        if background_upload:
                            background_path = temporary_path / (
                                f"{label}_{Path(background_upload.name).name}"
                            )
                            background_path.write_bytes(background_upload.getvalue())
                            background_df = read_spectrum(
                                background_path, spectrum_axis
                            )
                            background_spectrum = [
                                (float(row.wavelength_nm), float(row.intensity))
                                for row in background_df.itertuples()
                            ]
                            corrected_spectrum = subtract_background(
                                spectrum, background_spectrum
                            )
                            if label == "sample":
                                sample_spectrum = corrected_spectrum
                            else:
                                reference_spectrum = corrected_spectrum
                            background_paths[label] = Path(
                                background_upload.name
                            ).name

                    detector_correction = None
                    if detector_upload:
                        detector_path = temporary_path / Path(detector_upload.name).name
                        detector_path.write_bytes(detector_upload.getvalue())
                        detector_df = read_spectrum(detector_path, "wavelength_nm")
                        detector_correction = [
                            (float(row.wavelength_nm), float(row.intensity))
                            for row in detector_df.itertuples()
                        ]

                    results = calculate_apparent_light_yield(
                        sample_spectrum,
                        reference_spectrum,
                        reference_light_yield,
                        detector_correction,
                    )
                    if apply_absorption_correction:
                        if absorption_method == "Enter sample/reference attenuation fractions":
                            sample_fraction = absorption_inputs["sample_fraction"]
                            reference_fraction = absorption_inputs["reference_fraction"]
                        else:
                            sample_fraction = calculate_monoenergetic_absorption_fraction(
                                absorption_inputs["sample_mu"],
                                absorption_inputs["sample_path_mm"],
                            )
                            reference_fraction = calculate_monoenergetic_absorption_fraction(
                                absorption_inputs["reference_mu"],
                                absorption_inputs["reference_path_mm"],
                            )
                        results["sample_xray_attenuation_fraction"] = sample_fraction
                        results["reference_xray_attenuation_fraction"] = reference_fraction
                        results["xray_attenuation_corrected_light_yield_photons_per_mev"] = (
                            calculate_absorption_corrected_light_yield(
                                results["apparent_light_yield_photons_per_mev"],
                                sample_fraction,
                                reference_fraction,
                            )
                        )
                    if calculate_set:
                        results["scintillator_equivalent_thickness_mm"] = (
                            calculate_scintillator_equivalent_thickness(
                                set_inputs["total_thickness_mm"],
                                set_inputs["mass_fraction"],
                                set_inputs["scintillator_density_g_cm3"],
                                set_inputs["matrix_density_g_cm3"],
                            )
                        )

                    report = {
                        "method": (
                            "Reference-based apparent light yield from the ratio of "
                            "detector-weighted integrated emission spectra."
                        ),
                        "sample_spectrum_file": Path(uploaded_file.name).name,
                        "reference": {
                            "spectrum_file": Path(reference_upload.name).name,
                            "light_yield_photons_per_MeV": reference_light_yield,
                            "value_status": reference_status,
                            "source": reference_source.strip(),
                        },
                        "background_files": background_paths,
                        "detector_response": {
                            "handling": detector_mode,
                            "correction_file": (
                                Path(detector_upload.name).name if detector_upload else None
                            ),
                        },
                        "absorption_correction": {
                            "method": absorption_method,
                            "inputs": absorption_inputs,
                        },
                        "scintillator_equivalent_thickness_inputs": set_inputs,
                        "results": results,
                        "assumptions_and_limits": [
                            "Sample and reference must have comparable X-ray fluence, collection geometry, and acquisition settings.",
                            "When acquisition settings differ, normalize sample and reference signals to equivalent X-ray exposure before analysis.",
                            "The detector correction is a multiplicative function applied to both spectra; do not apply it a second time to pre-corrected data.",
                            "Spectra are linearly interpolated and integrated only over their shared wavelength range; calibration extrapolation is not allowed.",
                            "X-ray attenuation correction normalizes both sample and reference attenuation fractions and does not correct optical transport or independently determine deposited energy.",
                            "The monochromatic attenuation estimate assumes a homogeneous layer and a normal-incidence primary beam; use energy-weighted attenuation fractions for a polychromatic beam.",
                            "The scintillator-equivalent thickness uses the mass-fraction/density equation in the Supporting Information.",
                            "The yield inherits absolute units only when the reference light yield is traceable.",
                        ],
                    }
                    report_bytes = (
                        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
                    ).encode("utf-8")
                    st.session_state[result_state_key] = {
                        "request_fingerprint": request_fingerprint,
                        "results": results,
                        "report_bytes": report_bytes,
                    }
                    cached_result = st.session_state[result_state_key]
            except (OSError, ValueError, pd.errors.ParserError) as exc:
                st.error(f"Could not calculate apparent XEOL light yield: {exc}")
                return

        results = cached_result["results"]
        if (
            reference_status == "Certified/traceable absolute value"
            and detector_mode != "No correction available (uncorrected ratio)"
        ):
            yield_label = "Apparent light yield"
            yield_badge = "Traceable reference scale"
        elif reference_status == "Certified/traceable absolute value":
            yield_label = "Uncorrected apparent yield"
            yield_badge = "Traceable reference • no response correction"
        else:
            yield_label = "Reference-scaled apparent light yield"
            yield_badge = "Reference-scaled • not absolute"

        yield_value = float(results["apparent_light_yield_photons_per_mev"])
        if abs(yield_value) >= 1000:
            yield_value_text = f"{yield_value:,.1f}"
        elif abs(yield_value) >= 1:
            yield_value_text = f"{yield_value:,.4g}"
        else:
            yield_value_text = f"{yield_value:.4g}"

        st.markdown(
            f"""
            <div class="yield-hero">
              <div class="yield-hero-kicker">Primary result</div>
              <div class="yield-hero-label">{html.escape(yield_label)}</div>
              <div class="yield-hero-value-row">
                <span class="yield-hero-value">{html.escape(yield_value_text)}</span>
                <span class="yield-hero-unit">photons/MeV</span>
              </div>
              <span class="yield-hero-badge">{html.escape(yield_badge)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if (
            reference_status == "Certified/traceable absolute value"
            and detector_mode != "No correction available (uncorrected ratio)"
        ):
            st.success("Apparent light yield calculated on the supplied reference scale.")
        elif reference_status == "Certified/traceable absolute value":
            st.warning(
                "The reference is traceable, but no detector-response correction "
                "was applied; this apparent yield may be wavelength-response biased."
            )
        else:
            st.warning(
                "The reference is approximate or relative; this result is not an "
                "absolute light yield."
            )

        signal_columns = st.columns(3)
        signal_columns[0].metric(
            "Integrated sample signal",
            f"{results['sample_integrated_signal']:.6g}",
        )
        signal_columns[1].metric(
            "Integrated reference signal",
            f"{results['reference_integrated_signal']:.6g}",
        )
        signal_columns[2].metric(
            "Shared wavelength range",
            f"{results['wavelength_min_nm']:g}-{results['wavelength_max_nm']:g} nm",
        )
        corrected_yield = results.get(
            "xray_attenuation_corrected_light_yield_photons_per_mev"
        )
        if corrected_yield is not None:
            st.metric(
                "X-ray-attenuation-corrected XEOL light yield (photons/MeV)",
                f"{corrected_yield:.6g}",
            )
        set_thickness = results.get("scintillator_equivalent_thickness_mm")
        if set_thickness is not None:
            st.metric(
                "Scintillator-equivalent thickness d",
                f"{set_thickness:.6g} mm",
            )
        st.download_button(
            "Download apparent light-yield report (JSON)",
            cached_result["report_bytes"],
            file_name="apparent_xeol_light_yield_report.json",
            mime="application/json",
            key=f"apparent_report_download_{spectrum_identity}",
        )


def render_absolute_xeol_yield(
    uploaded_file,
    spectrum_df,
    spectrum_axis,
    spectrum_identity,
):
    """Render and calculate XEOL yield when a full absolute calibration is supplied."""
    with st.expander(
        "Absolute XEOL light yield (photons/keV deposited)",
        key="absolute_xeol_section",
    ):
        st.warning(
            "The QEPro wavelength certificate calibrates wavelength only. "
            "Absolute yield also requires a separate complete-chain radiometric "
            "response (W/nm per count/s), a defensible collection efficiency, "
            "and a deposited-energy estimate. Do not use the wavelength "
            "certificate as the radiometric response."
        )
        st.write(
            "This uses the spectral-response approach adapted from de Haas, "
            "Dorenbos, and van Eijk (2005); it does not apply their PMT-specific "
            "quantum-efficiency or reflectivity corrections."
        )
        response_upload = st.file_uploader(
            "Absolute spectral response CSV",
            type=["csv", "txt"],
            key=f"xeol_response_{spectrum_identity}",
            help=(
                "Required columns: wavelength_nm and "
                "watts_per_nm_per_count_rate. Values must calibrate the full "
                "optical chain, not just wavelength or relative response."
            ),
        )
        background_upload = st.file_uploader(
            "Optional matching background spectrum",
            type=["txt", "csv", "dat"],
            key=f"xeol_background_{spectrum_identity}",
            help="Use the same acquisition settings; the background must cover the measured wavelength range.",
        )

        signal_basis = st.selectbox(
            "QEPro signal units",
            ["Counts per integration", "Counts per second"],
            key=f"xeol_signal_basis_{spectrum_identity}",
            help="Choose the units in the uploaded spectrum; scan averaging is not multiplied into exposure time automatically.",
        )
        integration_time_s = None
        if signal_basis == "Counts per integration":
            integration_time_s = st.number_input(
                "QEPro integration time (s)",
                min_value=0.0,
                value=0.0,
                key=f"xeol_integration_{spectrum_identity}",
                help="Enter the integration duration corresponding to the uploaded counts.",
            )
        exposure_time_s = st.number_input(
            "Actual X-ray beam-on duration for this spectrum (s)",
            min_value=0.0,
            value=0.0,
            key=f"xeol_exposure_{spectrum_identity}",
            help="Enter actual exposure duration; do not infer it by multiplying integration time by scans.",
        )

        column_left, column_right = st.columns(2)
        incident_flux = column_left.number_input(
            "Incident X-ray flux (photons/s)",
            min_value=0.0,
            value=0.0,
            format="%.6g",
            key=f"xeol_flux_{spectrum_identity}",
        )
        xray_energy_kev = column_right.number_input(
            "X-ray photon energy (keV)",
            min_value=0.0,
            value=0.0,
            format="%.6g",
            key=f"xeol_xray_energy_{spectrum_identity}",
        )
        deposited_fraction = st.number_input(
            "Estimated fraction of incident X-ray energy deposited in sample",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            format="%.6f",
            key=f"xeol_deposited_fraction_{spectrum_identity}",
            help="Supply a justified energy-deposition fraction; this is not inferred from primary-beam attenuation.",
        )

        collection_mode = st.selectbox(
            "Collection-efficiency correction",
            ["Single wavelength-independent fraction", "Wavelength-dependent CSV"],
            key=f"xeol_collection_mode_{spectrum_identity}",
        )
        collection_efficiency: float | list[tuple[float, float]] = 0.0
        collection_upload = None
        if collection_mode == "Single wavelength-independent fraction":
            collection_efficiency = st.number_input(
                "Fraction of emitted photons represented at calibrated detector (0 < η ≤ 1)",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                format="%.6f",
                key=f"xeol_collection_scalar_{spectrum_identity}",
                help="This is separate from the response calibration; avoid correcting the same optical losses twice.",
            )
        else:
            collection_upload = st.file_uploader(
                "Collection efficiency CSV",
                type=["csv", "txt"],
                key=f"xeol_collection_curve_{spectrum_identity}",
                help="Required columns: wavelength_nm and collection_efficiency (fractions from 0 to 1).",
            )

        st.markdown("**Sample and calibration metadata**")
        metadata_left, metadata_right = st.columns(2)
        sample_composition = metadata_left.text_input(
            "Sample composition",
            key=f"xeol_composition_{spectrum_identity}",
        )
        sample_thickness_mm = metadata_right.number_input(
            "Sample thickness (mm)",
            min_value=0.0,
            value=0.0,
            key=f"xeol_thickness_{spectrum_identity}",
        )
        collection_geometry = st.text_input(
            "Collection geometry (describe sample, fiber, optics, and path)",
            key=f"xeol_geometry_{spectrum_identity}",
        )
        radiometric_calibration_id = st.text_input(
            "Absolute radiometric calibration identifier",
            key=f"xeol_radiometric_id_{spectrum_identity}",
            help="Identifier for the separate absolute response calibration, not the QEPro wavelength certificate.",
        )
        wavelength_calibration_id = st.text_input(
            "QEPro wavelength-certificate identifier (optional)",
            key=f"xeol_wavelength_id_{spectrum_identity}",
        )
        include_uncertainties = st.checkbox(
            "Enter relative standard uncertainties (%)",
            value=False,
            key=f"xeol_include_uncertainties_{spectrum_identity}",
            help="If enabled, enter all five values for independent uncertainties in response, collection efficiency, flux, X-ray energy, and deposited fraction.",
        )
        uncertainty_inputs: dict[str, str] = {}
        if include_uncertainties:
            st.caption(
                "Enter one-standard-deviation relative uncertainties as percentages."
            )
            uncertainty_columns = st.columns(5)
            uncertainty_labels = {
                "absolute spectral response": "Response (%)",
                "collection efficiency": "Collection (%)",
                "incident flux": "Flux (%)",
                "X-ray energy": "X-ray energy (%)",
                "deposited fraction": "Deposited fraction (%)",
            }
            for column, (name, label) in zip(
                uncertainty_columns, uncertainty_labels.items()
            ):
                uncertainty_inputs[name] = column.text_input(
                    label,
                    key=f"xeol_uncertainty_{name}_{spectrum_identity}",
                    help="Required when uncertainty calculation is selected.",
                )

        calculate_clicked = st.button(
            "Calculate absolute light yield",
            key=f"xeol_calculate_{spectrum_identity}",
            type="primary",
        )
        calculation_inputs = {
            "signal_basis": signal_basis,
            "integration_time_s": integration_time_s,
            "exposure_time_s": exposure_time_s,
            "incident_flux": incident_flux,
            "xray_energy_kev": xray_energy_kev,
            "deposited_fraction": deposited_fraction,
            "collection_efficiency": collection_efficiency,
            "collection_mode": collection_mode,
            "sample_composition": sample_composition,
            "sample_thickness_mm": sample_thickness_mm,
            "collection_geometry": collection_geometry,
            "radiometric_calibration_id": radiometric_calibration_id,
            "wavelength_calibration_id": wavelength_calibration_id,
            "uncertainty_inputs": uncertainty_inputs,
        }
        request_hash = hashlib.sha256(
            json.dumps(calculation_inputs, sort_keys=True).encode("utf-8")
        )
        for uploaded_item in (
            uploaded_file,
            response_upload,
            background_upload,
            collection_upload,
        ):
            if uploaded_item is not None:
                request_hash.update(uploaded_item.getvalue())
        request_fingerprint = request_hash.hexdigest()
        result_state_key = f"xeol_result_{spectrum_identity}"
        cached_result = st.session_state.get(result_state_key)

        required_text = {
            "sample composition": sample_composition,
            "collection geometry": collection_geometry,
            "absolute radiometric calibration identifier": radiometric_calibration_id,
        }
        missing_text = [name for name, value in required_text.items() if not value.strip()]
        if calculate_clicked and missing_text:
            st.error("Enter the following required metadata: " + ", ".join(missing_text) + ".")
            return
        if calculate_clicked and not response_upload:
            st.error(
                "Upload an absolute spectral-response table. A wavelength-only "
                "QEPro certificate is not sufficient."
            )
            return
        positive_inputs = {
            "actual beam-on duration": exposure_time_s,
            "incident X-ray flux": incident_flux,
            "X-ray photon energy": xray_energy_kev,
            "deposited fraction": deposited_fraction,
            "sample thickness": sample_thickness_mm,
        }
        if integration_time_s is not None:
            positive_inputs["integration time"] = integration_time_s
        if calculate_clicked and (
            any(value <= 0 for value in positive_inputs.values())
            or deposited_fraction > 1
        ):
            st.error("All acquisition and sample inputs must be greater than zero.")
            return
        if calculate_clicked and collection_mode == "Wavelength-dependent CSV" and not collection_upload:
            st.error("Upload the wavelength-dependent collection-efficiency CSV.")
            return
        uncertainties_percent: dict[str, float | None] = {
            "absolute spectral response": None,
            "collection efficiency": None,
            "incident flux": None,
            "X-ray energy": None,
            "deposited fraction": None,
        }
        if calculate_clicked and include_uncertainties:
            try:
                uncertainties_percent = {
                    name: float(value.strip())
                    for name, value in uncertainty_inputs.items()
                }
                if any(
                    not np.isfinite(value) or value < 0
                    for value in uncertainties_percent.values()
                    if value is not None
                ):
                    raise ValueError
            except ValueError:
                st.error(
                    "Enter a finite, non-negative percentage for each of the "
                    "five uncertainty inputs."
                )
                return
        if not calculate_clicked and (
            not cached_result
            or cached_result["request_fingerprint"] != request_fingerprint
        ):
            st.caption(
                "No current absolute result. Supply valid calibration and "
                "measurement inputs, then calculate the yield."
            )
            return

        if calculate_clicked:
            try:
                with tempfile.TemporaryDirectory() as temporary_directory:
                    temporary_path = Path(temporary_directory)
                    spectrum_path = temporary_path / Path(uploaded_file.name).name
                    response_path = temporary_path / Path(response_upload.name).name
                    spectrum_path.write_bytes(uploaded_file.getvalue())
                    response_path.write_bytes(response_upload.getvalue())
                    spectrum = [
                        (float(wavelength), float(signal))
                        for wavelength, signal in zip(
                            spectrum_df["wavelength_nm"],
                            spectrum_df["intensity"],
                        )
                    ]
                    background_path = None
                    if background_upload:
                        background_path = temporary_path / Path(background_upload.name).name
                        background_path.write_bytes(background_upload.getvalue())
                        background = read_xeol_spectrum(background_path, spectrum_axis)
                        background_values = [
                            (float(row.wavelength_nm), float(row.intensity))
                            for row in background.itertuples()
                        ]
                        spectrum = subtract_background(spectrum, background_values)

                    response_curve = read_spectral_response(response_path)
                    spectral_power = correct_spectral_response(
                        spectrum,
                        response_curve,
                        integration_time_s,
                        (
                            "counts_per_integration"
                            if signal_basis == "Counts per integration"
                            else "counts_per_second"
                        ),
                    )
                    collection_description = ""
                    if collection_upload:
                        collection_path = temporary_path / Path(collection_upload.name).name
                        collection_path.write_bytes(collection_upload.getvalue())
                        collection_efficiency = read_collection_efficiency(collection_path)
                        collection_description = (
                            f"Wavelength-dependent calibration: {collection_upload.name}"
                        )
                    else:
                        if collection_efficiency <= 0 or collection_efficiency > 1:
                            raise ValueError(
                                "Collection efficiency must be greater than 0 and at most 1."
                            )
                        collection_description = (
                            f"Scalar fraction: {collection_efficiency:g}"
                        )

                    deposited_energy_kev = calculate_deposited_xray_energy(
                        incident_flux,
                        exposure_time_s,
                        xray_energy_kev,
                        deposited_fraction,
                    )
                    results = calculate_absolute_light_yield(
                        spectral_power,
                        exposure_time_s,
                        collection_efficiency,
                        deposited_energy_kev,
                    )
                    report_path = temporary_path / "xeol_light_yield_report.json"
                    report = generate_xeol_report(
                        spectrum_path,
                        response_path,
                        report_path,
                        {
                            "composition": sample_composition.strip(),
                            "thickness_mm": sample_thickness_mm,
                            "collection_geometry": collection_geometry.strip(),
                            "radiometric_calibration_identifier": radiometric_calibration_id.strip(),
                            "wavelength_calibration_identifier": (
                                wavelength_calibration_id.strip() or "not provided"
                            ),
                        },
                        {
                            "incident_flux_photons_s": incident_flux,
                            "photon_energy_keV": xray_energy_kev,
                            "actual_exposure_time_s": exposure_time_s,
                            "deposited_fraction_user_supplied": deposited_fraction,
                            "estimated_deposited_energy_keV": deposited_energy_kev,
                        },
                        results,
                        uncertainties_percent,
                        background_path,
                        collection_description,
                        {
                            "signal_basis": signal_basis,
                            "integration_time_s": (
                                integration_time_s
                                if integration_time_s is not None
                                else "not applicable"
                            ),
                        },
                        wavelength_range_nm=(
                            min(wavelength for wavelength, _ in spectrum),
                            max(wavelength for wavelength, _ in spectrum),
                        ),
                    )
                    st.session_state[result_state_key] = {
                        "request_fingerprint": request_fingerprint,
                        "results": results,
                        "deposited_energy_kev": deposited_energy_kev,
                        "wavelength_range": [
                            min(wavelength for wavelength, _ in spectrum),
                            max(wavelength for wavelength, _ in spectrum),
                        ],
                        "report_bytes": report_path.read_bytes(),
                        "uncertainty": report["uncertainty"],
                    }
                    cached_result = st.session_state[result_state_key]
            except (OSError, ValueError, pd.errors.ParserError) as exc:
                st.error(f"Could not calculate absolute XEOL light yield: {exc}")
                return

        results = cached_result["results"]
        deposited_energy_kev = cached_result["deposited_energy_kev"]
        st.success("Absolute light-yield estimate calculated.")
        st.metric(
            "Absolute XEOL light yield",
            f"{results['light_yield_photons_per_keV']:.6g} photons/keV deposited",
        )
        result_columns = st.columns(3)
        result_columns[0].metric(
            "Estimated emitted photons",
            f"{results['emitted_photons']:.6g}",
        )
        result_columns[1].metric(
            "Estimated deposited X-ray energy",
            f"{deposited_energy_kev:.6g} keV",
        )
        result_columns[2].metric(
            "Measured wavelength range",
            (
                f"{cached_result['wavelength_range'][0]:g}-"
                f"{cached_result['wavelength_range'][1]:g} nm"
            ),
        )
        uncertainty = cached_result["uncertainty"]
        uncertainty_value = uncertainty[
            "light_yield_standard_uncertainty_photons_per_keV"
        ]
        if uncertainty_value is None:
            st.info(
                "Combined uncertainty not calculated. Missing relative standard "
                "uncertainties: "
                + ", ".join(uncertainty["uncertainties_not_provided"])
                + "."
            )
        else:
            st.metric(
                "Combined standard uncertainty",
                f"±{uncertainty_value:.6g} photons/keV",
            )
        st.download_button(
            "Download XEOL light-yield report (JSON)",
            cached_result["report_bytes"],
            file_name="xeol_light_yield_report.json",
            mime="application/json",
            key=f"xeol_report_download_{spectrum_identity}",
        )


def main():
    st.set_page_config(page_title="LuminescenceLab: Rare Earth Spectral Analysis", layout="wide")
    st.markdown(
        """
        <style>
        :root {
            --control-accent: #0f766e;
            --control-accent-hover: #115e59;
            --control-ink: #17324d;
            --control-border: #8bb9b4;
            --control-tint: #f0fdfa;
        }

        .yield-hero {
            margin: 0.35rem 0 0.8rem 0;
            padding: 1.35rem 1.55rem 1.18rem;
            border: 1px solid #99f6e4;
            border-radius: 1.1rem;
            background:
                radial-gradient(circle at 92% 12%, rgb(45 212 191 / 26%), transparent 34%),
                linear-gradient(135deg, #ecfeff 0%, #f0fdfa 48%, #ffffff 100%);
            box-shadow: 0 16px 38px rgb(15 118 110 / 16%);
            overflow: hidden;
        }

        .yield-hero-kicker {
            color: #0f766e;
            font-size: 0.78rem;
            font-weight: 850;
            letter-spacing: 0.18em;
            text-transform: uppercase;
        }

        .yield-hero-label {
            margin-top: 0.28rem;
            color: #334155;
            font-size: 1.08rem;
            font-weight: 750;
        }

        .yield-hero-value-row {
            display: flex;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.65rem;
            margin-top: 0.12rem;
        }

        .yield-hero-value {
            color: #0f172a;
            font-family: "Segoe UI", sans-serif;
            font-size: clamp(2.15rem, 3.4vw, 3.35rem);
            font-weight: 820;
            letter-spacing: -0.035em;
            line-height: 1;
            font-variant-numeric: tabular-nums;
        }

        .yield-hero-unit {
            color: #475569;
            font-size: 0.92rem;
            font-weight: 700;
        }

        .yield-hero-badge {
            display: inline-block;
            margin-top: 0.72rem;
            padding: 0.28rem 0.62rem;
            border: 1px solid #c4b5fd;
            border-radius: 999px;
            background: #ede9fe;
            color: #5b21b6;
            font-size: 0.76rem;
            font-weight: 800;
            letter-spacing: 0.075em;
            text-transform: uppercase;
        }

        .stButton > button {
            background: linear-gradient(105deg, #0f766e 0%, #0d9488 58%, #14b8a6 100%);
            border: 1px solid var(--control-accent);
            border-radius: 0.68rem;
            color: #ffffff;
            font-size: 1.35rem;
            font-weight: 750;
            letter-spacing: 0.015em;
            min-height: 3.15rem;
            padding: 0.55rem 1.15rem;
            box-shadow: 0 8px 20px rgb(15 118 110 / 24%);
            transition: transform 120ms ease, box-shadow 120ms ease, background 120ms ease;
        }

        .stButton > button:hover {
            background: linear-gradient(105deg, #115e59 0%, #0f766e 58%, #0d9488 100%);
            border-color: var(--control-accent-hover);
            color: #ffffff;
            transform: translateY(-2px);
            box-shadow: 0 11px 24px rgb(15 118 110 / 32%);
        }

        .stDownloadButton > button,
        [data-testid="stFileUploader"] button {
            background: linear-gradient(105deg, #ffffff 0%, #effcf8 100%);
            border: 1.5px solid var(--control-accent);
            border-radius: 0.68rem;
            color: var(--control-ink);
            font-size: 1.35rem;
            font-weight: 750;
            letter-spacing: 0.012em;
            min-height: 3.15rem;
            padding: 0.55rem 1.15rem;
            box-shadow: 0 7px 18px rgb(15 118 110 / 16%);
            transition: transform 120ms ease, box-shadow 120ms ease, background 120ms ease;
        }

        .stDownloadButton > button:hover,
        [data-testid="stFileUploader"] button:hover {
            background: #ccfbf1;
            border-color: var(--control-accent-hover);
            color: var(--control-ink);
            transform: translateY(-2px);
            box-shadow: 0 10px 22px rgb(15 118 110 / 24%);
        }

        .st-key-publication_ready_plot_download button,
        [class*="st-key-cie_diagram_comparison_download_"] button,
        [class*="st-key-cie_diagram_download_"] button {
            background: linear-gradient(105deg, #2563eb 0%, #3b82f6 58%, #60a5fa 100%) !important;
            border: 1.5px solid #1d4ed8 !important;
            border-radius: 0.68rem;
            color: #ffffff !important;
            opacity: 1 !important;
            box-shadow: 0 8px 20px rgb(37 99 235 / 28%);
        }

        .st-key-publication_ready_plot_download button:hover,
        [class*="st-key-cie_diagram_comparison_download_"] button:hover,
        [class*="st-key-cie_diagram_download_"] button:hover {
            background: linear-gradient(105deg, #1e40af 0%, #1d4ed8 58%, #2563eb 100%) !important;
            border-color: #1e3a8a !important;
            color: #ffffff !important;
            transform: translateY(-2px);
            box-shadow: 0 12px 24px rgb(37 99 235 / 38%);
        }

        [class*="st-key-cie_diagram_comparison_download_"] button p,
        [class*="st-key-cie_diagram_comparison_download_"] button span,
        [class*="st-key-cie_diagram_download_"] button p,
        [class*="st-key-cie_diagram_download_"] button span {
            color: #ffffff !important;
            opacity: 1 !important;
            visibility: visible !important;
        }

        .st-key-comparison_plot_download button {
            background: linear-gradient(105deg, #6366f1 0%, #7c3aed 55%, #9333ea 100%);
            border: 1px solid #6366f1;
            border-radius: 0.65rem;
            color: #ffffff;
            font-size: 1.35rem;
            font-weight: 750;
            box-shadow: 0 8px 18px rgb(99 102 241 / 24%);
        }

        .st-key-comparison_plot_download button:hover {
            background: linear-gradient(105deg, #4f46e5 0%, #6d28d9 55%, #7e22ce 100%);
            border-color: #4f46e5;
            color: #ffffff;
            box-shadow: 0 10px 22px rgb(99 102 241 / 32%);
        }

        .st-key-jo_parameters_download button {
            background: linear-gradient(105deg, #c2410c 0%, #ea580c 55%, #f97316 100%) !important;
            border: 1.5px solid #9a3412 !important;
            border-radius: 0.68rem;
            color: #ffffff !important;
            font-weight: 800;
            box-shadow: 0 8px 20px rgb(234 88 12 / 28%);
        }

        .st-key-jo_parameters_download button:hover {
            background: linear-gradient(105deg, #9a3412 0%, #c2410c 55%, #ea580c 100%) !important;
            border-color: #7c2d12 !important;
            color: #ffffff !important;
            transform: translateY(-2px);
            box-shadow: 0 12px 24px rgb(234 88 12 / 38%);
        }

        .st-key-comparison_plot_layout {
            width: fit-content;
            margin: 0.15rem 0 0.8rem;
            padding: 0.65rem 0.75rem 0.7rem;
            border: 1px solid #c7d2fe;
            border-radius: 0.85rem;
            background: linear-gradient(145deg, #f8fafc 0%, #eef2ff 100%);
            box-shadow: 0 7px 18px rgb(99 102 241 / 12%);
        }

        .st-key-comparison_plot_layout [data-testid="stWidgetLabel"] p {
            margin-bottom: 0.45rem;
            color: #312e81;
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.08rem;
            font-weight: 800;
            letter-spacing: 0.025em;
        }

        .st-key-comparison_plot_layout [role="radiogroup"] {
            gap: 0.45rem;
        }

        .st-key-comparison_plot_layout [role="radiogroup"] label {
            margin: 0;
            padding: 0.48rem 1.15rem;
            border: 1px solid #a5b4fc;
            border-radius: 999px;
            background: #ffffff;
            color: #4338ca;
            font-size: 1rem;
            font-weight: 750;
            box-shadow: 0 3px 8px rgb(67 56 202 / 10%);
        }

        .st-key-comparison_plot_layout [role="radiogroup"] label:has(input:checked) {
            border-color: #6366f1;
            background: linear-gradient(105deg, #6366f1 0%, #7c3aed 100%);
            color: #ffffff;
            box-shadow: 0 5px 12px rgb(99 102 241 / 28%);
        }

        .spectra-comparison-heading {
            margin: 1.15rem 0 0.35rem;
            color: #243b70;
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.72rem;
            font-weight: 800;
            letter-spacing: 0.018em;
        }

        .spectra-comparison-description {
            margin: 0 0 0.85rem;
            padding: 0.72rem 0.9rem;
            border-left: 0.28rem solid #4f46e5;
            border-radius: 0.35rem;
            background: linear-gradient(90deg, #eef2ff 0%, rgb(238 242 255 / 18%) 100%);
            color: #40516d;
            font-size: 1.02rem;
            line-height: 1.55;
        }

        .principal-guidance-card {
            margin: 1.15rem 0 1rem;
            padding: 1.25rem 1.35rem 1.1rem;
            border: 1px solid #c7d2fe;
            border-top: 0.32rem solid #6366f1;
            border-radius: 1rem;
            background:
                radial-gradient(circle at 96% 12%, rgb(124 58 237 / 10%), transparent 13rem),
                linear-gradient(145deg, #ffffff 0%, #f5f7ff 58%, #f7f4ff 100%);
            box-shadow: 0 12px 28px rgb(67 56 202 / 13%);
        }

        .principal-guidance-card h4 {
            margin: 0 0 0.55rem;
            color: #312e81;
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.48rem;
            font-weight: 800;
            letter-spacing: 0.018em;
        }

        .principal-guidance-card p {
            margin: 0;
            color: #40516d;
            font-size: 1.08rem;
            line-height: 1.62;
        }

        .principal-workflow-card {
            margin-top: 0.9rem;
            padding: 1rem 1.15rem;
            border: 1px solid #b9e5dc;
            border-left: 0.32rem solid #0f766e;
            border-radius: 1rem;
            background: linear-gradient(120deg, #f3fffb 0%, #eff6ff 100%);
            box-shadow: 0 10px 24px rgb(15 118 110 / 11%);
        }

        .principal-workflow-card h4 {
            margin: 0 0 0.55rem;
            color: #115e59;
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.48rem;
            font-weight: 800;
        }

        .principal-workflow-card p {
            margin: 0;
            color: #28506a;
            font-size: 1.08rem;
            font-weight: 650;
            line-height: 1.68;
        }

        .upload-guidance-card {
            margin: 0 0 1.15rem;
            padding: 0.95rem 1.15rem;
            border: 1px solid #93c5fd;
            border-radius: 0.85rem;
            background: linear-gradient(105deg, #eff6ff 0%, #e0f2fe 55%, #ecfeff 100%);
            color: #1e3a5f;
            box-shadow: 0 8px 20px rgb(37 99 235 / 12%);
            font-size: 1.08rem;
            font-weight: 750;
            line-height: 1.5;
        }

        .upload-guidance-card strong {
            color: #1d4ed8;
        }

        .stButton > button:focus-visible,
        .stDownloadButton > button:focus-visible,
        [data-testid="stFileUploader"] button:focus-visible {
            outline: 3px solid #f59e0b;
            outline-offset: 2px;
        }

        [data-testid="stCheckbox"] input,
        [data-testid="stRadio"] input,
        [data-testid="stToggle"] input {
            accent-color: var(--control-accent);
        }

        [data-testid="stCheckbox"] [role="checkbox"],
        [data-testid="stRadio"] [role="radio"] {
            border-color: var(--control-accent);
        }

        [data-testid="stCheckbox"] [role="checkbox"][aria-checked="true"],
        [data-testid="stRadio"] [role="radio"][aria-checked="true"],
        [data-testid="stToggle"] [role="switch"][aria-checked="true"] {
            background-color: var(--control-accent);
            border-color: var(--control-accent);
        }

        [data-testid="stToggle"] [role="switch"] {
            border-color: var(--control-border);
        }

        [data-testid="stCheckbox"] label,
        [data-testid="stToggle"] label {
            color: var(--control-ink);
            font-weight: 500;
        }

        [data-testid="stRadio"] [role="radiogroup"] label {
            color: var(--control-ink);
        }

        [data-baseweb="select"] > div {
            background-color: #ffffff;
            border-color: var(--control-border);
            color: var(--control-ink);
        }

        [data-baseweb="select"] > div:focus-within,
        [data-testid="stTextInput"] input:focus,
        [data-testid="stNumberInput"] input:focus,
        [data-testid="stTextArea"] textarea:focus {
            border-color: var(--control-accent);
            box-shadow: 0 0 0 2px rgb(15 118 110 / 20%);
        }

        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextArea"] textarea {
            border-color: var(--control-border);
            color: var(--control-ink);
        }

        [data-testid="stSlider"] [role="slider"] {
            background-color: var(--control-accent);
            border-color: var(--control-accent);
        }

        [data-testid="stSlider"] [data-baseweb="slider"] div[role="progressbar"] {
            background-color: var(--control-accent);
        }

        /* Attractive, high-contrast sidebar layout */
        [data-testid="stSidebar"] {
            background:
                radial-gradient(circle at 10% 0%, rgb(45 212 191 / 22%), transparent 34rem),
                linear-gradient(180deg, #eefcf9 0%, #edf5ff 58%, #f7f9fc 100%);
            border-right: 1px solid #b8d4d1;
        }

        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            background: transparent;
        }

        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding: 1.25rem 1rem 2rem;
        }

        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stCheckbox"] label,
        [data-testid="stSidebar"] [data-testid="stToggle"] label,
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            font-size: 1.18rem;
            line-height: 1.4;
        }

        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
            margin-bottom: 0.28rem;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] div,
        [data-testid="stSidebar"] [data-baseweb="select"] span,
        [data-testid="stSidebar"] [data-baseweb="input"] input,
        [data-testid="stSidebar"] [data-testid="stNumberInput"] input,
        [data-testid="stSidebar"] [data-testid="stTextInput"] input,
        [data-testid="stSidebar"] [role="option"] {
            font-size: 1.18rem !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] [aria-selected="true"] {
            font-size: 1.18rem !important;
        }

        [data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-baseweb="tag"] {
            font-size: 1.12rem;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] {
            margin-top: 0.2rem;
        }

        [data-testid="stSidebar"] [data-testid="stSelectbox"] {
            margin: 0.35rem 0 0.85rem;
            padding: 0.72rem 0.75rem 0.78rem;
            border: 1px solid #9abbe8;
            border-left: 0.32rem solid #2563eb;
            border-radius: 0.72rem;
            background: linear-gradient(105deg, #ffffff 0%, #edf5ff 100%);
            box-shadow: 0 7px 16px rgb(37 99 235 / 12%);
        }

        [data-testid="stSidebar"] [data-testid="stSelectbox"] [data-testid="stWidgetLabel"] p {
            color: #1e3a8a;
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.28rem;
            font-weight: 800;
            letter-spacing: 0.008em;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            border-radius: 0.55rem;
            background: #ffffff;
            box-shadow: inset 0 1px 3px rgb(51 65 85 / 8%);
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #183153;
        }

        [data-testid="stSidebar"] h2 {
            margin: 1.1rem -0.15rem 0.75rem;
            padding: 0.72rem 0.85rem;
            border: 1px solid #99c8c3;
            border-left: 5px solid #0f766e;
            border-radius: 0.65rem;
            background: linear-gradient(105deg, #ffffff 0%, #dff7f2 100%);
            box-shadow: 0 5px 14px rgb(15 118 110 / 12%);
            font-size: 1.28rem;
            font-weight: 750;
            letter-spacing: 0.01em;
        }

        [data-testid="stSidebar"] [data-baseweb="input"] input,
        [data-testid="stSidebar"] [data-baseweb="select"] > div,
        [data-testid="stSidebar"] [data-testid="stNumberInput"] input,
        [data-testid="stSidebar"] [data-testid="stTextInput"] input {
            min-height: 2.55rem;
            font-size: 1rem;
        }

        [data-testid="stSidebar"] [data-testid="stFileUploader"] {
            padding: 0.65rem;
            border: 1px dashed #77aaa5;
            border-radius: 0.75rem;
            background: rgb(255 255 255 / 72%);
            box-shadow: 0 4px 12px rgb(15 118 110 / 8%);
        }

        [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
            background: transparent;
        }

        [data-testid="stSidebar"] [data-testid="stSlider"] {
            padding-top: 0.15rem;
            padding-bottom: 0.25rem;
        }

        [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stWidgetLabel"] p {
            font-weight: 650;
        }

        [data-testid="stSidebar"] [data-testid="stNumberInput"] {
            margin: 0.25rem 0 0.6rem;
            padding: 0.62rem 0.68rem 0.68rem;
            border: 1px solid #91b9d6;
            border-left: 0.32rem solid #2563eb;
            border-radius: 0.72rem;
            background: linear-gradient(105deg, #ffffff 0%, #edf6ff 100%);
            box-shadow: 0 7px 16px rgb(37 99 235 / 11%);
        }

        [data-testid="stSidebar"] [data-testid="stNumberInput"] [data-testid="stWidgetLabel"] p {
            color: #1e3a8a;
            font-size: 1.02rem;
            font-weight: 800;
            letter-spacing: 0.008em;
        }

        [data-testid="stSidebar"] [data-testid="stNumberInput"] [data-baseweb="input"] {
            border-radius: 0.55rem;
            background: #ffffff;
            box-shadow: inset 0 1px 3px rgb(51 65 85 / 8%);
        }

        [data-testid="stSidebar"] [data-testid="stColorPicker"] {
            margin: 0.35rem 0 0.65rem;
            padding: 0.7rem 0.75rem;
            border: 1px solid #f0a58d;
            border-left: 0.32rem solid #f97316;
            border-radius: 0.72rem;
            background: linear-gradient(105deg, #fffaf7 0%, #fff1e8 100%);
            box-shadow: 0 7px 16px rgb(249 115 22 / 12%);
        }

        [data-testid="stSidebar"] [data-testid="stColorPicker"] [data-testid="stWidgetLabel"] p {
            color: #9a3412;
            font-size: 1.08rem;
            font-weight: 800;
            letter-spacing: 0.012em;
        }

        [data-testid="stSidebar"] [data-testid="stColorPicker"] input {
            min-height: 2.35rem;
            border-radius: 0.55rem;
        }

        [data-testid="stSidebar"] [data-testid="stCheckbox"] {
            margin: 0.35rem 0 0.65rem;
            padding: 0.72rem 0.75rem;
            border: 1px solid #99c8c3;
            border-left: 0.32rem solid #0f766e;
            border-radius: 0.72rem;
            background: linear-gradient(105deg, #fafffe 0%, #e6f7f3 100%);
            box-shadow: 0 7px 16px rgb(15 118 110 / 12%);
        }

        [data-testid="stSidebar"] [data-testid="stCheckbox"] label p {
            color: #17324d;
            font-size: 1.08rem;
            font-weight: 800;
            line-height: 1.25;
        }

        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            font-size: 0.92rem;
        }

        /* Main analysis workspace */
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 92% 5%, rgb(45 212 191 / 12%), transparent 32rem),
                radial-gradient(circle at 8% 35%, rgb(99 102 241 / 8%), transparent 28rem),
                linear-gradient(135deg, #f8fbff 0%, #f1f8ff 48%, #f7fcfb 100%);
        }

        [data-testid="stHeader"] {
            background: rgb(248 251 255 / 82%);
            backdrop-filter: blur(8px);
        }

        [data-testid="stMainBlockContainer"] {
            padding-top: 2.1rem;
            padding-bottom: 3.5rem;
        }

        [data-testid="stMain"] h1 {
            color: #17324d;
            font-size: 2.55rem;
            line-height: 1.12;
            letter-spacing: -0.025em;
            text-shadow: 0 2px 18px rgb(15 118 110 / 10%);
        }

        [data-testid="stMain"] h2 {
            color: #17324d;
            font-size: 1.72rem;
        }

        [data-testid="stMain"] h3 {
            color: #17324d;
            font-size: 1.38rem;
        }

        [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stMain"] [data-testid="stCaptionContainer"],
        [data-testid="stMain"] label,
        [data-testid="stMain"] [data-testid="stWidgetLabel"] p {
            font-size: 1.05rem;
        }

        [data-testid="stDownloadButton"] button {
            width: 100%;
            min-width: 100%;
            white-space: nowrap;
        }

        [data-testid="stButton"] button,
        [data-testid="stDownloadButton"] button,
        [data-testid="stFileUploader"] button {
            font-size: 1.35rem;
        }

        .jo-section-heading {
            margin: 0.75rem 0 0.45rem;
            padding: 0.32rem 0.6rem;
            border-left: 0.28rem solid;
            border-radius: 0.25rem;
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.12rem;
            font-weight: 750;
            letter-spacing: 0.025em;
        }

        .jo-main-heading {
            position: relative;
            margin: 1.35rem 0 0.8rem;
            overflow: hidden;
            padding: 1.05rem 1.25rem 0.95rem;
            border: 1px solid rgb(20 184 166 / 28%);
            border-left: 0.42rem solid #0f766e;
            border-radius: 0.85rem;
            background:
                radial-gradient(circle at 95% 15%, rgb(45 212 191 / 18%), transparent 12rem),
                linear-gradient(110deg, #ffffff 0%, #effcf8 68%, #dff7f2 100%);
            box-shadow: 0 10px 28px rgb(15 118 110 / 13%);
        }

        .jo-main-heading-results {
            border-color: rgb(99 102 241 / 30%);
            border-left-color: #4f46e5;
            background:
                radial-gradient(circle at 95% 15%, rgb(129 140 248 / 20%), transparent 12rem),
                linear-gradient(110deg, #ffffff 0%, #f2f4ff 68%, #e7e9ff 100%);
            box-shadow: 0 10px 28px rgb(79 70 229 / 14%);
        }

        .jo-main-heading-kicker {
            display: block;
            margin-bottom: 0.18rem;
            color: #0f766e;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.16em;
            text-transform: uppercase;
        }

        .jo-main-heading-results .jo-main-heading-kicker {
            color: #4f46e5;
        }

        .jo-main-heading-title {
            color: #17324d;
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.72rem;
            font-weight: 780;
            line-height: 1.18;
            letter-spacing: -0.018em;
            text-shadow: 0 2px 12px rgb(15 118 110 / 10%);
        }

        .jo-heading-wavelength {
            border-left-color: #7c3aed;
            color: #5b21b6;
            background: linear-gradient(90deg, #ede9fe 0%, rgb(237 233 254 / 18%) 100%);
        }

        .jo-heading-areas {
            border-left-color: #0f766e;
            color: #115e59;
            background: linear-gradient(90deg, #ccfbf1 0%, rgb(204 251 241 / 18%) 100%);
        }

        .jo-heading-material {
            border-left-color: #2563eb;
            color: #1d4ed8;
            background: linear-gradient(90deg, #dbeafe 0%, rgb(219 234 254 / 18%) 100%);
        }

        [data-testid="stMain"] [data-testid="stExpander"] {
            margin-bottom: 1rem;
            border: 1px solid #bdd4dc;
            border-radius: 0.85rem;
            background: rgb(255 255 255 / 78%);
            box-shadow: 0 8px 24px rgb(51 65 85 / 8%);
            overflow: hidden;
        }

        [data-testid="stMain"] [data-testid="stExpander"] summary {
            min-height: 3.35rem;
            padding: 0.65rem 0.9rem;
            background: linear-gradient(105deg, #ffffff 0%, #e8f7f4 100%);
            color: #17324d;
            font-size: 1.18rem;
            font-weight: 750;
        }

        [data-testid="stMain"] [data-testid="stExpander"] details[open] summary {
            border-bottom: 1px solid #bdd4dc;
        }

        [data-testid="stMain"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
            padding: 0.85rem 1rem 1.1rem;
        }

        .st-key-jo_all_parameters [data-testid="stExpander"] {
            border: 1px solid rgb(124 58 237 / 38%);
            border-left: 0.48rem solid #7c3aed;
            border-radius: 0.9rem;
            background: #faf5ff;
            box-shadow:
                0 14px 32px rgb(124 58 237 / 16%),
                0 3px 10px rgb(51 65 85 / 10%);
        }

        .st-key-jo_all_parameters [data-testid="stExpander"] summary {
            min-height: 4.15rem;
            align-items: center;
            padding: 0.85rem 1.25rem;
            color: #4c1d95;
            background:
                radial-gradient(circle at 92% 20%, rgb(196 181 253 / 38%), transparent 13rem),
                linear-gradient(110deg, #faf5ff 0%, #ede9fe 58%, #ddd6fe 100%);
            box-shadow: inset 0 -1px rgb(124 58 237 / 18%);
        }

        .st-key-jo_all_parameters [data-testid="stExpander"] summary p {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.48rem;
            font-weight: 780;
            line-height: 1.16;
            letter-spacing: -0.012em;
            text-shadow: 0 2px 10px rgb(124 58 237 / 14%);
        }

        .st-key-jo_all_parameters [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
            background: linear-gradient(145deg, #fdfcff 0%, #f3efff 100%);
        }

        [data-testid="stMain"] [data-testid="stDataFrame"],
        [data-testid="stMain"] [data-testid="stTable"] {
            border: 1px solid #b8ced8;
            border-radius: 0.75rem;
            background: #ffffff;
            box-shadow: 0 7px 18px rgb(51 65 85 / 10%);
            overflow: hidden;
        }

        [data-testid="stMain"] [data-testid="stDataFrame"] {
            font-size: 1rem;
        }

        [data-testid="stMain"] [data-testid="stMetric"] {
            padding: 0.85rem;
            border: 1px solid #b9d8d4;
            border-radius: 0.8rem;
            background: linear-gradient(145deg, #ffffff 0%, #edfafa 100%);
            box-shadow: 0 6px 16px rgb(15 118 110 / 10%);
        }

        [data-testid="stMain"] [data-testid="stMetricLabel"] {
            font-size: 1.02rem;
            font-weight: 650;
        }

        [data-testid="stMain"] [data-testid="stMetricValue"] {
            font-size: 1.85rem;
        }

        .cie-coordinate-card {
            margin: 0.25rem 0 0.65rem;
            padding: 0.55rem 0.75rem;
            border: 1px solid #d8e2ea;
            border-left: 0.28rem solid var(--cie-accent);
            border-radius: 0.55rem;
            background: #ffffff;
            box-shadow: 0 4px 12px rgb(51 65 85 / 8%);
            color: var(--cie-accent);
            text-align: left;
        }

        .cie-coordinate-card .cie-coordinate-label {
            display: block;
            font-family: "Segoe UI", sans-serif;
            font-size: 1rem;
            font-weight: 400;
            line-height: 1.25;
        }

        .cie-coordinate-card .cie-coordinate-value {
            display: block;
            margin-top: 0.18rem;
            font-family: "Segoe UI", sans-serif;
            font-size: 1.05rem;
            font-variant-numeric: tabular-nums;
            font-weight: 400;
            line-height: 1.25;
        }

        .jo-summary-card {
            margin: 0.25rem 0 0.65rem;
            padding: 0.55rem 0.75rem;
            border: 1px solid #d8e2ea;
            border-left: 0.28rem solid var(--jo-accent);
            border-radius: 0.55rem;
            background: #ffffff;
            box-shadow: 0 4px 12px rgb(51 65 85 / 8%);
            color: var(--jo-accent);
            text-align: left;
        }

        .jo-summary-card .jo-summary-label,
        .jo-summary-card .jo-summary-value,
        .jo-summary-card .jo-summary-detail {
            display: block;
            font-family: "Segoe UI", sans-serif;
            font-weight: 400;
            line-height: 1.25;
        }

        .jo-summary-card .jo-summary-label {
            font-size: 1rem;
        }

        .jo-summary-card .jo-summary-value {
            margin-top: 0.18rem;
            font-size: 1.05rem;
            font-variant-numeric: tabular-nums;
        }

        .jo-summary-card .jo-summary-detail {
            margin-top: 0.14rem;
            color: #64748b;
            font-size: 0.78rem;
        }

        [data-testid="stMain"] [data-testid="stImage"] {
            padding: 0.55rem;
            border: 1px solid #c6d7df;
            border-radius: 0.85rem;
            background: rgb(255 255 255 / 88%);
            box-shadow: 0 10px 28px rgb(51 65 85 / 12%);
        }

        [data-testid="stMain"] [data-baseweb="input"] input,
        [data-testid="stMain"] [data-baseweb="select"] > div,
        [data-testid="stMain"] [data-testid="stNumberInput"] input,
        [data-testid="stMain"] [data-testid="stTextInput"] input {
            min-height: 2.45rem;
            font-size: 1rem;
        }

        /* Unique LuminescenceLab hero heading */
        .luminescence-hero {
            margin: 0.15rem 0 1.35rem;
            padding: 1.65rem 2rem 1.45rem;
            border: 1px solid rgb(80 158 180 / 38%);
            border-left: 8px solid #0f766e;
            border-radius: 1.15rem;
            background:
                radial-gradient(circle at 92% 18%, rgb(45 212 191 / 24%), transparent 17rem),
                radial-gradient(circle at 8% 100%, rgb(99 102 241 / 16%), transparent 22rem),
                linear-gradient(118deg, #ffffff 0%, #edf9ff 52%, #eefbf7 100%);
            box-shadow:
                0 14px 38px rgb(51 65 85 / 13%),
                inset 0 1px 0 rgb(255 255 255 / 90%);
            position: relative;
            overflow: hidden;
        }

        .luminescence-hero::after {
            content: "";
            position: absolute;
            right: -3.5rem;
            bottom: -4.5rem;
            width: 13rem;
            height: 13rem;
            border: 1.1rem solid rgb(15 118 110 / 8%);
            border-radius: 50%;
        }

        .luminescence-hero h1 {
            max-width: 1050px;
            margin: 0;
            color: #163657;
            font-family: Georgia, "Times New Roman", serif;
            font-size: clamp(2.35rem, 4vw, 3.45rem);
            font-weight: 800;
            line-height: 1.05;
            letter-spacing: -0.035em;
            text-shadow: 0 3px 18px rgb(15 118 110 / 12%);
        }

        .luminescence-hero p {
            max-width: 980px;
            margin: 0.72rem 0 0;
            color: #38566f;
            font-size: 1.18rem;
            font-weight: 570;
            line-height: 1.5;
        }

        /* Polished references footer */
        .luminescence-references {
            margin: 2.2rem 0 1rem;
            padding: 1.5rem;
            border: 1px solid #b9cad8;
            border-radius: 1.15rem;
            background:
                radial-gradient(circle at 95% 5%, rgb(99 102 241 / 12%), transparent 20rem),
                linear-gradient(145deg, #f8fbff 0%, #eef7fb 58%, #f4faf8 100%);
            box-shadow: 0 14px 34px rgb(51 65 85 / 12%);
        }

        .references-heading {
            margin-bottom: 1.05rem;
            padding-left: 0.35rem;
        }

        .references-kicker {
            color: #0f766e;
            font-size: 0.82rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            text-transform: uppercase;
        }

        .references-heading h2 {
            margin: 0.15rem 0 0;
            color: #17324d;
            font-family: Georgia, "Times New Roman", serif;
            font-size: 2.05rem;
        }

        .reference-card {
            display: grid;
            grid-template-columns: 4.1rem 1fr;
            gap: 1rem;
            margin-top: 0.85rem;
            padding: 1.1rem 1.25rem;
            border: 1px solid;
            border-radius: 0.9rem;
            box-shadow: 0 8px 20px rgb(51 65 85 / 9%);
        }

        .reference-card-primary {
            border-color: #78b6d6;
            background: linear-gradient(105deg, #eef8ff 0%, #dcefff 100%);
        }

        .reference-card-jo {
            border-color: #8ecbbd;
            background: linear-gradient(105deg, #effbf7 0%, #dff4ed 100%);
        }

        .reference-number {
            display: flex;
            align-items: center;
            justify-content: center;
            width: 3.25rem;
            height: 3.25rem;
            border-radius: 50%;
            color: #ffffff;
            background: #17324d;
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.15rem;
            font-weight: 800;
        }

        .reference-card-jo .reference-number {
            background: #0f766e;
        }

        .reference-content p {
            margin: 0;
        }

        .reference-note {
            color: #31516b;
            font-size: 0.96rem;
            font-weight: 800;
        }

        .reference-citation {
            margin-top: 0.38rem !important;
            color: #213b53;
            font-size: 1.02rem;
            line-height: 1.55;
        }

        .reference-link {
            display: inline-block;
            margin-top: 0.55rem;
            color: #075985 !important;
            font-size: 0.98rem;
            font-weight: 800;
            text-decoration-thickness: 2px;
            text-underline-offset: 3px;
        }

        @media (max-width: 700px) {
            .luminescence-references {
                padding: 1rem;
            }
            .reference-card {
                grid-template-columns: 1fr;
            }
            .reference-number {
                width: 2.8rem;
                height: 2.8rem;
            }
        }

        /* Featured analysis sections */
        .st-key-cie_section [data-testid="stExpander"],
        .st-key-relative_xeol_section [data-testid="stExpander"],
        .st-key-absolute_xeol_section [data-testid="stExpander"] {
            border-width: 2px;
            border-radius: 1rem;
            box-shadow: 0 12px 30px rgb(51 65 85 / 16%);
            overflow: hidden;
        }

        .st-key-cie_section [data-testid="stExpander"] summary,
        .st-key-relative_xeol_section [data-testid="stExpander"] summary,
        .st-key-absolute_xeol_section [data-testid="stExpander"] summary {
            min-height: 4.1rem;
            padding: 0.85rem 1.15rem;
            font-size: 1.45rem;
            font-weight: 800;
            letter-spacing: 0.012em;
        }

        .st-key-cie_section [data-testid="stExpander"] {
            border: 1px solid rgb(37 99 235 / 35%);
            border-left: 0.48rem solid #2563eb;
            background: #edf7ff;
            box-shadow:
                0 16px 36px rgb(37 99 235 / 18%),
                0 3px 10px rgb(51 65 85 / 10%);
        }

        .st-key-cie_section [data-testid="stExpander"] summary {
            min-height: 4.65rem;
            align-items: center;
            padding: 1rem 1.35rem;
            color: #123b67;
            background:
                radial-gradient(circle at 92% 20%, rgb(96 165 250 / 32%), transparent 13rem),
                linear-gradient(110deg, #eff7ff 0%, #dbeafe 58%, #bfdbfe 100%);
            box-shadow: inset 0 -1px rgb(37 99 235 / 18%);
        }

        .st-key-cie_section [data-testid="stExpander"] summary p {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.68rem;
            font-weight: 780;
            line-height: 1.16;
            letter-spacing: -0.018em;
            text-shadow: 0 2px 10px rgb(37 99 235 / 16%);
        }

        .st-key-cie_section [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
            background: linear-gradient(145deg, #f4faff 0%, #dfefff 100%);
        }

        .st-key-relative_xeol_section [data-testid="stExpander"] {
            border: 1px solid rgb(13 148 136 / 38%);
            border-left: 0.48rem solid #0d9488;
            background: #edfaf6;
            box-shadow:
                0 16px 36px rgb(13 148 136 / 18%),
                0 3px 10px rgb(51 65 85 / 10%);
        }

        .st-key-relative_xeol_section [data-testid="stExpander"] summary {
            min-height: 4.65rem;
            align-items: center;
            padding: 1rem 1.35rem;
            color: #155847;
            background:
                radial-gradient(circle at 92% 20%, rgb(45 212 191 / 30%), transparent 13rem),
                linear-gradient(110deg, #effcf8 0%, #ccfbf1 58%, #99f6e4 100%);
            box-shadow: inset 0 -1px rgb(13 148 136 / 18%);
        }

        .st-key-relative_xeol_section [data-testid="stExpander"] summary p {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.68rem;
            font-weight: 780;
            line-height: 1.16;
            letter-spacing: -0.018em;
            text-shadow: 0 2px 10px rgb(13 148 136 / 16%);
        }

        .st-key-relative_xeol_section [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
            background: linear-gradient(145deg, #f5fffb 0%, #dff5ed 100%);
        }

        .st-key-absolute_xeol_section [data-testid="stExpander"] {
            border: 1px solid rgb(79 70 229 / 38%);
            border-left: 0.48rem solid #4f46e5;
            background: #eef2ff;
            box-shadow:
                0 16px 36px rgb(79 70 229 / 18%),
                0 3px 10px rgb(51 65 85 / 10%);
        }

        .st-key-absolute_xeol_section [data-testid="stExpander"] summary {
            min-height: 4.65rem;
            align-items: center;
            padding: 1rem 1.35rem;
            color: #312e81;
            background:
                radial-gradient(circle at 92% 20%, rgb(129 140 248 / 32%), transparent 13rem),
                linear-gradient(110deg, #f5f3ff 0%, #e0e7ff 58%, #c7d2fe 100%);
            box-shadow: inset 0 -1px rgb(79 70 229 / 18%);
        }

        .st-key-absolute_xeol_section [data-testid="stExpander"] summary p {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.68rem;
            font-weight: 780;
            line-height: 1.16;
            letter-spacing: -0.018em;
            text-shadow: 0 2px 10px rgb(79 70 229 / 16%);
        }

        .st-key-absolute_xeol_section [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
            background: linear-gradient(145deg, #f8fafc 0%, #e0e7ff 100%);
        }

        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <section class="luminescence-hero">
          <h1>LuminescenceLab: Rare Earth Spectral Analysis</h1>
          <p>Detect emission peaks and compare their transition energies with the available Carnall energy-level database.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    database_path = Path(__file__).resolve().with_name("rareEarths_energyLevels_database.json")
    try:
        with database_path.open("r", encoding="utf-8") as database_file:
            database = json.load(database_file)
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not load the Carnall energy database: {exc}")
        st.stop()

    st.sidebar.header("Spectrum Input")
    uploaded_files = st.sidebar.file_uploader(
        "Upload emission spectrum(s)",
        type=["txt", "csv", "dat"],
        accept_multiple_files=True,
    )
    axis_options = {
        "Automatic detection": "auto",
        "Wavelength (nm)": "wavelength_nm",
        "Wavenumber (cm⁻¹)": "wavenumber_cm1",
        "Photon energy (eV)": "energy_ev",
    }
    axis_label = st.sidebar.selectbox("Spectral position axis", list(axis_options))
    if len(uploaded_files) > 1:
        st.markdown(
            '<h3 class="spectra-comparison-heading">Spectra Comparison</h3>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="spectra-comparison-description">'
            "Each uploaded spectrum is plotted independently using its original "
            "intensity values. No spectra are combined, averaged, or normalized."
            "</p>",
            unsafe_allow_html=True,
        )
        comparison_mode = st.radio(
            "Plot layout",
            ["Overlay", "Stacked"],
            horizontal=True,
            key="comparison_plot_layout",
        )
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                spectra = []
                comparison_identity = hashlib.sha256()
                for index, uploaded_file in enumerate(uploaded_files):
                    file_data = uploaded_file.getvalue()
                    comparison_identity.update(uploaded_file.name.encode("utf-8"))
                    comparison_identity.update(file_data)
                    spectrum_path = Path(temporary_directory) / (
                        f"scan_{index}{Path(uploaded_file.name).suffix}"
                    )
                    spectrum_path.write_bytes(file_data)
                    spectra.append((
                        uploaded_file.name,
                        read_spectrum(spectrum_path, axis_options[axis_label]),
                    ))
                if len({spectrum.attrs.get("axis") for _, spectrum in spectra}) > 1:
                    raise ValueError(
                        "The spectra were detected with different x-axis units. "
                        "Choose one spectral coordinate for all files before plotting."
                    )
                all_x = np.concatenate([
                    spectrum["x"].to_numpy(float) for _, spectrum in spectra
                ])
                all_intensity = np.concatenate([
                    spectrum["intensity"].to_numpy(float)
                    for _, spectrum in spectra
                ])
                intensity_default_min = float(all_intensity.min())
                intensity_default_max = float(all_intensity.max())
                if intensity_default_min == intensity_default_max:
                    intensity_padding = max(abs(intensity_default_min) * 0.01, 0.5)
                    intensity_default_min -= intensity_padding
                    intensity_default_max += intensity_padding
                controls_key = comparison_identity.hexdigest()[:12]
                st.sidebar.header("Comparison Plot Controls")
                dark_background = st.sidebar.toggle(
                    "Dark plot background",
                    value=True,
                    key=f"comparison_dark_background_{controls_key}",
                )
                show_intensity_background = st.sidebar.toggle(
                    "Show intensity background colormap",
                    value=False,
                    key=f"comparison_intensity_background_{controls_key}",
                )
                background_colormap = "inferno"
                if show_intensity_background:
                    background_colormap = BACKGROUND_COLORMAP_OPTIONS[
                        st.sidebar.selectbox(
                            "Intensity background colormap",
                            options=list(BACKGROUND_COLORMAP_OPTIONS),
                            index=0,
                            key=f"comparison_colormap_{controls_key}",
                        )
                    ]
                show_scan_labels = st.sidebar.checkbox(
                    "Show scan labels / legend",
                    value=True,
                    key=f"comparison_labels_{controls_key}",
                )
                comparison_linewidth = st.sidebar.slider(
                    "Spectrum line width",
                    min_value=0.5,
                    max_value=5.0,
                    value=1.8,
                    step=0.1,
                    key=f"comparison_linewidth_{controls_key}",
                )
                st.sidebar.subheader("Editable Scan Labels")
                scan_labels = []
                for index, (filename, _) in enumerate(spectra):
                    scan_label = st.sidebar.text_input(
                        f"Label for {filename}",
                        value=Path(filename).stem,
                        key=f"comparison_scan_label_{controls_key}_{index}",
                    ).strip()
                    if not scan_label:
                        st.sidebar.error(
                            f"Enter a label for scan {filename}, or remove the file."
                        )
                        st.stop()
                    scan_labels.append(scan_label)
                spectra = [
                    (scan_labels[index], spectrum)
                    for index, (_, spectrum) in enumerate(spectra)
                ]
                cie_rows = []
                valid_cie_rows = []
                for label, spectrum in spectra:
                    try:
                        coordinates = _cie_color_function(
                            "calculate_cie_coordinates"
                        )(
                            spectrum["wavelength_nm"].to_numpy(float),
                            spectrum["intensity"].to_numpy(float),
                        )
                    except (RuntimeError, ValueError) as exc:
                        cie_rows.append(
                            {
                                "No": "",
                                "Spectrum": label,
                                "Status": f"Unavailable: {exc}",
                            }
                        )
                    else:
                        cie_row = {
                            "No": len(valid_cie_rows) + 1,
                            "Spectrum": label,
                            "Status": "Calculated",
                            **coordinates,
                        }
                        cie_rows.append(cie_row)
                        valid_cie_rows.append(cie_row)
                x_limit_columns = st.sidebar.columns(2)
                x_min = x_limit_columns[0].number_input(
                    "Eₘᵢₙ",
                    value=float(all_x.min()),
                    format="%.6f",
                    key=f"comparison_xmin_{controls_key}",
                    help="Lower plot limit in the selected spectral coordinate.",
                )
                x_max = x_limit_columns[1].number_input(
                    "Eₘₐₓ",
                    value=float(all_x.max()),
                    format="%.6f",
                    key=f"comparison_xmax_{controls_key}",
                    help="Upper plot limit in the selected spectral coordinate.",
                )
                intensity_limit_columns = st.sidebar.columns(2)
                intensity_min = intensity_limit_columns[0].number_input(
                    "Intensityₘᵢₙ",
                    value=intensity_default_min,
                    format="%.6f",
                    key=f"comparison_intensity_min_{controls_key}",
                )
                intensity_max = intensity_limit_columns[1].number_input(
                    "Intensityₘₐₓ",
                    value=intensity_default_max,
                    format="%.6f",
                    key=f"comparison_intensity_max_{controls_key}",
                )
                st.sidebar.subheader("Comparison Font Sizes")
                axis_label_fontsize = st.sidebar.slider(
                    "Axis label font size",
                    min_value=8,
                    max_value=24,
                    value=16,
                    key=f"comparison_axis_label_fontsize_{controls_key}",
                )
                tick_fontsize = st.sidebar.slider(
                    "Tick font size",
                    min_value=6,
                    max_value=20,
                    value=12,
                    key=f"comparison_tick_fontsize_{controls_key}",
                )
                legend_fontsize = st.sidebar.slider(
                    "Label / legend font size",
                    min_value=6,
                    max_value=20,
                    value=10,
                    key=f"comparison_legend_fontsize_{controls_key}",
                )
                if x_min >= x_max:
                    st.sidebar.error("E_min must be less than E_max.")
                    st.stop()
                if intensity_min >= intensity_max:
                    st.sidebar.error(
                        "Intensity_min must be less than Intensity_max."
                    )
                    st.stop()
                comparison_plot_path = Path(temporary_directory) / "spectrum_comparison.png"
                plot_spectrum_comparison(
                    spectra,
                    comparison_mode,
                    comparison_plot_path,
                    spectra[0][1].attrs.get(
                        "axis_label", axis_options[axis_label]
                    ),
                    linewidth=comparison_linewidth,
                    show_scan_labels=show_scan_labels,
                    x_axis_limits=(x_min, x_max),
                    y_axis_limits=(intensity_min, intensity_max),
                    x_label_fontsize=axis_label_fontsize,
                    y_label_fontsize=axis_label_fontsize,
                    x_tick_fontsize=tick_fontsize,
                    y_tick_fontsize=tick_fontsize,
                    legend_fontsize=legend_fontsize,
                    dark_background=dark_background,
                    show_intensity_background=show_intensity_background,
                    background_colormap=background_colormap,
                )
                comparison_plot_bytes = comparison_plot_path.read_bytes()
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            st.error(f"Could not plot the uploaded scans: {exc}")
            st.stop()
        st.image(comparison_plot_bytes, use_container_width=True)
        download_plot_columns = st.columns([1, 2, 1])
        download_plot_columns[1].download_button(
            "Download comparison plot",
            comparison_plot_bytes,
            file_name="spectrum_comparison.png",
            mime="image/png",
            use_container_width=True,
            key="comparison_plot_download",
        )
        with st.expander(
            "CIE 1931 2° chromaticity coordinates",
            expanded=True,
            key="cie_section",
        ):
            st.caption(
                "Each scan is integrated independently against the CIE 1931 2° "
                "standard-observer color-matching functions. Accurate color "
                "coordinates require wavelength-dependent correction for the "
                "detector and optical response."
            )
            cie_table = pd.DataFrame(cie_rows)
            st.dataframe(cie_table, hide_index=True, use_container_width=True)
            if valid_cie_rows:
                try:
                    chromaticity_image = _cie_color_function(
                        "create_cie_chromaticity_image"
                    )(
                        valid_cie_rows
                    )
                except (RuntimeError, ValueError) as exc:
                    st.error(f"Could not create the CIE diagram: {exc}")
                    st.download_button(
                        "Download CIE coordinates (CSV)",
                        data=cie_table.to_csv(index=False).encode("utf-8"),
                        file_name="cie_1931_coordinates.csv",
                        mime="text/csv",
                        use_container_width=True,
                        key=f"cie_coordinates_comparison_download_{controls_key}",
                    )
                else:
                    cie_downloads = st.columns(2)
                    cie_downloads[0].download_button(
                        "Download CIE coordinates (CSV)",
                        data=cie_table.to_csv(index=False).encode("utf-8"),
                        file_name="cie_1931_coordinates.csv",
                        mime="text/csv",
                        use_container_width=True,
                        key=f"cie_coordinates_comparison_download_{controls_key}",
                    )
                    cie_downloads[1].download_button(
                        "Download CIE diagram (PNG)",
                        data=chromaticity_image,
                        file_name="cie_1931_chromaticity_diagram.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"cie_diagram_comparison_download_{controls_key}",
                    )
            else:
                st.download_button(
                    "Download CIE coordinates (CSV)",
                    data=cie_table.to_csv(index=False).encode("utf-8"),
                    file_name="cie_1931_coordinates.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key=f"cie_coordinates_comparison_download_{controls_key}",
                )
        st.stop()
    uploaded_file = uploaded_files[0] if uploaded_files else None

    st.sidebar.header("Peak Detection")
    smooth_window = st.sidebar.slider(
        "Smoothing window (odd number of points)",
        min_value=2,
        max_value=51,
        value=9,
        step=2,
    )
    relative_prominence = st.sidebar.checkbox(
        "Use relative peak prominence", value=True
    )
    prominence = st.sidebar.number_input(
        "Peak prominence",
        min_value=0.0,
        value=0.005,
        step=0.001,
        format="%.6f",
        help=(
            "As a fraction of the signal range when relative prominence is "
            "enabled; otherwise in intensity units."
        ),
    )
    distance_points = st.sidebar.number_input(
        "Minimum peak separation (points)",
        min_value=1,
        value=5,
        step=1,
    )
    min_height_enabled = st.sidebar.checkbox(
        "Set minimum peak intensity",
        value=False,
    )
    min_height = None
    if min_height_enabled:
        min_height = st.sidebar.number_input(
            "Minimum intensity",
            value=0.0,
            format="%.6f",
        )

    st.sidebar.header("Transition Matching")
    ion_options = ["All ions", "Auto-detect from filename"] + list(database.keys())
    ion_choice = st.sidebar.selectbox(
        "Lanthanide ion",
        options=ion_options,
        index=1,
    )
    tolerance_nm = st.sidebar.number_input(
        "Wavelength tolerance (nm)",
        min_value=0.01,
        max_value=100.0,
        value=3.0,
        step=0.5,
    )
    use_cm1_tolerance = st.sidebar.checkbox(
        "Use transition-energy tolerance (cm⁻¹)",
        value=False,
    )
    tolerance_cm1 = None
    if use_cm1_tolerance:
        tolerance_cm1 = st.sidebar.number_input(
            "Energy tolerance (cm⁻¹)",
            min_value=1.0,
            max_value=10000.0,
            value=200.0,
            step=10.0,
        )
    max_matches = st.sidebar.slider(
        "Maximum candidates per peak",
        min_value=1,
        max_value=10,
        value=5,
    )
    st.sidebar.header("Plot Appearance")
    dark_background = st.sidebar.toggle(
        "Dark plot background",
        value=True,
        key="single_dark_background",
    )
    show_intensity_background = st.sidebar.toggle(
        "Show intensity background colormap",
        value=False,
        key="single_intensity_background",
    )
    peak_label_fontsize = st.sidebar.slider(
        "Peak label font size",
        min_value=6,
        max_value=20,
        value=10,
    )
    axis_label_fontsize = st.sidebar.slider(
        "Axis label font size",
        min_value=8,
        max_value=24,
        value=16,
    )
    tick_label_fontsize = st.sidebar.slider(
        "Tick label font size",
        min_value=6,
        max_value=20,
        value=12,
    )
    spectrum_linewidth = st.sidebar.slider(
        "Spectrum line width",
        min_value=0.5,
        max_value=5.0,
        value=1.8,
        step=0.1,
    )
    smoothed_signal_color = st.sidebar.color_picker(
        "Smoothed signal color",
        value="#ff5a1f",
    )
    show_peak_labels = st.sidebar.checkbox(
        "Show detected peaks (markers and labels)",
        value=True,
    )
    background_colormap = "inferno"
    if show_intensity_background:
        background_colormap = BACKGROUND_COLORMAP_OPTIONS[
            st.sidebar.selectbox(
                "Intensity background colormap",
                options=list(BACKGROUND_COLORMAP_OPTIONS),
                index=0,
                help=(
                    "Emission spectra: inferno, magma, plasma, viridis, turbo, hot, "
                    "and cividis. Inferno and magma work especially well on dark "
                    "backgrounds. Scientific-comparison maps are better suited to "
                    "positive/negative residuals than ordinary intensity data. "
                    "Intensity-map palettes suit 2D distributions. Rainbow and HSV "
                    "can create misleading visual boundaries; twilight maps suit "
                    "cyclic data."
                ),
            )
        ]
    if uploaded_file is None:
        st.markdown(
            '<div class="upload-guidance-card">'
            '<strong>Get started:</strong> Upload one or more '
            "<strong>TXT, CSV or DAT</strong> spectra using the sidebar."
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<section class="principal-guidance-card">'
            "<h4>Supported input</h4>"
            "<p>A text file with two columns: spectral position and intensity. "
            "Whitespace-, comma- and semicolon-separated files are supported.</p>"
            "</section>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<section class="principal-workflow-card">'
            "<h4>Analysis workflow</h4>"
            "<p>Upload emission spectrum → detect peaks → match electronic transitions → "
            "inspect the annotated plot → calculate CIE color coordinates → "
            "calculate light yield, calculate Judd–Ofelt parameters (Eu³⁺) "
            "and download the results.</p>"
            "</section>",
            unsafe_allow_html=True,
        )
        st.stop()

    ion_filter = None
    if ion_choice == "Auto-detect from filename":
        ion_filter = infer_ion_from_filename(uploaded_file.name, database)
    elif ion_choice != "All ions":
        ion_filter = ion_choice

    try:
        uploaded_data = uploaded_file.getvalue()
        spectrum_identity = hashlib.sha256(uploaded_data).hexdigest()[:12]
        cie_coordinates = None
        cie_error = None
        with tempfile.TemporaryDirectory() as temporary_directory:
            spectrum_path = Path(temporary_directory) / (
                f"uploaded_spectrum{Path(uploaded_file.name).suffix}"
            )
            spectrum_path.write_bytes(uploaded_data)
            df = read_spectrum(spectrum_path, axis_options[axis_label])
            try:
                cie_coordinates = _cie_color_function(
                    "calculate_cie_coordinates"
                )(
                    df["wavelength_nm"].to_numpy(float),
                    df["intensity"].to_numpy(float),
                )
            except (RuntimeError, ValueError) as exc:
                cie_error = str(exc)
            x_axis_limits = None
            if df.attrs.get("axis") == "wavelength_nm":
                wavelength_columns = st.sidebar.columns(2)
                wavelength_min = wavelength_columns[0].number_input(
                    "Eₘᵢₙ (nm)",
                    min_value=0.000001,
                    value=float(df["x"].min()),
                    step=1.0,
                    format="%.6f",
                    key=f"wavelength_emin_{spectrum_identity}",
                    help="Lower wavelength bound for the displayed spectrum.",
                )
                wavelength_max = wavelength_columns[1].number_input(
                    "Eₘₐₓ (nm)",
                    min_value=0.000001,
                    value=float(df["x"].max()),
                    step=1.0,
                    format="%.6f",
                    key=f"wavelength_emax_{spectrum_identity}",
                    help="Upper wavelength bound for the displayed spectrum.",
                )
                if wavelength_min >= wavelength_max:
                    st.sidebar.error("E_min must be less than E_max.")
                    st.stop()
                x_axis_limits = (wavelength_min, wavelength_max)
            intensity_columns = st.sidebar.columns(2)
            intensity_min = intensity_columns[0].number_input(
                "Intensityₘᵢₙ",
                value=float(df["intensity"].min()),
                format="%.6f",
                key=f"intensity_min_{spectrum_identity}",
                help="Lower intensity bound for the displayed spectrum.",
            )
            intensity_max = intensity_columns[1].number_input(
                "Intensityₘₐₓ",
                value=float(df["intensity"].max()),
                format="%.6f",
                key=f"intensity_max_{spectrum_identity}",
                help="Upper intensity bound for the displayed spectrum.",
            )
            if intensity_min > intensity_max:
                st.sidebar.error("Intensity_min cannot exceed Intensity_max.")
                st.stop()
            y_axis_limits = (intensity_min, intensity_max)
            applied_prominence = (
                prominence * (df["intensity"].max() - df["intensity"].min())
                if relative_prominence
                else prominence
            )
            smoothed, peaks = detect_peaks(
                df,
                smooth_window=smooth_window,
                prominence=applied_prominence,
                distance_points=distance_points,
                min_height=min_height,
            )
            peak_selection_key = (
                f"peak_selection_{spectrum_identity}_{smooth_window}_"
                f"{applied_prominence:.8g}_{distance_points}_{min_height}"
            )
            label_selection_key = f"{peak_selection_key}_labels"
            detected_peak_ids = (
                {int(peak_id) for peak_id in peaks["peak_id"].tolist()}
                if not peaks.empty else set()
            )
            st.session_state.setdefault(peak_selection_key, [])
            st.session_state.setdefault(
                label_selection_key, sorted(detected_peak_ids)
            )
            excluded_peak_ids = {
                int(peak_id)
                for peak_id in st.session_state[peak_selection_key]
                if int(peak_id) in detected_peak_ids
            }
            label_peak_ids = {
                int(peak_id)
                for peak_id in st.session_state[label_selection_key]
                if int(peak_id) in detected_peak_ids
            }

            peaks_all = peaks.copy()
            peaks = peaks.loc[
                ~peaks["peak_id"].astype(int).isin(excluded_peak_ids)
            ].copy()
            matches, catalog = match_peaks(
                peaks,
                database,
                max_matches=max_matches,
                ion_filter=ion_filter,
                tolerance_nm=tolerance_nm,
                tolerance_cm1=tolerance_cm1,
            )

            plot_path = Path(temporary_directory) / "annotated_spectrum.png"
            plot_results(
                df,
                smoothed,
                peaks,
                matches,
                plot_path,
                df.attrs.get("axis_label", axis_options[axis_label]),
                peak_label_fontsize=peak_label_fontsize,
                axis_label_fontsize=axis_label_fontsize,
                background_colormap=background_colormap,
                spectrum_linewidth=spectrum_linewidth,
                smoothed_signal_color=smoothed_signal_color,
                tick_label_fontsize=tick_label_fontsize,
                show_peak_labels=show_peak_labels,
                x_axis_limits=x_axis_limits,
                y_axis_limits=y_axis_limits,
                dark_background=dark_background,
                show_intensity_background=show_intensity_background,
                label_peak_ids=label_peak_ids,
            )
            plot_bytes = plot_path.read_bytes()
            publication_plot_path = Path(temporary_directory) / "publication_spectrum.png"
            plot_results(
                df,
                smoothed,
                peaks,
                matches,
                publication_plot_path,
                df.attrs.get("axis_label", axis_options[axis_label]),
                peak_label_fontsize=peak_label_fontsize,
                axis_label_fontsize=axis_label_fontsize,
                background_colormap=background_colormap,
                spectrum_linewidth=spectrum_linewidth,
                smoothed_signal_color=smoothed_signal_color,
                tick_label_fontsize=tick_label_fontsize,
                show_peak_labels=show_peak_labels,
                x_axis_limits=x_axis_limits,
                y_axis_limits=y_axis_limits,
                show_title=False,
                show_provisional_note=False,
                dark_background=dark_background,
                show_intensity_background=show_intensity_background,
                label_peak_ids=label_peak_ids,
            )
            publication_plot_bytes = publication_plot_path.read_bytes()
    except (OSError, ValueError, pd.errors.ParserError, ParseException) as exc:
        st.error(f"Could not analyze the uploaded spectrum: {exc}")
        st.stop()

    with st.expander(
        "CIE 1931 2° chromaticity coordinates",
        expanded=True,
        key="cie_section",
    ):
        st.caption(
            "Calculated by integrating the measured emission spectrum against "
            "the CIE 1931 2° standard-observer color-matching functions. "
            "Negative intensity values are clipped to zero for this calculation "
            "because spectral power cannot be negative; the uploaded data is "
            "otherwise unchanged. "
            "Accurate color coordinates require wavelength-dependent correction "
            "for the detector and optical response."
        )
        if cie_coordinates is None:
            st.warning(f"Could not calculate CIE coordinates: {cie_error}")
        else:
            coordinate_columns = st.columns(3)
            cie_coordinate_cards = (
                ("CIE x", cie_coordinates["cie_x"], "#1d4ed8"),
                ("CIE y", cie_coordinates["cie_y"], "#15803d"),
                ("CIE z", cie_coordinates["cie_z"], "#7e22ce"),
            )
            for column, (label, value, color) in zip(
                coordinate_columns, cie_coordinate_cards
            ):
                column.markdown(
                    f"""
                    <div class="cie-coordinate-card" style="--cie-accent: {color};">
                        <span class="cie-coordinate-label">{html.escape(label)}</span>
                        <span class="cie-coordinate-value">{value:.6f}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.caption(
                "Relative tristimulus values (XYZ): "
                f"{cie_coordinates['tristimulus_X']:.6g}, "
                f"{cie_coordinates['tristimulus_Y']:.6g}, "
                f"{cie_coordinates['tristimulus_Z']:.6g}; "
                f"integration range: "
                f"{cie_coordinates['wavelength_min_nm']:.3f}–"
                f"{cie_coordinates['wavelength_max_nm']:.3f} nm."
            )
            cie_csv = pd.DataFrame(
                [
                    {
                        "No": 1,
                        "Spectrum": Path(uploaded_file.name).name,
                        **cie_coordinates,
                    }
                ]
            ).to_csv(index=False).encode("utf-8")
            try:
                chromaticity_image = _cie_color_function(
                    "create_cie_chromaticity_image"
                )(
                    [
                        {
                            "No": 1,
                            "Spectrum": Path(uploaded_file.name).name,
                            **cie_coordinates,
                        }
                    ]
                )
            except (RuntimeError, ValueError) as exc:
                st.error(f"Could not create the CIE diagram: {exc}")
                st.download_button(
                    "Download CIE coordinates (CSV)",
                    data=cie_csv,
                    file_name="cie_1931_coordinates.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key=f"cie_coordinates_download_{spectrum_identity}",
                )
            else:
                cie_downloads = st.columns(2)
                cie_downloads[0].download_button(
                    "Download CIE coordinates (CSV)",
                    data=cie_csv,
                    file_name="cie_1931_coordinates.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key=f"cie_coordinates_download_{spectrum_identity}",
                )
                cie_downloads[1].download_button(
                    "Download CIE diagram (PNG)",
                    data=chromaticity_image,
                    file_name="cie_1931_chromaticity_diagram.png",
                    mime="image/png",
                    use_container_width=True,
                    key=f"cie_diagram_download_{spectrum_identity}",
                )

    render_apparent_xeol_yield(
        uploaded_file, df, axis_options[axis_label], spectrum_identity
    )
    render_absolute_xeol_yield(
        uploaded_file, df, axis_options[axis_label], spectrum_identity
    )

    matched_peak_count = (
        int(matches.loc[matches["status"].eq("CANDIDATE_MATCH"), "peak_id"].nunique())
        if not matches.empty
        else 0
    )
    summary_columns = st.columns(3)
    summary_columns[0].metric("Data points", f"{len(df):,}")
    summary_columns[1].metric("Detected peaks", f"{len(peaks):,}")
    summary_columns[2].metric("Peaks with candidates", f"{matched_peak_count:,}")

    st.image(plot_bytes, caption="Annotated spectrum plot", use_container_width=True)
    st.caption("Integration limits (edit per peak)")
    st.write(
        "Limits default to each peak's FWHM boundaries. Area uses the raw, "
        "un-baseline-corrected intensity and trapezoidal integration."
    )
    table_columns = st.columns([0.7, 0.8, 1.0, 1.5, 1.5, 1.2, 1.0])
    for column, label in zip(
        table_columns,
        (
            "Peak_id",
            "Selected",
            "X_peak",
            "Integration start (X1)",
            "Integration end (X2)",
            "Integrated area",
            "Show label",
        ),
    ):
        column.markdown(f"**{label}**")

    peaks_all = peaks_all.copy()
    integration_editor_key = (
        f"peak_integration_{spectrum_identity}_{smooth_window}_"
        f"{applied_prominence:.8g}_{distance_points}_{min_height}"
    )
    if peaks_all.empty:
        st.write("No peaks detected.")
    else:
        peak_selection_changed = False
        label_selection_changed = False
        for index, peak in peaks_all.iterrows():
            peak_id = int(peak["peak_id"])
            row_columns = st.columns([0.7, 0.8, 1.0, 1.5, 1.5, 1.2, 1.0])
            row_columns[0].write(int(peak["peak_id"]))
            was_selected = peak_id not in excluded_peak_ids
            is_selected = row_columns[1].checkbox(
                "Selected",
                value=was_selected,
                key=f"{integration_editor_key}_{peak_id}_selected",
                label_visibility="collapsed",
            )
            if is_selected:
                excluded_peak_ids.discard(peak_id)
            else:
                excluded_peak_ids.add(peak_id)
            peak_selection_changed = peak_selection_changed or (
                is_selected != was_selected
            )
            st.session_state[peak_selection_key] = sorted(excluded_peak_ids)

            row_columns[2].write(f"{peak['x_peak']:.6f}")
            integration_x1 = row_columns[3].number_input(
                "Integration start (X1)",
                value=float(peak["integration_x1"]),
                format="%.6f",
                label_visibility="collapsed",
                key=f"{integration_editor_key}_{peak_id}_x1",
            )
            integration_x2 = row_columns[4].number_input(
                "Integration end (X2)",
                value=float(peak["integration_x2"]),
                format="%.6f",
                label_visibility="collapsed",
                key=f"{integration_editor_key}_{peak_id}_x2",
            )
            try:
                integrated_area = integrate_spectrum_interval(
                    df, integration_x1, integration_x2
                )
            except (TypeError, ValueError) as exc:
                st.error(f"Could not calculate peak integrated area: {exc}")
                st.stop()
            row_columns[5].write(f"{integrated_area:.6g}")
            peaks_all.at[index, "integration_x1"] = integration_x1
            peaks_all.at[index, "integration_x2"] = integration_x2
            peaks_all.at[index, "integrated_area"] = integrated_area
            was_labeled = peak_id in label_peak_ids
            show_label = row_columns[6].checkbox(
                "Show label",
                value=was_labeled,
                key=f"{integration_editor_key}_{peak_id}_label",
                label_visibility="collapsed",
            )
            if show_label:
                label_peak_ids.add(peak_id)
            else:
                label_peak_ids.discard(peak_id)
            label_selection_changed = label_selection_changed or (
                show_label != was_labeled
            )
            st.session_state[label_selection_key] = sorted(label_peak_ids)

        peaks = peaks_all.loc[
            ~peaks_all["peak_id"].astype(int).isin(excluded_peak_ids)
        ].copy()
        if peak_selection_changed or label_selection_changed:
            st.rerun()

    show_judd_ofelt = uploaded_file is not None and ion_filter == "Eu3+"
    if show_judd_ofelt:
        st.markdown(
            '<div class="jo-main-heading jo-main-heading-inputs">'
            '<span class="jo-main-heading-kicker">Eu³⁺ spectroscopy</span>'
            '<div class="jo-main-heading-title">'
            "Judd–Ofelt parameters (Eu³⁺)"
            "</div></div>",
            unsafe_allow_html=True,
        )
        st.write(
            "Edit the transition wavelengths, integrated peak areas, refractive "
            "index, and lifetime below. The fields start with the supplied default "
            "values and are not automatically copied from the per-peak integration "
            "table. Verify that entered areas and units match the JO model."
        )
        jo_defaults = JuddOfeltInputs()
        jo_widget_key = f"judd_ofelt_{spectrum_identity}"

        st.markdown(
            '<div class="jo-section-heading jo-heading-wavelength">'
            "Electronic transition positions (nm)</div>",
            unsafe_allow_html=True,
        )
        wavelength_columns = st.columns(4)
        transition_wavelengths = {
            "Transition5D0_7F1": wavelength_columns[0].number_input(
                "⁵D₀ → ⁷F₁",
                min_value=0.000001,
                value=jo_defaults.Transition5D0_7F1,
                format="%.10g",
                key=f"{jo_widget_key}_Transition5D0_7F1",
            ),
            "Transition5D0_7F2": wavelength_columns[1].number_input(
                "⁵D₀ → ⁷F₂",
                min_value=0.000001,
                value=jo_defaults.Transition5D0_7F2,
                format="%.10g",
                key=f"{jo_widget_key}_Transition5D0_7F2",
            ),
            "Transition5D0_7F4": wavelength_columns[2].number_input(
                "⁵D₀ → ⁷F₄",
                min_value=0.000001,
                value=jo_defaults.Transition5D0_7F4,
                format="%.10g",
                key=f"{jo_widget_key}_Transition5D0_7F4",
            ),
            "Transition5D0_7F6": wavelength_columns[3].number_input(
                "⁵D₀ → ⁷F₆",
                min_value=0.000001,
                value=jo_defaults.Transition5D0_7F6,
                format="%.10g",
                key=f"{jo_widget_key}_Transition5D0_7F6_810nm",
            ),
        }

        st.markdown(
            '<div class="jo-section-heading jo-heading-areas">'
            "Integrated transition peak areas (S)</div>",
            unsafe_allow_html=True,
        )
        area_columns = st.columns(5)
        transition_areas = {
            "S5D0_7F0": area_columns[0].number_input(
                "S(⁵D₀ → ⁷F₀)",
                min_value=0.0,
                value=jo_defaults.S5D0_7F0,
                format="%.10g",
                key=f"{jo_widget_key}_S5D0_7F0",
            ),
            "S5D0_7F1": area_columns[1].number_input(
                "S(⁵D₀ → ⁷F₁)",
                min_value=0.000000000001,
                value=jo_defaults.S5D0_7F1,
                format="%.10g",
                key=f"{jo_widget_key}_S5D0_7F1",
            ),
            "S5D0_7F2": area_columns[2].number_input(
                "S(⁵D₀ → ⁷F₂)",
                min_value=0.000000000001,
                value=jo_defaults.S5D0_7F2,
                format="%.10g",
                key=f"{jo_widget_key}_S5D0_7F2",
            ),
            "S5D0_7F4": area_columns[3].number_input(
                "S(⁵D₀ → ⁷F₄)",
                min_value=0.0,
                value=jo_defaults.S5D0_7F4,
                format="%.10g",
                key=f"{jo_widget_key}_S5D0_7F4",
            ),
            "S5D0_7F6": area_columns[4].number_input(
                "S(⁵D₀ → ⁷F₆)",
                min_value=0.0,
                value=jo_defaults.S5D0_7F6,
                format="%.10g",
                key=f"{jo_widget_key}_S5D0_7F6",
            ),
        }

        st.markdown(
            '<div class="jo-section-heading jo-heading-material">'
            "Refractive index and lifetime</div>",
            unsafe_allow_html=True,
        )
        material_columns = st.columns(2)
        refractive_index = material_columns[0].number_input(
            "Refractive index (n)",
            min_value=0.000000000001,
            value=jo_defaults.n,
            format="%.10g",
            key=f"{jo_widget_key}_n",
        )
        lifetime_s = material_columns[1].number_input(
            "Lifetime (τ, s)",
            min_value=0.000000000001,
            value=0.00023,
            step=0.00001,
            format="%.5f",
            key=f"{jo_widget_key}_tau_s",
        )

        jo_inputs = JuddOfeltInputs(
            **transition_wavelengths,
            **transition_areas,
            n=refractive_index,
            tau_s=lifetime_s,
        )
        jo_results = calculate_judd_ofelt(jo_inputs)
        st.markdown(
            '<div class="jo-main-heading jo-main-heading-results">'
            '<span class="jo-main-heading-kicker">Calculated output</span>'
            '<div class="jo-main-heading-title">'
            "Result of calculated Judd-Ofelt (JO) parameters"
            "</div></div>",
            unsafe_allow_html=True,
        )
        result_columns = st.columns(4)
        jo_summary_cards = (
            ("Ω₂ × 10²⁰", "rho2", "Omega2", "#b45309"),
            ("Ω₄ × 10²⁰", "rho4", "Omega4", "#0369a1"),
            ("Ω₆ × 10²⁰", "rho6", "Omega6", "#7e22ce"),
        )
        for column, (label, scaled_key, raw_key, color) in zip(
            result_columns[:3], jo_summary_cards
        ):
            column.markdown(
                f"""
                <div class="jo-summary-card" style="--jo-accent: {color};">
                    <span class="jo-summary-label">{html.escape(label)}</span>
                    <span class="jo-summary-value">{jo_results[scaled_key]:.10g}</span>
                    <span class="jo-summary-detail">Unscaled Ω = {jo_results[raw_key]:.10g}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        result_columns[3].markdown(
            f"""
            <div class="jo-summary-card" style="--jo-accent: #be123c;">
                <span class="jo-summary-label">Intrinsic quantum yield (%)</span>
                <span class="jo-summary-value">{jo_results['eta_percent']:.10g}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander(
            "View all parameters calculated by the JO theory",
            key="jo_all_parameters",
        ):
            result_names = {
                "sigma01_cm^-1": "σ(⁵D₀→⁷F₁) (cm⁻¹)",
                "sigma02_cm^-1": "σ(⁵D₀→⁷F₂) (cm⁻¹)",
                "sigma04_cm^-1": "σ(⁵D₀→⁷F₄) (cm⁻¹)",
                "sigma06_cm^-1": "σ(⁵D₀→⁷F₆) (cm⁻¹)",
                "chi": "Refractive-index correction (χ)",
                "A01": "A(⁵D₀→⁷F₁)",
                "A02": "A(⁵D₀→⁷F₂)",
                "A04": "A(⁵D₀→⁷F₄)",
                "A06": "A(⁵D₀→⁷F₆)",
                "Omega2": "Unscaled Ω₂",
                "Omega4": "Unscaled Ω₄",
                "Omega6": "Unscaled Ω₆",
                "rho2": "Ω₂ × 10²⁰",
                "rho4": "Ω₄ × 10²⁰",
                "rho6": "Ω₆ × 10²⁰",
                "R02": "S(⁵D₀→⁷F₀) / S(⁵D₀→⁷F₂)",
                "Arad": "Radiative transition probability (A_rad)",
                "Atotal": "Total transition probability (A_total)",
                "Anr": "Non-radiative transition probability (A_nr)",
                "eta_percent": "Intrinsic quantum yield (%)",
                "nH2O": "nH₂O",
            }
            jo_parameters_table = pd.DataFrame(
                {
                    "Quantity": [result_names[name] for name in jo_results],
                    "Value": [value for value in jo_results.values()],
                }
            )
            st.dataframe(
                jo_parameters_table,
                hide_index=True,
                use_container_width=True,
            )
            st.download_button(
                "Save JO parameters table",
                jo_parameters_table.to_csv(index=False).encode("utf-8-sig"),
                file_name="judd_ofelt_parameters.csv",
                mime="text/csv",
                use_container_width=True,
                key="jo_parameters_download",
            )

    absorption_ions = {"Sm3+", "Er3+", "Nd3+", "Dy3+", "Tb3+"}
    if uploaded_file is not None and ion_filter in absorption_ions:
        superscript_ions = {
            "Sm3+": "Sm³⁺",
            "Er3+": "Er³⁺",
            "Nd3+": "Nd³⁺",
            "Dy3+": "Dy³⁺",
            "Tb3+": "Tb³⁺",
        }
        display_ion = superscript_ions[ion_filter]
        st.markdown(
            '<div class="jo-main-heading jo-main-heading-results">'
            '<span class="jo-main-heading-kicker">Absorption-based method</span>'
            '<div class="jo-main-heading-title">'
            f"Judd–Ofelt parameters ({display_ion})"
            "</div></div>",
            unsafe_allow_html=True,
        )
        st.write(
            "Provide an absorption spectrum and transition/reduced-matrix-element "
            "data. Experimental oscillator strengths are integrated in "
            "wavenumber; matrix elements must come from an independently "
            "established intermediate-coupling dataset."
        )

        absorption_file = st.file_uploader(
            "Absorption spectrum (two-column wavelength/absorbance or wavelength/molar epsilon)",
            type=["csv", "txt", "dat"],
            key=f"absorption_jo_spectrum_{spectrum_identity}",
        )
        absorption_kind = st.selectbox(
            "Absorption file quantity",
            ["Absorbance", "Molar absorption coefficient epsilon"],
            key=f"absorption_jo_quantity_{spectrum_identity}",
        )
        parameter_columns = st.columns(3)
        concentration_mol_l = parameter_columns[0].number_input(
            "Concentration (mol/L)",
            min_value=0.0,
            value=0.0,
            format="%.8g",
            key=f"absorption_jo_concentration_{spectrum_identity}",
        )
        path_length_cm = parameter_columns[1].number_input(
            "Optical path length (cm)",
            min_value=0.0,
            value=1.0,
            format="%.8g",
            key=f"absorption_jo_path_{spectrum_identity}",
        )
        refractive_index = parameter_columns[2].number_input(
            "Refractive index (n)",
            min_value=0.000001,
            value=1.5,
            format="%.8g",
            key=f"absorption_jo_n_{spectrum_identity}",
        )
        ground_j_defaults = {"Sm3+": 2.5, "Er3+": 7.5, "Nd3+": 4.5, "Dy3+": 7.5, "Tb3+": 6.0}
        ground_j = st.number_input(
            "Ground-state J",
            min_value=0.0,
            value=ground_j_defaults[ion_filter],
            format="%.1f",
            key=f"absorption_jo_ground_j_{spectrum_identity}",
        )
        baseline_correct = st.checkbox(
            "Subtract band-local baseline minimum",
            value=True,
            key=f"absorption_jo_baseline_{spectrum_identity}",
        )

        default_transitions = pd.DataFrame({
            "Transition": [
                f"{display_ion} transition 1",
                f"{display_ion} transition 2",
                f"{display_ion} transition 3",
                f"{display_ion} transition 4",
            ],
            "Band lower (nm)": [400.0, 500.0, 600.0, 700.0],
            "Band upper (nm)": [410.0, 510.0, 610.0, 710.0],
            "Center (cm^-1)": [24500.0, 19800.0, 16500.0, 14200.0],
            "U(2)^2": [0.0, 0.0, 0.0, 0.0],
            "U(4)^2": [0.0, 0.0, 0.0, 0.0],
            "U(6)^2": [0.0, 0.0, 0.0, 0.0],
            "f_exp manual (x10^-6)": [0.0, 0.0, 0.0, 0.0],
        })
        transition_table = st.data_editor(
            default_transitions,
            num_rows="dynamic",
            use_container_width=True,
            key=f"absorption_jo_transitions_{spectrum_identity}",
        )

        absorption_wavelength = None
        absorption_value = None
        if absorption_file is not None:
            try:
                if absorption_file.name.lower().endswith(".csv"):
                    try:
                        absorption_frame = pd.read_csv(absorption_file)
                    except Exception:
                        absorption_frame = pd.read_csv(absorption_file, sep=None, engine="python")
                else:
                    absorption_frame = pd.read_csv(absorption_file, sep=r"\s+", header=None)
                if absorption_frame.shape[1] < 2:
                    raise ValueError("Absorption data needs wavelength and intensity columns.")
                absorption_wavelength = absorption_frame.iloc[:, 0].to_numpy(float)
                absorption_value = absorption_frame.iloc[:, 1].to_numpy(float)
            except (OSError, ValueError, pd.errors.ParserError) as exc:
                st.error(f"Could not read the absorption spectrum: {exc}")

        fitted = None
        if absorption_wavelength is not None and absorption_value is not None:
            if absorption_kind == "Absorbance":
                if concentration_mol_l <= 0 or path_length_cm <= 0:
                    st.warning("Enter concentration and path length to convert absorbance to molar absorption coefficient.")
                else:
                    molar_epsilon = molar_absorption_from_absorbance(
                        absorption_value,
                        concentration_mol_l,
                        path_length_cm,
                    )
            else:
                molar_epsilon = absorption_value

            if (
                absorption_kind == "Molar absorption coefficient epsilon"
                or (concentration_mol_l > 0 and path_length_cm > 0)
            ):
                integrated = []
                f_exp = []
                for _, row in transition_table.iterrows():
                    try:
                        integral, _ = integrate_absorption_band(
                            absorption_wavelength,
                            molar_epsilon,
                            float(row["Band lower (nm)"]),
                            float(row["Band upper (nm)"]),
                            baseline_correct,
                        )
                        integrated.append(integral)
                        f_exp.append(experimental_oscillator_strength(integral))
                    except ValueError as exc:
                        integrated.append(np.nan)
                        f_exp.append(np.nan)
                        st.caption(f"{row['Transition']}: {exc}")
                transition_table = transition_table.copy()
                transition_table["Integrated epsilon"] = integrated
                transition_table["f_exp spectrum"] = f_exp

        usable = transition_table.dropna()
        if absorption_file is not None and "f_exp spectrum" in usable.columns:
            usable = usable[
                np.isfinite(usable["f_exp spectrum"].to_numpy(float))
                & (usable["f_exp spectrum"].to_numpy(float) > 0)
            ].copy()
            usable["f_exp"] = usable["f_exp spectrum"].to_numpy(float)
        else:
            usable = usable[
                usable["f_exp manual (x10^-6)"].to_numpy(float) > 0
            ].copy()
            usable["f_exp"] = (
                usable["f_exp manual (x10^-6)"].to_numpy(float) * 1e-6
            )

        usable = usable[
            (usable["U(2)^2"].to_numpy(float) >= 0)
            & (usable["U(4)^2"].to_numpy(float) >= 0)
            & (usable["U(6)^2"].to_numpy(float) >= 0)
        ]
        if len(usable) >= 3:
            try:
                fitted = fit_judd_ofelt(
                    usable["f_exp"].to_numpy(float),
                    usable["Center (cm^-1)"].to_numpy(float),
                    ground_j,
                    refractive_index,
                    usable["U(2)^2"].to_numpy(float),
                    usable["U(4)^2"].to_numpy(float),
                    usable["U(6)^2"].to_numpy(float),
                )
            except (TypeError, ValueError) as exc:
                st.error(f"Could not fit absorption-based JO parameters: {exc}")
        elif len(usable) > 0:
            st.info("At least three valid transitions are required for a JO fit.")

        if fitted is not None:
            st.markdown(
                '<div class="jo-section-heading jo-heading-material">'
                "Calculated absorption-based JO parameters</div>",
                unsafe_allow_html=True,
            )
            result_columns = st.columns(3)
            for column, name in zip(
                result_columns,
                ("Omega2", "Omega4", "Omega6"),
            ):
                column.metric(f"{name} × 10²⁰ (cm²)", f"{fitted[name]:.6g}")
            st.caption(
                f"RMS oscillator-strength residual: {fitted['rms']:.3e}; "
                f"matrix condition number: {fitted['condition_number']:.3g}"
            )
            fitting_table = usable[["Transition", "f_exp", "Center (cm^-1)"]].copy()
            fitting_table["f_calc"] = fitted["calculated_f"]
            fitting_table["absolute residual"] = fitted["residual"]
            st.dataframe(fitting_table, hide_index=True, use_container_width=True)

    csv_downloads = st.columns(3)
    csv_downloads[0].download_button(
        "Transition matches CSV",
        matches.to_csv(index=False),
        file_name="peak_transition_matches.csv",
        mime="text/csv",
        use_container_width=True,
    )
    csv_downloads[1].download_button(
        "Transition catalog CSV",
        catalog.to_csv(index=False),
        file_name="database_transition_catalog.csv",
        mime="text/csv",
        use_container_width=True,
    )
    csv_downloads[2].download_button(
        "Converted spectrum CSV",
        df.to_csv(index=False),
        file_name="spectrum_with_converted_energy.csv",
        mime="text/csv",
        use_container_width=True,
    )

    downloads = st.columns(3)
    downloads[0].download_button(
        "Detected peaks CSV",
        peaks.to_csv(index=False),
        file_name="detected_peaks.csv",
        mime="text/csv",
        use_container_width=True,
    )
    downloads[2].download_button(
        "Save plot",
        publication_plot_bytes,
        file_name="annotated_spectrum_300dpi.png",
        mime="image/png",
        help="Exported at 300 dpi with a 7 x 4.5 inch figure size.",
        key="publication_ready_plot_download",
        use_container_width=True,
    )

    st.markdown(
        """
        <section class="luminescence-references">
          <div class="references-heading">
            <span class="references-kicker">Citations &amp; acknowledgements</span>
            <h2>References</h2>
          </div>
          <div class="reference-card reference-card-primary">
            <div class="reference-number">01</div>
            <div class="reference-content">
              <p class="reference-note">If you use LuminescenceLab in your research, please cite:</p>
              <p class="reference-citation">Khan, L. U. et al. (2026). “Lighting up materials with X-rays: Advanced X-ray excited optical luminescence probe at the BM08-XAFS/XRF beamline, SESAME.” <em>IUCrJ</em>, <strong>13</strong>.</p>
              <a class="reference-link" href="https://journals.iucr.org/m/issues/2026/06/00/ro5048/index.html" target="_blank" rel="noopener noreferrer">View the manuscript <span aria-hidden="true">↗</span></a>
            </div>
          </div>
          <div class="reference-card reference-card-jo">
            <div class="reference-number">02</div>
            <div class="reference-content">
              <p class="reference-note">For work involving calculation of Judd–Ofelt (JO) parameters, also cite:</p>
              <p class="reference-citation">Khan, L. U. et al. (2014). “Red-green emitting and superparamagnetic nanomarkers containing Fe₃O₄ functionalized with calixarene and rare earth complexes.” <em>Inorganic Chemistry</em>, <strong>53</strong>(24), 12902–12910.</p>
              <a class="reference-link" href="https://doi.org/10.1021/ic5018856" target="_blank" rel="noopener noreferrer">https://doi.org/10.1021/ic5018856 <span aria-hidden="true">↗</span></a>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
