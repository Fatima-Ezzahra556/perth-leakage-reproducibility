from importlib.util import find_spec
import subprocess
import sys

verified_versions = {
    "numpy": "2.3.5",
    "pandas": "2.2.3",
    "scipy": "1.17.0",
    "matplotlib": "3.10.8",
}
packages_to_install = []
for package in verified_versions:
    if find_spec(package) is None:
        packages_to_install.append(package)
if packages_to_install:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--quiet",
        *packages_to_install,
    ])

from datetime import date
from html import escape
from io import BytesIO
from pathlib import Path
import math
import platform

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm, rankdata, theilslopes

try:
    from IPython import get_ipython
    from IPython.display import HTML, Image, display
    shell = get_ipython()
    IN_NOTEBOOK = shell is not None and hasattr(shell, "kernel")
except ImportError:
    IN_NOTEBOOK = False

print(
    f"Python {platform.python_version()} | NumPy {np.__version__} | "
    f"pandas {pd.__version__} | SciPy {scipy.__version__} | "
    f"Matplotlib {matplotlib.__version__}"
)

manuscript_tables = {}
supplementary_tables = {}
figure_pngs = {}
figure_directory = Path.cwd() / "Perth_Figures"

def show_table(title, table):
    if IN_NOTEBOOK:
        display(HTML(
            "<p><strong>" + escape(title) + "</strong></p>"
            '<div style="overflow-x:auto">'
            + table.to_html(index=False, escape=True, border=0)
            + "</div>"
        ))
    else:
        print("\n" + title)
        print(table.to_string(index=False))

def show_figure(fig, number, title, tight=True):
    figure_directory.mkdir(exist_ok=True)
    stem = figure_directory / f"Figure_{number}_Perth"
    image_buffer = BytesIO()
    options = {"bbox_inches": "tight"} if tight else {}
    fig.savefig(image_buffer, format="png", dpi=600, **options)
    figure_pngs[number] = image_buffer.getvalue()
    stem.with_suffix(".png").write_bytes(figure_pngs[number])
    fig.savefig(stem.with_suffix(".pdf"), **options)
    if IN_NOTEBOOK:
        display(HTML("<p><strong>Figure " + str(number) + ". "
                     + escape(title) + "</strong></p>"))
        display(Image(data=figure_pngs[number],
                      width=670 if number == 3 else 900))
    else:
        print(f"\nFigure {number}. {title}")
        print(stem.with_suffix(".png"))
        print(stem.with_suffix(".pdf"))
    plt.close(fig)

# Annual inputs, reconstruction and trend analysis
historical = pd.DataFrame({
    "Period": [
        "2012-13","2013-14","2014-15","2015-16","2016-17","2017-18",
        "2018-19","2019-20","2020-21","2021-22","2022-23","2023-24"
    ],
    "A2_mains_km": [
        13673,13859,15000,14431,14542,14677,
        14767,14768,14866,14967,15108,15186
    ],
    "C4_connected_properties_000": [
        763.498,786.959,807.600,825.266,841.000,854.364,
        864.800,874.888,890.700,901.396,912.230,923.740
    ],
    "A8_breaks_bursts_leaks_per_100km": [
        13.3,13.4,15.0,12.0,13.1,11.1,
        11.6,11.5,10.9,10.2,10.2,12.0
    ],
    "A9_ILI": [
        1.70,1.60,1.60,1.60,1.80,1.70,
        1.80,1.80,1.50,1.9884,1.81,1.90
    ],
    "A10_L_service_connection_day": [
        81.06,77.87,79.70,78.00,87.00,83.60,
        85.00,84.72,71.68,94.95,87.02,89.00
    ],
    "A11_kL_km_day": [
        4.00,3.89,4.00,4.00,4.00,4.24,
        4.30,4.37,3.75,5.12,4.58,4.70
    ]
})

def fy_days(period):
    y = int(period[:4])
    return (date(y+1, 6, 30) - date(y, 7, 1)).days + 1

historical["Days_in_FY"] = historical["Period"].map(fy_days)

historical["Annual_real_loss_ML"] = (
    historical["A11_kL_km_day"]
    * historical["A2_mains_km"]
    * historical["Days_in_FY"]
    / 1000
)

historical["Annual_real_loss_365_ML"] = (
    historical["A11_kL_km_day"]
    * historical["A2_mains_km"]
    * 365
    / 1000
)

historical["Identity_UARL_ML"] = (
    historical["Annual_real_loss_ML"] / historical["A9_ILI"]
)

def mann_kendall(x):
    x = np.asarray(x, dtype=float)
    n = len(x)

    S = 0.0
    for i in range(n - 1):
        S += np.sign(x[i+1:] - x[i]).sum()

    _, counts = np.unique(x, return_counts=True)

    tie_term = sum(
        c * (c - 1) * (2 * c + 5)
        for c in counts if c > 1
    )

    var_s = (
        n * (n - 1) * (2 * n + 5) - tie_term
    ) / 18

    if S > 0:
        z = (S - 1) / math.sqrt(var_s)
    elif S < 0:
        z = (S + 1) / math.sqrt(var_s)
    else:
        z = 0.0

    p = 2 * (1 - norm.cdf(abs(z)))
    tau = 2 * S / (n * (n - 1))

    slopes = [
        (x[j] - x[i]) / (j - i)
        for i in range(n - 1)
        for j in range(i + 1, n)
    ]

    sen = float(np.median(slopes))

    return S, var_s, z, p, tau, sen

def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0

    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)

    return adjusted

def rank_autocorrelation(ranks, max_lag=3):
    y = np.asarray(ranks, dtype=float) - np.mean(ranks)
    denominator = np.dot(y, y)

    return np.array(
        [1.0] +
        [
            np.dot(y[:-lag], y[lag:]) / denominator
            for lag in range(1, max_lag + 1)
        ]
    )

def hamed_rao(x, max_lag=3, alpha=0.05):
    x = np.asarray(x, dtype=float)
    n = len(x)

    S, var_s, _, _, _, sen = mann_kendall(x)

    t = np.arange(1, n + 1, dtype=float)
    ranks = rankdata(x - sen * t, method="average")

    acf = rank_autocorrelation(ranks, max_lag)

    bound = norm.ppf(1 - alpha / 2) / math.sqrt(n)

    correction_sum = sum(
        (n - lag)
        * (n - lag - 1)
        * (n - lag - 2)
        * acf[lag]
        for lag in range(1, max_lag + 1)
        if abs(acf[lag]) > bound
    )

    factor = (
        1
        + 2 * correction_sum
        / (n * (n - 1) * (n - 2))
    )

    modified_var = var_s * factor

    if S > 0:
        z = (S - 1) / math.sqrt(modified_var)
    elif S < 0:
        z = (S + 1) / math.sqrt(modified_var)
    else:
        z = 0.0

    p = 2 * (1 - norm.cdf(abs(z)))

    return p, factor

trend_series = [
    ("Annual real loss", "Annual_real_loss_ML"),
    ("A11", "A11_kL_km_day"),
    ("A10", "A10_L_service_connection_day"),
    ("ILI", "A9_ILI")
]

trend_rows = []

for name, column in trend_series:
    S, var_s, z, p, tau, sen = mann_kendall(
        historical[column]
    )

    hr_p, hr_factor = hamed_rao(
        historical[column]
    )

    trend_rows.append([
        name, S, tau, sen, p, hr_p, hr_factor
    ])

trend = pd.DataFrame(
    trend_rows,
    columns=[
        "Series",
        "S",
        "Kendall_tau",
        "Sen_slope",
        "raw_p",
        "HR_p",
        "HR_factor"
    ]
)

trend["Holm_p"] = holm_adjust(
    trend["raw_p"]
)

trend["HR_Holm_p"] = holm_adjust(
    trend["HR_p"]
)

def evaluate_trend_sensitivity(data, indicators):
    # Use the first calendar year of each financial year as the time coordinate.
    years = data["Period"].str[:4].astype(int).to_numpy()
    interval_rows = []
    for name, column in indicators:
        fit = theilslopes(data[column].to_numpy(), years, alpha=0.95)
        interval_rows.append({
            "Series": name,
            "Sen_slope": fit.slope,
            "CI_95_lower": fit.low_slope,
            "CI_95_upper": fit.high_slope,
        })

    omission_rows = []
    for position, period in enumerate(data["Period"]):
        keep = np.arange(len(data)) != position
        subset_years = years[keep]
        subset_rows = []
        for name, column in indicators:
            values = data.loc[keep, column].to_numpy()
            score, _, _, raw_p, _, _ = mann_kendall(values)
            # Keep the actual year gap for pairs spanning an omitted year.
            slope = theilslopes(values, subset_years).slope
            subset_rows.append({
                "Omitted_financial_year": period,
                "Series": name,
                "MK_S": score,
                "Sen_slope": slope,
                "Raw_p": raw_p,
            })
        adjusted = holm_adjust([row["Raw_p"] for row in subset_rows])
        for row, adjusted_p in zip(subset_rows, adjusted, strict=True):
            row["Holm_p"] = adjusted_p
        omission_rows.extend(subset_rows)

    return pd.DataFrame(interval_rows), pd.DataFrame(omission_rows)

trend_slope_intervals, trend_leave_one_year_out = evaluate_trend_sensitivity(
    historical, trend_series
)

np.testing.assert_allclose(trend_slope_intervals["Sen_slope"], trend["Sen_slope"])

full_record_trend = trend.merge(
    trend_slope_intervals[["Series", "CI_95_lower", "CI_95_upper"]],
    on="Series",
    validate="one_to_one",
)

# Reference-year and scenario calculations
reference = historical.iloc[-1]

CARL_ML = float(
    reference["Annual_real_loss_ML"]
)

ILI_REF = float(
    reference["A9_ILI"]
)

UARL_ML = CARL_ML / ILI_REF

TECHNICAL_GAP_ML = (
    CARL_ML - UARL_ML
)

A2_REF_KM = float(
    reference["A2_mains_km"]
)

DAYS_REF = int(
    reference["Days_in_FY"]
)

best_index = historical[
    "A11_kL_km_day"
].idxmin()

BEST_A11 = float(
    historical.loc[
        best_index,
        "A11_kL_km_day"
    ]
)

BEST_A11_PERIOD = str(
    historical.loc[
        best_index,
        "Period"
    ]
)

HIST_ANCHOR_LOSS_ML = (
    BEST_A11
    * A2_REF_KM
    * DAYS_REF
    / 1000
)

HIST_ANCHOR_R = (
    CARL_ML - HIST_ANCHOR_LOSS_ML
) / TECHNICAL_GAP_ML

scenario = pd.DataFrame({
    "Scenario": [
        "Reference",
        "25%",
        "Historical anchor",
        "50%",
        "75%",
        "90%"
    ],
    "r": [
        0.00,
        0.25,
        HIST_ANCHOR_R,
        0.50,
        0.75,
        0.90
    ]
})

scenario["Remaining_loss_ML"] = (
    UARL_ML
    + TECHNICAL_GAP_ML
    * (1 - scenario["r"])
)

scenario.loc[
    scenario["Scenario"] == "Historical anchor",
    "Remaining_loss_ML"
] = HIST_ANCHOR_LOSS_ML

scenario["Reduction_ML"] = (
    CARL_ML
    - scenario["Remaining_loss_ML"]
)

scenario["A11"] = (
    scenario["Remaining_loss_ML"]
    * 1000
    / (A2_REF_KM * DAYS_REF)
)

scenario["ILI"] = (
    scenario["Remaining_loss_ML"]
    / UARL_ML
)

LRMC_REF = 3.60

EI_REF = 1.77

SWIS_EF = 0.53

CARBON_VALUE_REF = 56.0

def consequence(loss_ml):
    replacement_aud_million = (
        loss_ml
        * 1000
        * LRMC_REF
        / 1e6
    )

    energy_gwh = (
        loss_ml
        * 1000
        * EI_REF
        / 1e6
    )

    carbon_kt = (
        energy_gwh
        * SWIS_EF
    )

    societal_aud_million = (
        carbon_kt
        * 1000
        * CARBON_VALUE_REF
        / 1e6
    )

    return (
        replacement_aud_million,
        energy_gwh,
        carbon_kt,
        societal_aud_million
    )

scenario[
    [
        "Replacement_AUDm",
        "Energy_GWh",
        "Carbon_ktCO2e",
        "Societal_AUD2023m"
    ]
] = scenario["Remaining_loss_ML"].apply(
    lambda x: pd.Series(consequence(x))
)

scenario[
    [
        "Replacement_reduction_AUDm",
        "Energy_reduction_GWh",
        "Carbon_reduction_ktCO2e",
        "Societal_reduction_AUD2023m"
    ]
] = scenario["Reduction_ML"].apply(
    lambda x: pd.Series(consequence(x))
)

LRMC_VALUES = {
    "FY2023": 3.06,
    "FY2024": 3.60,
    "FY2025": 3.30
}

ENERGY_VALUES = {
    "2018-19": 1.57,
    "2023-24": 1.77,
    "2016-17": 2.41
}

SOCIETAL_CARBON_VALUES = {
    "Low": 44.0,
    "Central": 56.0,
    "High": 66.0
}

assert np.isclose(
    historical.loc[0, "Annual_real_loss_ML"],
    19962.58
)

assert np.isclose(
    CARL_ML,
    26122.9572
)

assert np.isclose(
    UARL_ML,
    13748.924842105263
)

assert np.isclose(
    TECHNICAL_GAP_ML,
    12374.032357894737
)

assert BEST_A11 == 3.75

assert BEST_A11_PERIOD == "2020-21"

assert np.allclose(
    trend["HR_factor"],
    1.0
)

anchor = scenario.loc[
    scenario["Scenario"]
    == "Historical anchor"
].iloc[0]

ili_cases = [round(ILI_REF + offset, 2) for offset in (-0.05, 0.0, 0.05)]

ili_sensitivity = pd.DataFrame({"ILI": ili_cases})

ili_sensitivity["UARL_GL_per_year"] = (CARL_ML / 1000) / ili_sensitivity["ILI"]

ili_sensitivity["Technical_gap_GL_per_year"] = (
    CARL_ML / 1000 - ili_sensitivity["UARL_GL_per_year"]
)

historical_loss_365_ml = BEST_A11 * A2_REF_KM * 365 / 1000

carl_365_ml = float(reference["Annual_real_loss_365_ML"])

day_count_sensitivity = pd.DataFrame({
    "Days": [DAYS_REF, 365],
    "CARL_GL_per_year": [CARL_ML / 1000, carl_365_ml / 1000],
    "Historical_anchor_GL_per_year": [
        HIST_ANCHOR_LOSS_ML / 1000, historical_loss_365_ml / 1000
    ],
})

day_count_sensitivity["Reduction_GL_per_year"] = (
    day_count_sensitivity["CARL_GL_per_year"]
    - day_count_sensitivity["Historical_anchor_GL_per_year"]
)

# Manuscript Table 2
# Table 2 uses display rounding after the reconstruction.
table_2_rows = []
for row in historical.itertuples():
    ili = f"{row.A9_ILI:.2f}"
    if row.A9_ILI != round(row.A9_ILI, 2):
        ili = f"{row.A9_ILI:.4f}"
    table_2_rows.append([
        row.Period.replace("-", "–"),
        f"{row.A2_mains_km:,}", str(row.Days_in_FY),
        f"{row.A11_kL_km_day:.2f}",
        f"{row.Annual_real_loss_ML / 1000:.1f}",
        f"{row.A10_L_service_connection_day:.2f}", ili,
    ])
manuscript_tables[2] = pd.DataFrame(table_2_rows, columns=[
    "Financial year",
    "Reported mains length A2 (km)",
    "Days in financial year",
    "Reported A11 (kL km⁻¹ day⁻¹)",
    "Reconstructed annual real losses (GL year⁻¹)",
    "Reported A10 (L service connection⁻¹ day⁻¹)",
    "Reported ILI"
])
show_table("Table 2. Reported indicators and reconstructed annual real losses in Perth, 2012–13 to 2023–24", manuscript_tables[2])


# Manuscript Table 3
# Table 3 combines the full-record tests and Sen confidence intervals.
units = [
    "ML year⁻²", "kL km⁻¹ day⁻¹ year⁻¹",
    "L connection⁻¹ day⁻¹ year⁻¹", "ILI units year⁻¹",
]
table_3_rows = []
for position, row in enumerate(full_record_trend.itertuples()):
    slope_places = [2, 3, 2, 3][position]
    interval_places = [2, 3, 3, 3][position]
    name = "Reconstructed annual real losses" if position == 0 else row.Series
    estimate = (
        f"{row.Sen_slope:.{slope_places}f} "
        f"({row.CI_95_lower:.{interval_places}f} to "
        f"{row.CI_95_upper:.{interval_places}f}) {units[position]}"
    )
    classification = "Positive tendency"
    if row.Holm_p < 0.05:
        classification = "Increasing trend"
    table_3_rows.append([
        name, f"{row.S:.0f}", f"{row.Kendall_tau:.3f}", estimate,
        f"{row.raw_p:.3f}", f"{row.Holm_p:.3f}",
        f"{row.HR_Holm_p:.3f}", classification,
    ])
manuscript_tables[3] = pd.DataFrame(table_3_rows, columns=[
    "Series",
    "S",
    "Kendall’s τₐ",
    "Sen slope (95% CI)",
    "Raw p",
    "Holm-adjusted p",
    "Hamed–Rao adjusted p",
    "Classification"
])
show_table("Table 3. Temporal trend assessment of reconstructed annual real losses and reported leakage indicators in Perth", manuscript_tables[3])


# Manuscript Tables 4 and 5
scenario_labels = {
    "Reference": "2023–24 reference",
    "25%": "Illustrative 25%",
    "Historical anchor": "Perth historical A11 anchor",
    "50%": "Illustrative 50%",
    "75%": "Illustrative 75%",
    "90%": "Illustrative 90%",
}
table_4_rows = []
table_5_rows = []
for row in scenario.itertuples():
    label = scenario_labels[row.Scenario]
    table_4_rows.append([
        label, f"{row.r * 100:.1f}",
        f"{row.Remaining_loss_ML / 1000:.2f}",
        f"{row.Reduction_ML / 1000:.2f}",
        f"{row.A11:.3f}", f"{row.ILI:.3f}",
    ])
    if row.Scenario != "Reference":
        table_5_rows.append([
            label, f"{row.Replacement_reduction_AUDm:.2f}",
            f"{row.Energy_reduction_GWh:.2f}",
            f"{row.Carbon_reduction_ktCO2e:.2f}",
            f"{row.Societal_reduction_AUD2023m:.3f}",
        ])
manuscript_tables[4] = pd.DataFrame(table_4_rows, columns=[
    "Scenario",
    "Technical gap reduced (%)",
    "Remaining annual real losses (GL year⁻¹)",
    "Reduction from reconstructed 2023–24 CARL (GL year⁻¹)",
    "Scenario A11 (kL km⁻¹ day⁻¹)",
    "Scenario ILI"
])
manuscript_tables[5] = pd.DataFrame(table_5_rows, columns=[
    "Scenario",
    "Replacement-value consequence reduction (AUD million year⁻¹)",
    "Allocated electricity reduction (GWh year⁻¹)",
    "Location-based emissions reduction (kt CO₂-e year⁻¹)",
    "Societal carbon value reduction (million AUD year⁻¹, 2023 prices)"
])
show_table("Table 4. Perth historically anchored and illustrative technical-gap scenarios", manuscript_tables[4])
show_table("Table 5. Estimated reductions in replacement value, allocated electricity, electricity-related emissions and societal carbon value", manuscript_tables[5])


# Supplementary Tables S1 and S2
table_s1_rows = []
for row in trend_leave_one_year_out.itertuples():
    places = 2 if row.Series == "Annual real loss" else 4
    table_s1_rows.append([
        row.Omitted_financial_year.replace("-", "–"),
        row.Series.replace("Annual real loss", "Annual real losses"),
        f"{row.MK_S:.0f}", f"{row.Sen_slope:.{places}f}",
        f"{row.Raw_p:.4f}", f"{row.Holm_p:.4f}",
    ])

full = trend.set_index("Series")
table_s2_rows = [[
    "None (full record)",
    f"{full.at['Annual real loss', 'Sen_slope']:.2f}",
    f"{full.at['Annual real loss', 'Holm_p']:.4f}",
    f"{full.at['A11', 'Sen_slope']:.3f}",
    f"{full.at['A11', 'Holm_p']:.4f}",
]]
for period, group in trend_leave_one_year_out.groupby(
    "Omitted_financial_year", sort=False
):
    group = group.set_index("Series")
    table_s2_rows.append([
        period.replace("-", "–"),
        f"{group.at['Annual real loss', 'Sen_slope']:.2f}",
        f"{group.at['Annual real loss', 'Holm_p']:.4f}",
        f"{group.at['A11', 'Sen_slope']:.3f}",
        f"{group.at['A11', 'Holm_p']:.4f}",
    ])
supplementary_tables[1] = pd.DataFrame(table_s1_rows, columns=[
    "Omitted financial year",
    "Series",
    "MK S",
    "Sen slope",
    "Raw p",
    "Holm-adjusted p"
])
show_table("Table S1. Leave-one-financial-year-out sensitivity of the Perth leakage trend analysis.", supplementary_tables[1])

supplementary_tables[2] = pd.DataFrame(table_s2_rows, columns=[
    "Financial year omitted",
    "Real-loss Sen slope (ML year⁻²)",
    "Real-loss adjusted p",
    "A11 Sen slope (kL km⁻¹ day⁻¹ year⁻¹)",
    "A11 adjusted p"
])
show_table("Table S2. Sensitivity of the reconstructed annual real-loss and A11 trends to omission of individual financial years", supplementary_tables[2])


# Supplementary Table S3
table_s3_rows = []

for row in ili_sensitivity.itertuples():
    label = f"{row.ILI:.2f}"
    if row.ILI == ILI_REF:
        label += " (reported)"
    table_s3_rows.append([
        label, f"{row.UARL_GL_per_year:.2f}",
        f"{row.Technical_gap_GL_per_year:.2f}",
    ])

supplementary_tables[3] = pd.DataFrame(table_s3_rows, columns=[
    "ILI",
    "Identity-derived UARL (GL year⁻¹)",
    "Technical gap (GL year⁻¹)"
])

show_table("Table S3. Sensitivity of the 2023–24 accounting reference and technical gap to the assumed ILI", supplementary_tables[3])

# Supporting numerical results
consequence_columns = [
    "Replacement value (AUD million year⁻¹)",
    "Allocated electricity (GWh year⁻¹)",
    "Location-based emissions (kt CO₂-e year⁻¹)",
    "Societal carbon value (AUD million year⁻¹, 2023 prices)",
]
consequence_summary = pd.DataFrame([
    ["2023–24 reference", *consequence(CARL_ML)],
    ["Historical scenario", *consequence(HIST_ANCHOR_LOSS_ML)],
    ["Reference minus historical scenario",
     *consequence(CARL_ML - HIST_ANCHOR_LOSS_ML)],
], columns=["Case", *consequence_columns])
consequence_display = consequence_summary.copy()
for column in consequence_columns[:3]:
    consequence_display[column] = consequence_display[column].map("{:.2f}".format)
consequence_display[consequence_columns[3]] = (
    consequence_display[consequence_columns[3]].map("{:.3f}".format)
)
show_table("Reference-year and historical-scenario consequences",
           consequence_display)

reduction = CARL_ML - HIST_ANCHOR_LOSS_ML
parameter_rows = []
for period, value in LRMC_VALUES.items():
    parameter_rows.append([
        "Adjusted new-source water cost", period,
        f"{value:.2f} AUD kL⁻¹", "Replacement-value reduction",
        f"{reduction * value / 1000:.2f}", "AUD million year⁻¹",
    ])
for period, value in ENERGY_VALUES.items():
    energy = reduction * value / 1000
    parameter_rows.append([
        "Corporate electricity intensity", period,
        f"{value:.2f} kWh m⁻³", "Allocated electricity reduction",
        f"{energy:.2f}", "GWh year⁻¹",
    ])
    parameter_rows.append([
        "Corporate electricity intensity", period,
        f"{value:.2f} kWh m⁻³", "Location-based emissions reduction",
        f"{energy * SWIS_EF:.2f}", "kt CO₂-e year⁻¹",
    ])
carbon_reduction = consequence(reduction)[2]
for label, value in SOCIETAL_CARBON_VALUES.items():
    parameter_rows.append([
        "Societal carbon value", label,
        f"{value:.0f} AUD t⁻¹ CO₂-e, 2023 prices",
        "Societal carbon value reduction",
        f"{carbon_reduction * value / 1000:.3f}",
        "AUD million year⁻¹, 2023 prices",
    ])
parameter_sensitivity = pd.DataFrame(parameter_rows, columns=[
    "Input varied", "Alternative", "Input value",
    "Consequence", "Estimated difference", "Output unit",
])
show_table("One-parameter-at-a-time sensitivity", parameter_sensitivity)

day_display = day_count_sensitivity.copy()
for column in day_display.columns[1:]:
    day_display[column] = day_display[column].map("{:.3f}".format)
show_table("Actual-day and 365-day sensitivity", day_display)

diagnostic_rows = []
for name, column in trend_series:
    values = historical[column].to_numpy()
    slope = mann_kendall(values)[5]
    detrended_ranks = rankdata(
        values - slope * np.arange(1, len(values) + 1),
        method="average",
    )
    acf = rank_autocorrelation(detrended_ranks, max_lag=3)[1:]
    diagnostic_rows.append([
        name, *acf,
        norm.ppf(0.975) / math.sqrt(len(values)),
        hamed_rao(values)[1],
    ])
hr_diagnostics = pd.DataFrame(diagnostic_rows, columns=[
    "Series", "Lag 1", "Lag 2", "Lag 3",
    "Absolute screening threshold", "Variance correction factor",
])
show_table("Hamed–Rao screening diagnostics", hr_diagnostics.round(6))

omitted = trend_leave_one_year_out
annual_omissions = omitted.loc[omitted["Series"].eq("Annual real loss")]
a11_omissions = omitted.loc[omitted["Series"].eq("A11")]
volume_increase = (
    historical["Annual_real_loss_ML"].iloc[-1]
    / historical["Annual_real_loss_ML"].iloc[0] - 1
) * 100
show_table("Changes and omission counts", pd.DataFrame([
    ["Increase in reconstructed annual losses",
     f"{volume_increase:.1f}%"],
    ["Increase in reported A11",
     f"{(historical['A11_kL_km_day'].iloc[-1] / historical['A11_kL_km_day'].iloc[0] - 1) * 100:.1f}%"],
    ["Increase in reported mains length",
     f"{(A2_REF_KM / historical['A2_mains_km'].iloc[0] - 1) * 100:.1f}%"],
    ["Increase in reported connected properties",
     f"{(reference['C4_connected_properties_000'] / historical['C4_connected_properties_000'].iloc[0] - 1) * 100:.1f}%"],
    ["Annual-loss omissions with Holm-adjusted p < 0.05",
     f"{annual_omissions['Holm_p'].lt(0.05).sum()} of 12"],
    ["A11 omissions with Holm-adjusted p < 0.05",
     f"{a11_omissions['Holm_p'].lt(0.05).sum()} of 12"],
    ["Historical-scenario difference relative to reference losses",
     f"{reduction / CARL_ML * 100:.1f}%"],
    ["Historical-scenario difference relative to accounting gap",
     f"{HIST_ANCHOR_R * 100:.1f}%"],
], columns=["Quantity", "Result"]))

# Figures 1 and 2
HISTORY_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
}

def plot_history(years, values, slope, extreme_index, annotation, series_label,
                 ylabel, marker_size, vertical_padding):
    x = np.arange(len(years))
    intercept = np.median(values - slope * x)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(
        x, values, color="#1f77b4", marker="o", linewidth=1.8,
        markersize=5, label=series_label,
    )
    ax.plot(
        x, intercept + slope * x, color="#ff7f0e", linestyle="--",
        linewidth=1.4, label="Sen trend",
    )
    ax.scatter(
        x[extreme_index], values[extreme_index], color="#1f77b4",
        marker="D", s=marker_size, zorder=5,
    )
    ax.text(
        0.98, 0.99, annotation, transform=ax.transAxes,
        ha="right", va="top", fontsize=14, fontweight="bold", linespacing=1.04,
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "white",
            "edgecolor": "0.50",
            "linewidth": 1.05,
        },
    )

    ax.set_xticks(x, years, rotation=40, ha="right", fontsize=14, fontweight="medium")
    ax.set_xlabel("Financial year")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.20)
    ax.legend(frameon=False, loc="upper left")
    lower, upper = vertical_padding
    span = np.ptp(values)
    ax.set_ylim(values.min() - lower * span, values.max() + upper * span)
    fig.tight_layout()
    return fig, ax

# Figures 1 and 2 use the revised manuscript's colours, canvas and annotations.
with plt.rc_context(plt.rcParamsDefault):
    plt.rcParams.update(HISTORY_STYLE)
    years = historical["Period"].str.replace("-", "–").to_numpy()
    losses = historical["Annual_real_loss_ML"].to_numpy() / 1000
    a11 = historical["A11_kL_km_day"].to_numpy()
    slopes = trend.set_index("Series")["Sen_slope"]
    peak = int(np.argmax(losses))
    minimum = int(np.argmin(a11))

    fig1, _ = plot_history(
        years, losses, round(slopes["Annual real loss"], 2) / 1000, peak,
        f"Maximum: {losses[peak]:.2f} GL year⁻¹ ({years[peak]})\n"
        f"{years[-1]}: {losses[-1]:.2f} GL year⁻¹",
        "Annual real losses", "Annual real losses (GL year⁻¹)",
        55, (0.10, 0.20),
    )
    show_figure(fig1, 1, "Reconstructed annual real losses in Perth")
    fig2, _ = plot_history(
        years, a11, round(slopes["A11"], 3), minimum,
        f"Best observed A11: {a11[minimum]:.2f} kL km⁻¹ day⁻¹\n"
        f"Observed in {years[minimum]}",
        "Reported A11", "A11 (kL km⁻¹ day⁻¹)",
        65, (0.15, 0.22),
    )
    show_figure(fig2, 2, "Reported daily real losses per kilometre")

# Figure 3
BLUE = "#1f77b4"

ORANGE = "#ff7f0e"

REFERENCE = "#575757"

HIGHLIGHTS = {
    "2020-21": ("D", BLUE),
    "2021-22": ("s", ORANGE),
}

def plot_omission():
    slopes = trend_leave_one_year_out.to_dict('records')
    full = trend.set_index('Series')['Sen_slope'].to_dict()
    years = sorted({row["Omitted_financial_year"] for row in slopes})
    x = list(range(len(years)))
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
    })

    fig, (annual_ax, a11_ax) = plt.subplots(2, 1, figsize=(6.7, 4.75), sharex=True)
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.23, top=0.87, hspace=0.46)
    panels = (
        (
            annual_ax, "Annual real loss", "(a) Reconstructed annual real losses",
            "Sen slope\n(ML year⁻²)", (525, 630), (540, 580, 620), "%d",
        ),
        (
            a11_ax, "A11", "(b) Reported A11",
            "Sen slope\n(kL km⁻¹ day⁻¹ year⁻¹)", (0.0675, 0.0825),
            (0.070, 0.075, 0.080), "%.3f",
        ),
    )
    for ax, series, title, ylabel, limits, ticks, tick_format in panels:
        by_year = {
            row["Omitted_financial_year"]: float(row["Sen_slope"])
            for row in slopes if row["Series"] == series
        }
        ax.axhline(full[series], color=REFERENCE, linestyle="--", linewidth=1.25, zorder=2)
        ordinary = [i for i, year in enumerate(years) if year not in HIGHLIGHTS]
        ax.scatter(ordinary, [by_year[years[i]] for i in ordinary], s=30, color=BLUE, zorder=3)
        for year, (marker, color) in HIGHLIGHTS.items():
            ax.scatter(
                years.index(year), by_year[year], s=53, marker=marker,
                facecolor=color, edgecolor="#2A2A2A", linewidth=0.8, zorder=4,
            )
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=6)
        ax.set_ylabel(ylabel, linespacing=1.14)
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FormatStrFormatter(tick_format))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.87", linewidth=0.65)
        ax.tick_params(axis="both", length=3, width=0.8)

    a11_ax.set_xlim(-0.5, len(years) - 0.5)
    a11_ax.set_xticks(x, years, rotation=40, ha="right", rotation_mode="anchor")
    for label, year in zip(a11_ax.get_xticklabels(), years, strict=True):
        if year in HIGHLIGHTS:
            label.set_fontweight("bold")
    a11_ax.set_xlabel("Omitted financial year", labelpad=7)
    fig.align_ylabels()

    legend = [
        Line2D([0], [0], color=REFERENCE, linestyle="--", linewidth=1.25,
               label="Full-record slope"),
        Line2D([0], [0], linestyle="none", marker="D", color=BLUE,
               markeredgecolor="#2A2A2A", label="2020-21 omitted"),
        Line2D([0], [0], linestyle="none", marker="s", color=ORANGE,
               markeredgecolor="#2A2A2A", label="2021-22 omitted"),
    ]
    fig.legend(
        handles=legend, loc="upper center", bbox_to_anchor=(0.55, 0.985),
        ncol=3, frameon=False, handletextpad=0.6, columnspacing=1.4,
    )

    show_figure(fig, 3, 'Sensitivity of Sen’s slope to omitting one financial year', tight=False)

with plt.rc_context(plt.rcParamsDefault):
    plot_omission()

# Figure 4
SCENARIO_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
}

ANNOTATION_BOX = {
    "boxstyle": "round,pad=0.35",
    "facecolor": "white",
    "edgecolor": "0.75",
}

def plot_scenarios():
    table = scenario.assign(
        Gap_reduction_percent=scenario["r"] * 100,
        Remaining_loss_GL=scenario["Remaining_loss_ML"] / 1000,
    )
    is_anchor = table["Scenario"].eq("Historical anchor")
    illustrative = table.loc[~is_anchor].sort_values("r")
    anchor = table.loc[is_anchor].iloc[0]
    x = anchor.Gap_reduction_percent
    y = anchor.Remaining_loss_GL
    uarl = UARL_ML / 1000

    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.plot(
        illustrative["Gap_reduction_percent"], illustrative["Remaining_loss_GL"],
        marker="o", markersize=5, linewidth=1.8, label="Illustrative scenarios",
    )
    ax.scatter(x, y, marker="D", s=85, zorder=6, label="Perth historical A11 anchor")
    ax.axvline(x, linestyle="--", linewidth=1, alpha=0.5)
    ax.axhline(uarl, linestyle=":", linewidth=1.2, label="UARL technical reference")
    ax.text(
        x + 3, y + 0.8,
        f"Historical anchor\n{x:.1f}% of technical gap\n{y:.2f} GL year⁻¹",
        ha="left", va="bottom", fontsize=9, bbox=ANNOTATION_BOX,
    )
    for row in illustrative.loc[illustrative["r"].gt(0)].itertuples():
        percent = row.Gap_reduction_percent
        ax.annotate(
            f"{percent:.0f}%", (percent, row.Remaining_loss_GL),
            xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5,
        )
    ax.set_xlabel("CARL–UARL technical gap reduced (%)")
    ax.set_ylabel("Remaining annual real losses (GL year⁻¹)")
    ax.set_xlim(-3, 95)
    ax.set_ylim(min(uarl, table["Remaining_loss_GL"].min()) - 0.7, table["Remaining_loss_GL"].max() + 2)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis="y", alpha=0.20)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    show_figure(fig, 4, "Perth historical scenario and illustrative gap reductions")

with plt.rc_context(SCENARIO_STYLE):
    plot_scenarios()

# Numerical validation
assert len(historical) == 12
assert len(trend_leave_one_year_out) == 48
assert historical["Period"].is_unique
np.testing.assert_allclose(
    [CARL_ML, UARL_ML, TECHNICAL_GAP_ML, HIST_ANCHOR_LOSS_ML],
    [26122.9572, 13748.924842105263, 12374.032357894737, 20842.785],
    rtol=1e-12,
)
np.testing.assert_allclose(trend["HR_factor"], 1.0)
assert int(annual_omissions["Holm_p"].lt(0.05).sum()) == 12
assert int(a11_omissions["Holm_p"].lt(0.05).sum()) == 7
assert annual_omissions["Sen_slope"].gt(0).all()
assert a11_omissions["Sen_slope"].gt(0).all()
assert set(manuscript_tables) == {2, 3, 4, 5}
assert set(supplementary_tables) == {1, 2, 3}
assert set(figure_pngs) == {1, 2, 3, 4}
assert manuscript_tables[5].iloc[1, 3] == "4.95"
assert manuscript_tables[5].iloc[1, 4] == "0.277"
