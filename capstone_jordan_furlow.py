"""ISM2411 Capstone — Retail Store Sales Analysis.

Author: Jordan Furlow
Analysis date: 2026-12-06

Business questions:
1. Which category generates the most gross sales, and does it lead in each region?
2. Which categories have the highest return-line share and the most refund dollars?
3. Do Corporate sales lines contain more units than Consumer sales lines, even
   when Office Supplies is excluded?

AI disclosure: OpenAI Codex inspected and cleaned the data, wrote the analysis
script, generated and checked the charts, and drafted the report and video guide.
"""

from pathlib import Path
import sys

import matplotlib
import pandas as pd

# A noninteractive backend lets the script run without a desktop display.
SHOW_CHARTS = "--show" in sys.argv[1:]
if not SHOW_CHARTS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter


# ── 1. LOAD ──────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "capstone_retail.csv"
CHART_DIR = PROJECT_DIR / "charts"
CHART_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head().to_string(index=False))
df.info()
print("\nRaw missing values:\n", df.isna().sum().to_string())
print("\nRaw descriptive statistics:\n", df.describe().to_string())

# Inspection (Module 13): 5,000 order lines and 6 columns with spaces/capitals.
# Dates include blanks, junk text, and valid U.S. and month-name alternatives.
# Prices are dollar strings with commas and negative values for returns.
# Category names have spacing/case issues plus Electronix and Furnitu Re.
# Region and quantity contain blanks. Quantities of 0 and 9999 are invalid.
# There are 40 exact duplicate rows. The file has no order or line ID.


# ── 2. CLEAN ─────────────────────────────────────────────────
# Use consistent column names. Remove exact duplicates before any cell edits
# so normalization and imputation cannot create new duplicate matches.
df.columns = df.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
duplicate_count = int(df.duplicated().sum())
df = df.drop_duplicates().copy()

# Parse valid ISO, U.S. month-first, and month-name dates. Blank and junk dates
# are excluded because these rows cannot be assigned to the 2025 reporting period.
source_dates = df["order_date"].astype("string").str.strip()
df["order_date"] = pd.to_datetime(source_dates, format="mixed", dayfirst=False, errors="coerce")
missing_dates = int(source_dates.isna().sum())
invalid_dates = int((source_dates.notna() & df["order_date"].isna()).sum())
non_iso = ~source_dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)
recovered_dates = int((non_iso & df["order_date"].notna()).sum())
df = df.dropna(subset=["order_date"]).copy()

# Remove currency formatting without touching the minus sign, which identifies
# returned merchandise. Unreadable prices cannot support a dollar calculation.
df["unit_price"] = pd.to_numeric(
    df["unit_price"].astype("string").str.replace(r"[$,]", "", regex=True),
    errors="coerce",
).astype(float)
invalid_prices = int(df["unit_price"].isna().sum())
df = df.dropna(subset=["unit_price"]).copy()
df["is_return"] = df["unit_price"].lt(0)

# A line for zero units has no meaningful sale or return. The isolated 9999
# values are placeholders. Legitimate bulk lines reach 60 units and stay in.
zero_or_negative = df["quantity_sold"].le(0)
placeholder = df["quantity_sold"].eq(9999)
invalid_quantity = zero_or_negative | placeholder
df = df.loc[~invalid_quantity].copy()

# Standardize case and surrounding spaces, then correct the two observed typos
# so they do not split category totals or the groups used to fill quantities.
df["product_category"] = df["product_category"].str.strip().str.title()
print("\nCategories before spelling fixes:\n", df["product_category"].value_counts().to_string())
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)

# Keep the dollars from lines with blank regions in storewide results without
# assigning them to a named region. The chart shows those dollars separately.
df["region"] = df["region"].fillna("Unknown")

# Estimate missing quantities with the rounded median for the same category
# and transaction type. Flag each estimate so results can be checked without it.
df["quantity_imputed"] = df["quantity_sold"].isna()
typical_quantity = df.groupby(["product_category", "is_return"])["quantity_sold"].transform("median")
df["quantity_sold"] = df["quantity_sold"].fillna(typical_quantity.round()).astype(int)

print("\nCleaning counts (each step uses the remaining rows):")
print(f"  Exact duplicates removed: {duplicate_count}")
print(f"  Dates removed: {missing_dates} blank, {invalid_dates} invalid")
print(f"  Valid non-ISO dates recovered: {recovered_dates}")
print(f"  Unreadable prices removed: {invalid_prices}")
print(f"  Invalid quantities removed: {zero_or_negative.sum()} at or below zero, {placeholder.sum()} at 9999")
print(f"  Missing regions labeled Unknown: {df['region'].eq('Unknown').sum()}")
print(f"  Missing quantities imputed: {df['quantity_imputed'].sum()}")
print(f"  Clean order lines: {len(df):,}")


# ── 3. DERIVED COLUMNS ───────────────────────────────────────
# Revenue stays signed in the cleaned file so gross sales, refunds, and net
# sales reconcile. Quantity is positive for both sales and returns.
df["revenue"] = (df["unit_price"] * df["quantity_sold"]).round(2)
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter
sales = df.loc[~df["is_return"]].copy()
returns = df.loc[df["is_return"]].copy()
gross_sales = sales["revenue"].sum()
refund_dollars = -returns["revenue"].sum()


# ── 4. DESCRIPTIVE SUMMARY ──────────────────────────────────
print("\nClean descriptive statistics:\n", df.describe().to_string())
print("\nGross sales by region (USD):")
print(sales.groupby("region")["revenue"].sum().sort_values(ascending=False).round(2).to_string())
print(f"\n{len(sales):,} sales lines and {len(returns):,} return lines")
print(f"Gross sales ${gross_sales:,.2f} | Refunds ${refund_dollars:,.2f} | Net sales ${df['revenue'].sum():,.2f}")

INK = "#192d43"
TEAL = "#08776e"
RUST = "#a73f24"
LIGHT_RUST = "#dca99b"
GRID = "#dbe3e9"
plt.rcParams.update({
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": GRID,
    "axes.axisbelow": True,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
})


def save_chart(figure, filename):
    """Save a chart before optionally displaying it."""
    figure.tight_layout()
    figure.savefig(CHART_DIR / filename, dpi=150, bbox_inches="tight", pad_inches=0.12)
    if SHOW_CHARTS:
        plt.show()
    plt.close(figure)


# ── 5. BUSINESS QUESTION 1 ───────────────────────────────────
# Which category generates the most gross sales, and does it lead in each region?
named_regions = ["East", "North", "South", "West"]
region_columns = named_regions + ["Unknown"]
category_region = sales.pivot_table(
    index="product_category", columns="region", values="revenue", aggfunc="sum", fill_value=0
).reindex(columns=region_columns, fill_value=0)
category_totals = category_region.sum(axis=1).sort_values(ascending=False)
category_region = category_region.loc[category_totals.index]
print("\n1. Gross sales by product category and region (USD):")
print(category_region.assign(Total=category_totals, Share=category_totals / gross_sales).round(3).to_string())
print("Regional leaders:\n", category_region[named_regions].idxmax().to_string())

fig, ax = plt.subplots(figsize=(8.6, 3.20))
fig.suptitle("Gross sales by product category and region", fontsize=15, fontweight="bold")
category_region.plot.barh(
    stacked=True, ax=ax, color=["#319b95", "#5383a6", "#275d82", "#163447", "#b7c2cc"],
    width=0.70, rot=0,
)
ax.invert_yaxis()
ax.set_xlabel("Gross sales (USD)")
ax.set_ylabel("Product category")
ax.set_xlim(0, category_totals.max() * 1.15)
ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value / 1000:,.0f}k"))
ax.grid(axis="x")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=5, frameon=False, fontsize=9)
for row, total in enumerate(category_totals):
    ax.annotate(f"${total / 1000:,.0f}k", (total, row), xytext=(5, 0),
                textcoords="offset points", va="center", fontsize=9, color=INK)
save_chart(fig, "01_gross_sales_by_category.png")
# Finding: Electronics generated $830,518 (41.0% of gross sales) and led all four named regions.


# ── 6. BUSINESS QUESTION 2 ───────────────────────────────────
# Which categories have the highest return-line share and the most refund dollars?
# Each denominator is all recorded lines for the category, including returns.
# Without original order IDs, these shares cannot be matched to individual sales.
return_summary = df.groupby("product_category")["is_return"].agg(
    return_lines="sum", total_lines="size"
)
return_summary["return_line_share"] = return_summary["return_lines"] / return_summary["total_lines"]
return_summary["refund_dollars"] = -returns.groupby("product_category")["revenue"].sum()
return_summary["refund_dollars"] = return_summary["refund_dollars"].fillna(0)
return_summary = return_summary.sort_values("return_line_share", ascending=False)
print("\n2. Return-line share and refund dollars by category:")
print(return_summary.assign(return_line_share=return_summary["return_line_share"].map("{:.2%}".format)).to_string())

fig, (share_ax, refund_ax) = plt.subplots(1, 2, figsize=(8.6, 3.28), sharey=True)
fig.suptitle("Recorded returns by product category", fontsize=15, fontweight="bold")
colors = [RUST if category == "Furniture" else LIGHT_RUST for category in return_summary.index]
share_ax.barh(return_summary.index, return_summary["return_line_share"], color=colors, height=0.66)
refund_ax.barh(return_summary.index, return_summary["refund_dollars"], color=colors, height=0.66)
share_ax.invert_yaxis()
share_ax.set_ylabel("Product category")
share_ax.set_xlabel("Return lines / all category lines")
refund_ax.set_xlabel("Refund dollars (USD)")
share_ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
refund_ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value / 1000:,.0f}k"))
share_ax.set_xlim(0, return_summary["return_line_share"].max() * 1.23)
refund_ax.set_xlim(0, return_summary["refund_dollars"].max() * 1.32)
for axis, field, fmt in [
    (share_ax, "return_line_share", ".1%"),
    (refund_ax, "refund_dollars", ",.0f"),
]:
    axis.grid(axis="x")
    for row, value in enumerate(return_summary[field]):
        label = f"${value:{fmt}}" if field == "refund_dollars" else f"{value:{fmt}}"
        axis.annotate(label, (value, row), xytext=(5, 0), textcoords="offset points",
                      va="center", fontsize=9, color=INK)
save_chart(fig, "02_returns_by_category.png")
# Finding: Furniture had the highest return-line share (10.5%) and refund dollars ($21,679).


# ── 7. BUSINESS QUESTION 3 ───────────────────────────────────
# Do Corporate sales lines contain more units than Consumer sales lines, even
# when Office Supplies is excluded? There is no order ID, so the unit is a line.
segments = ["Consumer", "Corporate"]
segment_sales = sales.loc[sales["customer_segment"].isin(segments)]
other_products = segment_sales.loc[segment_sales["product_category"].ne("Office Supplies")]
all_product_stats = segment_sales.groupby("customer_segment")["quantity_sold"].agg(["mean", "size"])
other_product_stats = other_products.groupby("customer_segment")["quantity_sold"].agg(["mean", "size"])
segment_means = pd.DataFrame({
    "All categories": all_product_stats["mean"],
    "Excluding Office Supplies": other_product_stats["mean"],
}).T[segments]
print("\n3. Mean units and sales-line counts by segment:")
print("All categories:\n", all_product_stats.round(3).to_string())
print("Excluding Office Supplies:\n", other_product_stats.round(3).to_string())
known_quantities = segment_sales.loc[~segment_sales["quantity_imputed"]]
print("Observed quantities only (all categories):\n",
      known_quantities.groupby("customer_segment")["quantity_sold"].mean().round(3).to_string())

fig, ax = plt.subplots(figsize=(8.6, 3.25))
fig.suptitle("Average units per sales line by customer segment", fontsize=15, fontweight="bold")
segment_means.plot.bar(ax=ax, color=["#59738a", TEAL], width=0.54, rot=0)
ax.set_xlabel("Product categories included")
ax.set_ylabel("Mean units per sales line")
ax.set_ylim(0, segment_means.max().max() * 1.24)
ax.grid(axis="y")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9)
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.2f", padding=4, color=INK, fontsize=10)
save_chart(fig, "03_units_by_segment.png")
# Finding: Corporate lines averaged 5.37 units versus 2.59 for Consumer, and
# Corporate still led 3.75 to 1.83 after Office Supplies was excluded.


# ── 8. SAVE CLEAN DATA ───────────────────────────────────────
df.to_csv(PROJECT_DIR / "data" / "clean_data.csv", index=False, float_format="%.2f")
print("\nCapstone complete. Clean data saved to data/clean_data.csv.")
