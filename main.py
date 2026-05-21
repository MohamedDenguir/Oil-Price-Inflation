import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as sp_stats
import requests
import tkinter as tk
from tkinter import ttk

# -------------------------------------------------------

# Graph style settings
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 7)
plt.rcParams['font.size'] = 12

# -------------------------------------------------------

start_year = 2000
end_year = 2024

# FRED API key (free) : create your account on https://fred.stlouisfed.org/
# then go to "My Account" > "API Keys" > "Request API Key"
FRED_API_KEY = "your_api_key_here"

# -------------------------------------------------------

# We ask the FRED API to give us the monthly Brent oil price
url = "https://api.stlouisfed.org/fred/series/observations"
params = {"series_id": "POILBREUSDM", "api_key": FRED_API_KEY, "file_type": "json",
          "observation_start": f"{start_year}-01-01", "observation_end": f"{end_year}-12-31", "frequency": "a",
          "aggregation_method": "avg"}

response = requests.get(url, params=params)
data = response.json()

# Transform the API response into a clean table
oil_df = pd.DataFrame(data["observations"])
oil_df = oil_df[["date", "value"]]
oil_df.columns = ["Year", "Oil_Price"]

# Convert the year column to an integer
oil_df["Year"] = pd.to_datetime(oil_df["Year"]).dt.year

# Convert prices to numbers and remove the missing data (".")
oil_df = oil_df[oil_df["Oil_Price"] != "."]
oil_df["Oil_Price"] = oil_df["Oil_Price"].astype(float)

# -------------------------------------------------------


inflation = pd.read_csv('API_FP.CPI.TOTL.ZG_DS2_en_csv_v2_115367.csv', skiprows=4)

# Get the list of all available countries
countries = sorted(list(inflation["Country Name"].unique()))

years = [str(year) for year in range(start_year, end_year)]

# -------------------------------------------------------

selected_countries = []

# This function extracts the inflation for a country
# and returns it as a table with Year and Inflation columns.
def get_inflation_for_country(country):
    row = inflation[inflation["Country Name"] == country]
    values = row[years].values.flatten()
    df = pd.DataFrame({"Year": [int(y) for y in years], "Inflation": values})
    # Remove years where data is missing
    df = df.dropna()
    df["Inflation"] = df["Inflation"].astype(float)
    return df


def compare_countries():
    if len(selected_countries) == 0:
        return

    number_of_countries = len(selected_countries)
    # Create one graph per country, side by side
    fig, axes = plt.subplots(1, number_of_countries, figsize=(6 * number_of_countries, 5))

    if number_of_countries == 1:
        axes = [axes]

    for i, country in enumerate(selected_countries):
        # Get inflation data for this country
        inflation_df = get_inflation_for_country(country)
        # Merge oil and inflation data on the Year column and keeping the only yers where we have both oil and inflation
        # date
        merged = pd.merge(oil_df, inflation_df, on="Year")

        best_r = 0
        best_lag = 0

        # We test lags from 0 to 3 years and keep the best correlation
        for lag in range(0, 4):
            # we use the shift command to move the column by a lag
            oil_lagged = merged["Oil_Price"].shift(lag)
            temp_df = pd.DataFrame({"Oil": oil_lagged, "Inf": merged["Inflation"]}).dropna()

            if len(temp_df) > 5:
                r, p = sp_stats.pearsonr(temp_df["Oil"], temp_df["Inf"])
                if abs(r) > abs(best_r):
                    best_r = r
                    best_lag = lag

        # Use the best lag for the final analysis
        oil_lagged_best = merged["Oil_Price"].shift(best_lag)
        final_df = pd.DataFrame({"Year": merged["Year"], "Oil": oil_lagged_best, "Inflation": merged["Inflation"]
        }).dropna()

        r_value, p_value = sp_stats.pearsonr(final_df["Oil"], final_df["Inflation"])

        # -------------------------------------------------------

        # GRAPH : Two lines on the same chart, with two Y axes
        # Left axis = inflation (%), Right axis = oil price (USD)
        ax1 = axes[i]
        # we use the twinx command to creates a second Y axis on the right side
        ax2 = ax1.twinx()

        # Plot inflation on the left axis
        ax1.plot(final_df["Year"], final_df["Inflation"], color="steelblue", linewidth=2.5, marker='o', markersize=4,
                 label="Inflation (%)")
        ax1.set_ylabel("Inflation (%)", color="steelblue")
        ax1.tick_params(axis='y', labelcolor="steelblue")

        # Plot oil price on the right axis
        ax2.plot(final_df["Year"], final_df["Oil"], color="darkorange", linewidth=2.5, marker='s', markersize=4,
                 label=f"Oil Price (lag={best_lag}y)")
        ax2.set_ylabel("Oil Price (USD)", color="darkorange")
        ax2.tick_params(axis='y', labelcolor="darkorange")

        # Title with correlation result
        significance = "significant" if p_value < 0.05 else "not significant"
        axes[i].set_title(
            f"{country}\nr = {r_value:.2f} | p = {p_value:.3f} ({significance})\nBest lag: {best_lag} year(s)",
            fontweight='bold', fontsize=11
        )
        axes[i].set_xlabel("Year")
        axes[i].tick_params(axis='x', rotation=45)

        # Print results in the terminal as well
        print(f"\n{country}")
        print(f"  Best lag : {best_lag} year(s)")
        print(f"  Correlation (r) : {round(r_value, 2)}")
        print(f"  P-value : {round(p_value, 3)} → {significance}")

    plt.suptitle("Oil Price vs Inflation by Country (2000–2024)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

# -------------------------------------------------------

#Evolution of oil price (no country needed)
# we highlighte key events : 2008 crisis, Covid 2020, Ukraine war 2022.
def show_oil_evolution():
    plt.figure(figsize=(12, 5))
    plt.plot(oil_df["Year"], oil_df["Oil_Price"], color="darkorange", linewidth=3, marker='o')

    # Add annotations for major events
    events = {2008: "2008\nFinancial Crisis", 2014: "2014\nOil Glut", 2020: "2020\nCovid", 2022: "2022\nUkraine War"}

    for year, label in events.items():
        year_data = oil_df[oil_df["Year"] == year]
        if not year_data.empty:
            price = year_data["Oil_Price"].values[0]
            plt.annotate(label, xy=(year, price), xytext=(year, price), fontsize=9, ha='center', color='gray')

    plt.title("Brent Oil Price Evolution (2000–2024)", fontweight='bold')
    plt.xlabel("Year")
    plt.ylabel("Price (USD/barrel)")
    plt.tight_layout()
    plt.show()

# -------------------------------------------------------

def add_country():
    country = country_combobox.get()
    if country not in selected_countries:
        if len(selected_countries) < 5:
            selected_countries.append(country)
            selected_label.config(text=", ".join(selected_countries))


def remove_country():
    country = country_combobox.get()
    if country in selected_countries:
        selected_countries.remove(country)
        selected_label.config(text=", ".join(selected_countries))
        if len(selected_countries) == 0:
            selected_label.config(text="No countries selected")


window = tk.Tk()
window.title("Oil Price & Inflation Comparator")
window.geometry("800x500")

title_label = tk.Label(window, text="Oil Price & Inflation Comparator", font=("Arial", 16, "bold"))
title_label.pack(pady=20)

country_combobox = ttk.Combobox(window, values=countries, width=50, state="readonly")
country_combobox.pack(pady=10)

add_button = tk.Button(window, text="Add Country", command=add_country)
add_button.pack(pady=5)

remove_button = tk.Button(window, text="Remove Country", command=remove_country)
remove_button.pack(pady=5)

compare_button = tk.Button(window, text="Compare Countries", command=compare_countries)
compare_button.pack(pady=5)

oil_button = tk.Button(window, text="Show Oil Price Evolution (2000-2024)", command=show_oil_evolution)
oil_button.pack(pady=5)

selected_title = tk.Label(window, text="Selected countries :")
selected_title.pack()

selected_label = tk.Label(window, text="No countries selected")
selected_label.pack(pady=10)

window.mainloop()