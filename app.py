# =================================================================
# Dashboard - Layanah Hamadneh
# Countries Dashboard (Streamlit)
# Reads cleaned_countries.csv (and model_predictions.csv for the
# Model tab) and shows interactive charts, maps and tables.
# Run locally with:  streamlit run app.py
# =================================================================

import os                          # used to check whether the model file exists

import numpy as np                 # maths helpers (log10, choosing values with np.where)
import pandas as pd                # reading the CSV and working with tables
import plotly.express as px        # quick interactive charts (bar, scatter, pie, maps...)
import plotly.graph_objects as go  # lower-level charts (used for the radar chart and markers)
import streamlit as st             # turns this script into a web dashboard

# Page settings: browser tab title, and use the full width of the screen
st.set_page_config(page_title="Countries Dashboard", layout="wide")
# Big title at the top of the page
st.title("Countries Dashboard")
# Small grey line under the title explaining the data source
st.caption("Data: REST Countries API, cleaned by our team. Use the sidebar to filter every chart at once.")

# Name of the data file: the cleaned data plus the team's engineered features
# (made by the feature engineering notebook)
DATA_FILE = "featured_countries.csv"

# Same colour for each region in every chart (Okabe-Ito colour-blind-safe palette)
REGION_COLORS = {
    "Africa": "#E69F00", "Americas": "#009E73", "Asia": "#0072B2",
    "Europe": "#CC79A7", "Oceania": "#56B4E9", "Antarctic": "#999999",
}
# Tell Plotly to use these colours by default whenever a chart is coloured by region
px.defaults.color_discrete_map = REGION_COLORS
# Name of the model output file made by Person 2's notebook
MODEL_FILE = "model_predictions.csv"  # saved by Person 2's model notebook


# ---------------------------------------------------------------
# 1. Load data (cached so filters stay fast)
# ---------------------------------------------------------------
# @st.cache_data remembers the result, so the CSV is read once,
# not again every time someone clicks a filter
@st.cache_data
def load_data():
    # keep_default_na=False keeps Namibia's ISO code "NA" from turning into a null
    df = pd.read_csv(DATA_FILE, keep_default_na=False)

    # Safety fixes for known issues in the features file (they do nothing once
    # the feature notebook is fixed, so they are safe to leave in):
    # Countries labelled "No borders" / "No official language" / "No currency"
    # must count as 0, not 1
    df.loc[df["borders"] == "No borders", "num_of_bordering_countries"] = 0
    df.loc[df["languages"] == "No official language", "num_of_official_languages"] = 0
    df.loc[df["currencies"] == "No currency", "num_of_currencies"] = 0
    # Namibia's 2-letter code "NA" is lost if the notebook loads the CSV without
    # keep_default_na=False; put it back
    df.loc[(df["codes.alpha_3"] == "NAM") & (df["codes.alpha_2"] == ""), "codes.alpha_2"] = "NA"

    # Short names used in the rest of this app, copied from the team's features:
    df["density"] = df["population_density"]                   # Feature 1
    df["language_count"] = df["num_of_official_languages"]     # Feature 2
    df["border_count"] = df["num_of_bordering_countries"]      # Feature 3
    df["currency_count"] = df["num_of_currencies"]             # Feature 4
    # Features 5 and 6 (population_category, area_category) are used as they are

    # Extra display-only columns worked out from the data:
    # Turn border codes (e.g. "FRA, ESP") into country names (e.g. "France, Spain")
    # First build a lookup: 3-letter code -> country name
    code_to_name = dict(zip(df["codes.alpha_3"], df["country"]))
    # Then replace each code with its name (if a code isn't found, keep the code)
    df["neighbours"] = df["borders"].apply(
        lambda b: "None" if b in ("No borders", "")
        else ", ".join(code_to_name.get(c.strip(), c.strip()) for c in b.split(","))
    )
    # Number of time zones = how many times "UTC" appears in the timezones text
    df["timezone_count"] = df["timezones"].str.count("UTC")
    # Give the finished table back to whoever called this function
    return df


def explode_list(data, col, skip):
    """One row per item in a comma-separated column (e.g. one row per language)."""
    # Keep only the columns we need, as a copy so the original isn't changed
    items = data[["country", "region", col]].copy()
    # Split text like "English, French" into a list ["English", "French"]
    items[col] = items[col].str.split(", ")
    # Give each list item its own row (Canada becomes two rows: English, French)
    items = items.explode(col)
    # Remove placeholder labels such as "No currency" before counting
    return items[~items[col].isin(skip)]


# Load the data (runs load_data once, then uses the cached copy)
df = load_data()

# Measures the user can choose in dropdowns:
# left side = name shown on screen, right side = column name in the data
METRICS = {
    "Population": "population",
    "Area (km²)": "area.kilometers",
    "Population density (people/km²)": "density",
    "Number of land borders": "border_count",
    "Number of official languages": "language_count",
    "Number of currencies": "currency_count",
    "Number of time zones": "timezone_count",
}

# ---------------------------------------------------------------
# 2. Sidebar filters (every chart below uses filtered_df)
# ---------------------------------------------------------------
# Heading at the top of the left-hand sidebar
st.sidebar.header("Filters")

# List of every region in the data, in alphabetical order
all_regions = sorted(df["region"].unique())
# Multi-choice box for regions; all regions are ticked to start with
regions = st.sidebar.multiselect("Region", all_regions, default=all_regions)

# Radio buttons to choose which kind of places to include
status = st.sidebar.radio(
    "Status",
    ["All", "Sovereign countries only", "Dependencies only"],
)

# Tick box to show only countries with no coastline
landlocked_only = st.sidebar.checkbox("Landlocked only")

# Size groups from the engineered category features (Features 5 and 6)
SIZE_ORDER = ["Small", "Medium", "Large", "Very Large"]
pop_sizes = st.sidebar.multiselect("Population size", SIZE_ORDER, default=SIZE_ORDER,
                                   help="Small: up to 1M · Medium: 1M–10M · "
                                        "Large: 10M–50M · Very Large: over 50M")
area_sizes = st.sidebar.multiselect("Area size", SIZE_ORDER, default=SIZE_ORDER,
                                    help="Small: up to 100,000 km² · Medium: up to 1M km² · "
                                         "Large: up to 10M km² · Very Large: over 10M km²")

# Start from the rows whose region is ticked
filtered_df = df[df["region"].isin(regions)]
# Then narrow down by status if the user picked one
if status == "Sovereign countries only":
    filtered_df = filtered_df[filtered_df["classification.sovereign"]]
elif status == "Dependencies only":
    filtered_df = filtered_df[filtered_df["classification.dependency"]]
# Then keep only landlocked countries if the box is ticked
if landlocked_only:
    filtered_df = filtered_df[filtered_df["landlocked"]]
# Then keep only the chosen population and area size groups
filtered_df = filtered_df[filtered_df["population_category"].isin(pop_sizes)
                          & filtered_df["area_category"].isin(area_sizes)]

# If the filters leave nothing, show a message and stop drawing the rest of the page
if filtered_df.empty:
    st.warning("No countries match these filters. Try changing them in the sidebar.")
    st.stop()

# ---------------------------------------------------------------
# 3. Headline numbers
# ---------------------------------------------------------------
# Four boxes side by side
c1, c2, c3, c4 = st.columns(4)
# How many rows are left after filtering
c1.metric("Countries & territories", len(filtered_df))
# Total population, with commas (e.g. 8,132,903,907)
c2.metric("Total population", f"{filtered_df['population'].sum():,}")
# Median area (the middle value), no decimals
c3.metric("Median area (km²)", f"{filtered_df['area.kilometers'].median():,.0f}")
# Median density, one decimal place
c4.metric("Median density (people/km²)", f"{filtered_df['density'].median():,.1f}")


def style_map(fig):
    """Shared look for both maps: country outlines, light ocean, no frame,
    Antarctica cropped, legend under the map."""
    # Map background settings
    fig.update_geos(
        showcountries=True, countrycolor="#bbbbbb",    # grey country borders
        showcoastlines=True, coastlinecolor="#999999",  # darker grey coastlines
        showland=True, landcolor="#f2f2f2",             # pale grey land
        showocean=True, oceancolor="#e6f0f7",           # light blue sea
        showframe=False, lataxis_range=[-58, 85],       # no box; cut off Antarctica
    )
    # Chart size, small margins, and the legend centred underneath
    fig.update_layout(
        height=560, margin={"l": 0, "r": 0, "t": 10, "b": 0},
        legend={"orientation": "h", "y": -0.05, "x": 0.5, "xanchor": "center",
                "title": None},
    )
    # Return the styled map so it can be displayed
    return fig

# ---------------------------------------------------------------
# 4. Tabs
# ---------------------------------------------------------------
# Create the six tabs across the top of the page
tab_charts, tab_map, tab_profile, tab_diversity, tab_table, tab_model = st.tabs(
    ["Charts", "Map", "Country profile", "Languages & currencies", "Data table", "Model"]
)

# ----- Charts tab ------------------------------------------------
# Everything indented under this line appears in the "Charts" tab
with tab_charts:
    # Key facts for the current filters
    st.subheader("Key facts")
    # Places with at least one person (needed for a fair "most crowded")
    populated = filtered_df[filtered_df["population"] > 0]
    # idxmax() finds the row with the highest value; .loc[] fetches that row
    biggest = filtered_df.loc[filtered_df["population"].idxmax()]
    largest = filtered_df.loc[filtered_df["area.kilometers"].idxmax()]
    # If no populated places are left, fall back to the biggest one
    densest = populated.loc[populated["density"].idxmax()] if not populated.empty else biggest
    most_nb = filtered_df.loc[filtered_df["border_count"].idxmax()]
    # Four boxes: the country name is the big value, the number is the small line
    k1, k2, k3, k4 = st.columns(4)
    # delta_color="off" keeps the small line grey (not a green/red up/down arrow)
    k1.metric("Most people", biggest["country"], f"{biggest['population']:,}",
              delta_color="off")
    k2.metric("Largest area", largest["country"],
              f"{largest['area.kilometers']:,.0f} km²", delta_color="off")
    k3.metric("Most crowded", densest["country"],
              f"{densest['density']:,.0f} people/km²", delta_color="off")
    k4.metric("Most neighbours", most_nb["country"],
              f"{int(most_nb['border_count'])} land borders", delta_color="off")

    # Chart 1 (bar): Top N by a chosen measure
    st.subheader("Top countries by a chosen measure")
    # Two columns: a wide one for the dropdown, a narrow one for the slider
    col_a, col_b = st.columns([2, 1])
    # Dropdown of the measures listed in METRICS
    metric_label = col_a.selectbox("Measure", list(METRICS.keys()))
    # Slider from 5 to 30, starting at 10
    top_n = col_b.slider("How many", 5, 30, 10)
    # Turn the on-screen name into the real column name
    metric_col = METRICS[metric_label]

    # Take the N rows with the highest values of that measure
    top = filtered_df.nlargest(top_n, metric_col)
    # Bar chart: one bar per country, coloured by region
    fig1 = px.bar(
        top, x="country", y=metric_col, color="region",
        hover_data={"neighbours": True},                 # show neighbours on hover
        labels={metric_col: metric_label, "country": "Country",
                "neighbours": "Land borders with"},      # nicer axis/hover names
    )
    # Sort the bars from tallest to shortest
    fig1.update_layout(xaxis={"categoryorder": "total descending"})
    # Draw the chart across the full width
    st.plotly_chart(fig1, width="stretch")
    st.caption("Hover over a bar to see the country's neighbours.")

    # Two side-by-side columns for the next two charts
    left, right = st.columns(2)

    # Chart 2 (scatter): Population vs area
    with left:
        st.subheader("Population vs area")
        # Leave out places with 0 people (a log scale can't show 0)
        scatter_df = filtered_df[filtered_df["population"] > 0]
        # One dot per country: area across, population up
        fig2 = px.scatter(
            scatter_df, x="area.kilometers", y="population",
            color="region", hover_name="country",
            hover_data={"density": ":,.1f"},     # density with 1 decimal on hover
            log_x=True, log_y=True,              # log scales so all sizes fit
            labels={"area.kilometers": "Area (km², log scale)",
                    "population": "Population (log scale)"},
        )
        st.plotly_chart(fig2, width="stretch")
        st.caption("Log scales are used because China and India would otherwise "
                   "squash every other country into one corner. Territories with "
                   "a population of 0 are hidden here.")

    # Chart 3 (donut): Each region's share
    with right:
        st.subheader("Each region's share")
        # Choose between sharing out people or sharing out countries
        share_by = st.radio("Share of", ["World population", "Countries & territories"],
                            horizontal=True)
        # One row per region with its total population and number of countries
        shares = (
            filtered_df.groupby("region")
            .agg(population=("population", "sum"), countries=("country", "count"))
            .reset_index()
        )
        # Which of the two columns sets the slice sizes
        value_col = "population" if share_by == "World population" else "countries"
        # Pie chart with a hole in the middle (= donut)
        fig3 = px.pie(
            shares, names="region", values=value_col, hole=0.5, color="region",
            hover_data=["population", "countries"],
            labels={"population": "Population", "countries": "Countries"},
        )
        # Percentages inside the slices, 1 decimal, biggest slice first
        fig3.update_traces(textposition="inside", texttemplate="%{percent:.1%}",
                           insidetextorientation="horizontal", sort=True,
                           hovertemplate="<b>%{label}</b><br>%{percent:.1%}"
                                         "<extra></extra>")
        # Same text size on every slice; slices too small for it get no label
        fig3.update_layout(
            uniformtext_minsize=12, uniformtext_mode="hide",  # hide labels that don't fit
            legend={"orientation": "h", "y": -0.05, "x": 0.5, "xanchor": "center"},
            margin={"t": 20, "b": 20, "l": 10, "r": 10}, height=420)
        st.plotly_chart(fig3, width="stretch")
        st.caption("Switch between the two views: a region's share of people "
                   "can be very different from its share of countries. Very small "
                   "slices (e.g. Antarctic) have no label; hover over them instead.")

    # Chart 4 (bar): Countries with the most neighbours, by name
    st.subheader("Which countries have the most neighbours?")
    # The 15 countries with the most land borders (ignoring those with none),
    # sorted smallest to largest so the biggest bar ends up at the top
    most = (filtered_df[filtered_df["border_count"] > 0]
            .nlargest(15, "border_count").sort_values("border_count"))
    # If none of the selected countries have borders (e.g. only islands), say so
    if most.empty:
        st.info("None of the selected countries have land borders.")
    else:
        # Horizontal bars (orientation="h"): country names down the side
        fig4 = px.bar(
            most, x="border_count", y="country", orientation="h", color="region",
            # Show the neighbour names on hover, but hide the duplicate values
            hover_data={"neighbours": True, "border_count": False, "region": False},
            labels={"border_count": "Number of land borders", "country": "",
                    "neighbours": "Borders"},
        )
        # Ticks every 2 borders, longest bar at the top, legend underneath
        fig4.update_layout(height=480, xaxis={"dtick": 2},
                           yaxis={"categoryorder": "total ascending"},
                           legend={"orientation": "h", "y": -0.15, "title": None})
        st.plotly_chart(fig4, width="stretch")
        st.caption("Hover over a bar to see the neighbouring countries.")

    # Chart 5 (grid): Population size vs area size (Features 5 and 6)
    st.subheader("How do population size and land size combine?")
    sizes = pd.crosstab(
        pd.Categorical(filtered_df["population_category"], SIZE_ORDER),
        pd.Categorical(filtered_df["area_category"], SIZE_ORDER),
        dropna=False,
    )
    fig_sz = px.imshow(
        sizes.values, text_auto=True, color_continuous_scale="Blues",
        x=[f"{s} area" for s in SIZE_ORDER], y=[f"{s} population" for s in SIZE_ORDER],
        labels={"color": "Countries"}, aspect="auto",
    )
    fig_sz.update_layout(height=400, coloraxis_showscale=False)
    st.plotly_chart(fig_sz, width="stretch")
    st.caption("Each square counts the countries with that combination of population "
               "size and land size (the team's category features); the darker the "
               "square, the more countries. For example, China and India are 'Very "
               "Large' in population but only 'Large' in area. Hover over the size "
               "filters in the sidebar to see the cut-off values.")

    # Chart 6 (heatmap): How the measures relate to each other
    st.subheader("Which measures go together?")
    # Flip METRICS around: column name -> on-screen name (used to relabel the grid)
    corr_cols = {v: k for k, v in METRICS.items()}
    # Correlations aren't meaningful with very few countries
    if len(filtered_df) < 10:
        st.info("Select more countries in the sidebar to see this chart "
                "(correlations need at least 10).")
    else:
        # Spearman correlation between every pair of measures, rounded to 2 decimals
        corr = filtered_df[list(corr_cols)].corr(method="spearman").round(2)
        # Swap column names for the readable names
        corr = corr.rename(index=corr_cols, columns=corr_cols)
        # Coloured grid with the number written in each square
        # (red = negative, blue = positive, white = no link)
        fig5 = px.imshow(corr, text_auto=True, zmin=-1, zmax=1,
                         color_continuous_scale="RdBu", aspect="auto")
        fig5.update_layout(height=450, coloraxis_colorbar={"title": "Correlation"})
        st.plotly_chart(fig5, width="stretch")
        st.caption("Spearman correlation: +1 means two measures rise together, -1 "
                   "means one rises as the other falls, 0 means no clear link. "
                   "Across all countries, bigger countries tend to have more people "
                   "and more neighbours, while the number of languages has almost "
                   "no link to size.")

    # Look up any country's neighbours
    # Dropdown of the filtered countries in alphabetical order
    pick = st.selectbox("Look up a country's neighbours",
                        sorted(filtered_df["country"]), key="neighbour_pick")
    # Get that country's row (.iloc[0] takes the first and only match)
    row = filtered_df[filtered_df["country"] == pick].iloc[0]
    # Write a sentence depending on whether it has any land borders
    if row["border_count"] == 0:
        st.write(f"**{pick}** has no land borders.")
    else:
        st.write(f"**{pick}** borders {row['border_count']} countries: {row['neighbours']}")

# ----- Map tab ---------------------------------------------------
# Everything indented under this line appears in the "Map" tab
with tab_map:
    st.subheader("World map")
    # Wide column for the measure dropdown, narrow one for the map style
    m1, m2 = st.columns([2, 1])
    # key="map_metric" keeps this dropdown separate from the one in the Charts tab
    map_label = m1.selectbox("Show", list(METRICS.keys()), key="map_metric")
    map_style = m2.radio("Map style", ["Bubbles", "Shaded countries"], horizontal=True)
    # On-screen name -> column name
    map_col = METRICS[map_label]

    if map_style == "Bubbles":
        # Bubble map: every country appears at its coordinates, including tiny
        # islands and places without an ISO code. Bubble area = chosen measure.
        # Leave out zero values (they would be invisible bubbles anyway)
        bubble_df = filtered_df[filtered_df[map_col] > 0]
        fig_map = px.scatter_geo(
            bubble_df, lat="coordinates.lat", lon="coordinates.lng",  # where to place each bubble
            size=map_col, color="region", hover_name="country",       # size, colour, hover title
            # Show the value on hover; hide the raw coordinates
            hover_data={map_col: ":,.1f", "coordinates.lat": False,
                        "coordinates.lng": False},
            size_max=45, projection="natural earth",                  # biggest bubble size; rounded map shape
            labels={map_col: map_label},
        )
        # Make bubbles slightly see-through with a thin white edge so overlaps stay readable
        fig_map.update_traces(marker={"opacity": 0.7,
                                      "line": {"width": 0.5, "color": "white"}})
        # Apply the shared map look
        style_map(fig_map)
        st.plotly_chart(fig_map, width="stretch")
        st.caption("Bubble size shows the chosen measure and colour shows the region. "
                   "Places with a value of 0 are not drawn.")
        # Extra tip only when density is chosen
        if map_col == "density":
            st.caption("Tip: a few tiny places (Macau, Monaco, Singapore) have very "
                       "high density and get the biggest bubbles. The Shaded view "
                       "uses a log scale and shows density patterns more evenly.")
    else:
        # Shaded map: needs an official ISO code to find each country's outline
        # Keep rows with a real 3-letter code (drops "No code available" and blanks)
        map_df = filtered_df[filtered_df["codes.alpha_3"].str.len() == 3].copy()
        # Measures with huge ranges get a log scale so colours aren't all the same
        use_log = map_col in ("population", "area.kilometers", "density")
        if use_log:
            # log10(value + 1): +1 avoids log10(0), which is undefined
            map_df["colour_value"] = np.log10(map_df[map_col] + 1)
            colour_title = f"log10({map_label})"
        else:
            # Small-range measures (borders, languages, time zones) use the plain value
            map_df["colour_value"] = map_df[map_col]
            colour_title = map_label

        # Colour each country's shape by colour_value
        fig_map = px.choropleth(
            map_df, locations="codes.alpha_3", color="colour_value",  # match shapes by ISO code
            # Show the real value on hover, not the log value
            hover_name="country", hover_data={map_col: ":,.1f", "colour_value": False},
            color_continuous_scale="Viridis", projection="natural earth",
            labels={"colour_value": colour_title, map_col: map_label},
        )
        # Thin white lines between countries
        fig_map.update_traces(marker_line_color="white", marker_line_width=0.3)
        # Slimmer, shorter colour bar
        fig_map.update_layout(coloraxis_colorbar={"title": colour_title,
                                                  "thickness": 12, "len": 0.6})
        style_map(fig_map)
        st.plotly_chart(fig_map, width="stretch")

        # List places this map can't draw: no valid code, or Kosovo's unofficial "UNK"
        not_mapped = filtered_df.loc[
            ~filtered_df.index.isin(map_df.index) | (filtered_df["codes.alpha_3"] == "UNK"),
            "country",
        ].tolist()
        # Only show the note if there is something to list
        if not_mapped:
            st.caption("Not shown on this map (no official ISO code): "
                       + ", ".join(not_mapped) + ". Switch to Bubbles to see them.")

# ----- Country profile tab ---------------------------------------
# Everything indented under this line appears in the "Country profile" tab
# (this tab uses the full df, so it ignores the sidebar filters)
with tab_profile:
    st.subheader("Country profile")
    # Dropdown of all countries; starts on France if it exists, otherwise the first one
    country = st.selectbox("Choose a country", sorted(df["country"]),
                           index=sorted(df["country"]).index("France")
                           if "France" in set(df["country"]) else 0,
                           key="profile_pick")
    # The chosen country's row
    c = df[df["country"] == country].iloc[0]
    # One line with official name, subregion, region and capital
    st.markdown(f"**{c['names.official']}** · {c['subregion']} ({c['region']}) · "
                f"Capital: {c['capitals']}")

    # Four number boxes
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Population", f"{c['population']:,}")
    p2.metric("Area (km²)", f"{c['area.kilometers']:,.0f}")
    p3.metric("Density (people/km²)", f"{c['density']:,.1f}")
    p4.metric("Land borders", int(c["border_count"]))

    # Wider left column for the radar, narrower right one for the globe and facts
    left, right = st.columns([3, 2])

    # Radar chart: where the country sits among all countries (percentiles)
    with left:
        st.markdown("**How it compares with the rest of the world**")
        # Pairs of (on-screen name, column name) from METRICS
        axes = list(METRICS.items())
        # For each measure: % of all rows with a smaller value than this country
        pct = {label: (df[col] < c[col]).mean() * 100 for label, col in axes}
        # All rows in the same region as the chosen country
        region_rows = df[df["region"] == c["region"]]
        # Same idea for the region's median value (= a "typical" country there)
        region_pct = {label: (df[col] < region_rows[col].median()).mean() * 100
                      for label, col in axes}
        # Just the on-screen names, in order (these become the radar's spokes)
        labels = [label for label, _ in axes]
        # Start an empty chart
        fig_radar = go.Figure()
        # Shape 1: the typical country in the region
        # (the first point is repeated at the end to close the shape)
        fig_radar.add_trace(go.Scatterpolar(
            r=[region_pct[l] for l in labels] + [region_pct[labels[0]]],
            theta=labels + [labels[0]], fill="toself", opacity=0.35,
            name=f"Typical {c['region']} country"))
        # Shape 2: the chosen country, drawn on top
        fig_radar.add_trace(go.Scatterpolar(
            r=[pct[l] for l in labels] + [pct[labels[0]]],
            theta=labels + [labels[0]], fill="toself", opacity=0.6, name=country))
        # Scale from 0% to 100%, legend underneath
        fig_radar.update_layout(
            polar={"radialaxis": {"range": [0, 100], "ticksuffix": "%"}},
            legend={"orientation": "h", "y": -0.15}, height=430,
            margin={"t": 30, "b": 30})
        st.plotly_chart(fig_radar, width="stretch")
        st.caption("Each axis shows the share of all countries that this country is "
                   "bigger than. 50% means it sits in the middle.")

    # Location map + quick facts
    with right:
        st.markdown("**Where it is**")
        # A one-row table with the country's coordinates, drawn as a dot on a globe
        fig_loc = px.scatter_geo(
            pd.DataFrame({"lat": [c["coordinates.lat"]], "lon": [c["coordinates.lng"]],
                          "name": [country]}),
            lat="lat", lon="lon", hover_name="name", projection="orthographic")  # globe view
        # Big orange dot with a white edge
        fig_loc.update_traces(marker={"size": 14, "color": "#e76f51",
                                      "line": {"width": 2, "color": "white"}})
        # Turn the globe so the country faces the viewer, and colour land and sea
        fig_loc.update_geos(projection_rotation={"lon": c["coordinates.lng"],
                                                 "lat": c["coordinates.lat"]},
                            showcountries=True, countrycolor="#bbbbbb",
                            showland=True, landcolor="#f2f2f2",
                            showocean=True, oceancolor="#e6f0f7")
        fig_loc.update_layout(height=300, margin={"l": 0, "r": 0, "t": 0, "b": 0})
        st.plotly_chart(fig_loc, width="stretch")

        # Rank = 1 + how many rows have more people
        world_rank = int((df["population"] > c["population"]).sum()) + 1
        region_rank = int((region_rows["population"] > c["population"]).sum()) + 1
        # Bullet list of quick facts (\n starts a new line)
        st.markdown(
            f"- **Population rank:** #{world_rank} of {len(df)} in the world, "
            f"#{region_rank} of {len(region_rows)} in {c['region']}\n"
            f"- **Languages:** {c['languages']}\n"
            f"- **Currency:** {c['currencies']}\n"
            f"- **Size group:** {c['population_category']} population, "
            f"{c['area_category']} area\n"
            f"- **Neighbours:** {c['neighbours']}\n"
            f"- **Landlocked:** {'Yes' if c['landlocked'] else 'No'}"
        )

# ----- Languages & currencies tab --------------------------------
# Everything indented under this line appears in the "Languages & currencies" tab
with tab_diversity:
    st.subheader("Shared languages and currencies")
    # Choose which of the two to look at
    kind = st.radio("Show", ["Official languages", "Currencies"], horizontal=True)
    if kind == "Official languages":
        # One row per (country, language), skipping "No official language"
        items = explode_list(filtered_df, "languages", {"No official language", ""})
        col, word = "languages", "language"
    else:
        # One row per (country, currency), skipping "No currency"
        items = explode_list(filtered_df, "currencies", {"No currency", ""})
        col, word = "currencies", "currency"

    # For each language/currency: how many countries use it, plus up to 6 example names
    shared = (items.groupby(col)
              .agg(countries=("country", "count"),
                   examples=("country", lambda n: ", ".join(sorted(n)[:6])
                             + ("…" if len(n) > 6 else "")))
              .reset_index()
              .sort_values("countries", ascending=False))   # most shared first
    # Plural word for the slider label and text
    plural = "languages" if word == "language" else "currencies"
    # Slider to choose how many boxes to show
    top_items = st.slider(f"How many {plural}", 10, 40, 20, key="diversity_n")

    # Treemap: one box per language/currency, sized and shaded by number of countries
    fig_tree = px.treemap(
        shared.head(top_items), path=[col], values="countries",
        color="countries", color_continuous_scale="Teal",
        hover_data={"examples": True},
    )
    # Text inside each box, and what appears on hover
    fig_tree.update_traces(texttemplate="%{label}<br>%{value} countries",
                           hovertemplate="<b>%{label}</b><br>%{value} countries"
                                         "<br>e.g. %{customdata[0]}<extra></extra>")
    # Small margins and no colour bar (the box size already shows the number)
    fig_tree.update_layout(height=480, margin={"l": 0, "r": 0, "t": 10, "b": 0},
                           coloraxis_showscale=False)
    st.plotly_chart(fig_tree, width="stretch")
    st.caption(f"Each box is one {word}; bigger boxes are shared by more countries "
               "and territories. Hover to see examples.")

    st.markdown(f"**Which regions are most diverse?** Number of different "
                f"{plural} used in each region")
    # Count how many different languages/currencies appear in each region
    diversity = (items.groupby("region")[col].nunique()
                 .rename("different").reset_index()
                 .sort_values("different", ascending=False))
    # One bubble per region; position and size both show the count
    fig_div = px.scatter(diversity, x="different", y="region", size="different",
                         color="region", size_max=40,
                         labels={"different": f"Different {plural}", "region": "Region"})
    # No legend (names are on the axis); most diverse region at the top
    fig_div.update_layout(showlegend=False, height=330,
                          yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_div, width="stretch")

# ----- Table tab -------------------------------------------------
# Everything indented under this line appears in the "Data table" tab
with tab_table:
    st.subheader("Filterable table")
    # Text box to search by name
    search = st.text_input("Search by country name")
    # Start from the sidebar-filtered data
    table_df = filtered_df
    # If something was typed, keep names containing it (ignoring capitals)
    if search:
        table_df = table_df[table_df["country"].str.contains(search, case=False)]

    # Columns to show in the table, in this order
    show_cols = ["country", "region", "subregion", "capitals", "population",
                 "area.kilometers", "population_density", "num_of_official_languages",
                 "num_of_bordering_countries", "num_of_currencies",
                 "population_category", "area_category", "Landlocked_status",
                 "currencies", "classification.sovereign"]
    # Sortable, scrollable table without the row numbers
    st.dataframe(table_df[show_cols], width="stretch", hide_index=True)
    # Button to download exactly what's shown as a CSV file
    st.download_button("Download this table as CSV",
                       table_df[show_cols].to_csv(index=False),
                       file_name="filtered_countries.csv")

# ----- Model tab -------------------------------------------------
# Everything indented under this line appears in the "Model" tab
with tab_model:
    st.subheader("Baseline model: predicting whether a country is landlocked")
    st.caption("Naive Bayes classifier (NLTK) trained on 80% of countries using their "
               "subregion, then tested on the remaining 20%. These results use the "
               "test set only, so the sidebar filters don't apply here.")

    # If the model file hasn't been uploaded yet, show a message instead
    if not os.path.exists(MODEL_FILE):
        st.info(f"The model output isn't added yet. Save Person 2's predictions as "
                f"`{MODEL_FILE}` next to this app and they will appear here.")
    else:
        # Read Person 2's predictions
        model_df = pd.read_csv(MODEL_FILE, keep_default_na=False)
        # Shorter column names to work with
        model_df = model_df.rename(columns={"Correct Answers": "actual",
                                            "Predicted Answers": "predicted"})

        # The model file stores the original row number in its first column.
        # If it has no country names, look them up from the cleaned dataset.
        # (This only works if both files come from the same version of the data.)
        if "country" not in model_df.columns:
            row_col = model_df.columns[0]
            model_df["country"] = df.loc[model_df[row_col], "country"].values

        # "Correct" where the prediction matches the real answer, otherwise "Wrong"
        model_df["result"] = np.where(model_df["actual"] == model_df["predicted"],
                                      "Correct", "Wrong")

        # Headline numbers, including a comparison with guessing the most common answer
        # Accuracy = share of predictions that were correct
        accuracy = (model_df["result"] == "Correct").mean()
        # Share of the most common real answer (what "always guess that" would score)
        majority = model_df["actual"].value_counts(normalize=True).max()
        m1, m2, m3 = st.columns(3)
        m1.metric("Test countries", len(model_df))
        m2.metric("Model accuracy", f"{accuracy:.0%}")
        m3.metric("Always guessing the most common answer", f"{majority:.0%}")
        # Warn if the model is no better than always guessing
        if accuracy <= majority:
            st.warning("The model is no more accurate than always guessing the most "
                       "common answer (not landlocked). Check the confusion matrix "
                       "to see which countries it gets wrong.")

        # Two columns: confusion matrix on the left, map on the right
        left, right = st.columns(2)

        # Confusion matrix
        with left:
            st.markdown("**Confusion matrix**")
            # Fixed order so the grid is always laid out the same way
            labels = [False, True]
            # Count every combination of real answer vs predicted answer;
            # reindex fills in 0 for combinations that never happened
            cm = pd.crosstab(model_df["actual"], model_df["predicted"]).reindex(
                index=labels, columns=labels, fill_value=0)
            # 2x2 coloured grid with the counts written inside
            fig_cm = px.imshow(
                cm.values, text_auto=True, color_continuous_scale="Blues",
                x=["Predicted: not landlocked", "Predicted: landlocked"],
                y=["Actually: not landlocked", "Actually: landlocked"],
            )
            fig_cm.update_layout(coloraxis_showscale=False)  # hide the colour bar
            st.plotly_chart(fig_cm, width="stretch")

        # Map of the test countries, coloured by right/wrong
        with right:
            st.markdown("**Test countries on the map**")
            # Lookup: country name -> 3-letter ISO code
            codes = df.set_index("country")["codes.alpha_3"]
            # Add each test country's code
            model_map = model_df.assign(iso=model_df["country"].map(codes))
            # Keep only real 3-letter codes (the map needs them to find shapes)
            model_map = model_map[model_map["iso"].str.len() == 3]
            # Colour each test country green (Correct) or orange (Wrong)
            fig_mm = px.choropleth(
                model_map, locations="iso", color="result", hover_name="country",
                hover_data={"actual": True, "predicted": True, "iso": False},
                color_discrete_map={"Correct": "#2a9d8f", "Wrong": "#e76f51"},
            )
            style_map(fig_mm)                   # same map look as the Map tab
            fig_mm.update_layout(height=420)    # a little shorter to fit beside the matrix
            st.plotly_chart(fig_mm, width="stretch")

        st.markdown("**Every test prediction**")
        # Tick box to show only the mistakes
        show_wrong = st.checkbox("Show only wrong predictions")
        # The columns to show in the table
        table = model_df[["country", "subregion", "actual", "predicted", "result"]]
        if show_wrong:
            table = table[table["result"] == "Wrong"]
        st.dataframe(table, width="stretch", hide_index=True)
