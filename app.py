import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Countries Dashboard", layout="wide")
st.title("Countries Dashboard")
st.caption("Data: REST Countries API, cleaned by our team. Use the sidebar to filter every chart at once.")

DATA_FILE = "cleaned_countries.csv"

# Same colour for each region in every chart (Okabe-Ito colour-blind-safe palette)
REGION_COLORS = {
    "Africa": "#E69F00", "Americas": "#009E73", "Asia": "#0072B2",
    "Europe": "#CC79A7", "Oceania": "#56B4E9", "Antarctic": "#999999",
}
px.defaults.color_discrete_map = REGION_COLORS
MODEL_FILE = "model_predictions.csv"  # saved by Person 2's model notebook


# ---------------------------------------------------------------
# 1. Load data (cached so filters stay fast)
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    # keep_default_na=False keeps Namibia's ISO code "NA" from turning into a null
    df = pd.read_csv(DATA_FILE, keep_default_na=False)

    # Temporary features until the engineered features are ready
    df["density"] = df["population"] / df["area.kilometers"]
    df["border_count"] = df["borders"].apply(
        lambda b: 0 if b in ("No borders", "") else len(b.split(","))
    )
    # Turn border codes (e.g. "FRA, ESP") into country names (e.g. "France, Spain")
    code_to_name = dict(zip(df["codes.alpha_3"], df["country"]))
    df["neighbours"] = df["borders"].apply(
        lambda b: "None" if b in ("No borders", "")
        else ", ".join(code_to_name.get(c.strip(), c.strip()) for c in b.split(","))
    )
    df["language_count"] = df["languages"].apply(
        lambda l: 0 if l in ("No official language", "") else len(l.split(","))
    )
    df["timezone_count"] = df["timezones"].str.count("UTC")
    return df


def explode_list(data, col, skip):
    """One row per item in a comma-separated column (e.g. one row per language)."""
    items = data[["country", "region", col]].copy()
    items[col] = items[col].str.split(", ")
    items = items.explode(col)
    return items[~items[col].isin(skip)]


df = load_data()

METRICS = {
    "Population": "population",
    "Area (km²)": "area.kilometers",
    "Population density (people/km²)": "density",
    "Number of land borders": "border_count",
    "Number of official languages": "language_count",
    "Number of time zones": "timezone_count",
}

# ---------------------------------------------------------------
# 2. Sidebar filters (every chart below uses filtered_df)
# ---------------------------------------------------------------
st.sidebar.header("Filters")

all_regions = sorted(df["region"].unique())
regions = st.sidebar.multiselect("Region", all_regions, default=all_regions)

status = st.sidebar.radio(
    "Status",
    ["All", "Sovereign countries only", "Dependencies only"],
)

landlocked_only = st.sidebar.checkbox("Landlocked only")

filtered_df = df[df["region"].isin(regions)]
if status == "Sovereign countries only":
    filtered_df = filtered_df[filtered_df["classification.sovereign"]]
elif status == "Dependencies only":
    filtered_df = filtered_df[filtered_df["classification.dependency"]]
if landlocked_only:
    filtered_df = filtered_df[filtered_df["landlocked"]]

if filtered_df.empty:
    st.warning("No countries match these filters. Try changing them in the sidebar.")
    st.stop()

# ---------------------------------------------------------------
# 3. Headline numbers
# ---------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Countries & territories", len(filtered_df))
c2.metric("Total population", f"{filtered_df['population'].sum():,}")
c3.metric("Median area (km²)", f"{filtered_df['area.kilometers'].median():,.0f}")
c4.metric("Median density (people/km²)", f"{filtered_df['density'].median():,.1f}")


def style_map(fig):
    """Shared look for both maps: country outlines, light ocean, no frame,
    Antarctica cropped, legend under the map."""
    fig.update_geos(
        showcountries=True, countrycolor="#bbbbbb",
        showcoastlines=True, coastlinecolor="#999999",
        showland=True, landcolor="#f2f2f2",
        showocean=True, oceancolor="#e6f0f7",
        showframe=False, lataxis_range=[-58, 85],
    )
    fig.update_layout(
        height=560, margin={"l": 0, "r": 0, "t": 10, "b": 0},
        legend={"orientation": "h", "y": -0.05, "x": 0.5, "xanchor": "center",
                "title": None},
    )
    return fig

# ---------------------------------------------------------------
# 4. Tabs
# ---------------------------------------------------------------
tab_charts, tab_map, tab_profile, tab_diversity, tab_table, tab_model = st.tabs(
    ["Charts", "Map", "Country profile", "Languages & currencies", "Data table", "Model"]
)

# ----- Charts tab ------------------------------------------------
with tab_charts:
    # Key facts for the current filters
    st.subheader("Key facts")
    populated = filtered_df[filtered_df["population"] > 0]
    biggest = filtered_df.loc[filtered_df["population"].idxmax()]
    largest = filtered_df.loc[filtered_df["area.kilometers"].idxmax()]
    densest = populated.loc[populated["density"].idxmax()] if not populated.empty else biggest
    most_nb = filtered_df.loc[filtered_df["border_count"].idxmax()]
    k1, k2, k3, k4 = st.columns(4)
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
    col_a, col_b = st.columns([2, 1])
    metric_label = col_a.selectbox("Measure", list(METRICS.keys()))
    top_n = col_b.slider("How many", 5, 30, 10)
    metric_col = METRICS[metric_label]

    top = filtered_df.nlargest(top_n, metric_col)
    fig1 = px.bar(
        top, x="country", y=metric_col, color="region",
        hover_data={"neighbours": True},
        labels={metric_col: metric_label, "country": "Country",
                "neighbours": "Land borders with"},
    )
    fig1.update_layout(xaxis={"categoryorder": "total descending"})
    st.plotly_chart(fig1, width="stretch")
    st.caption("Hover over a bar to see the country's neighbours.")

    left, right = st.columns(2)

    # Chart 2 (scatter): Population vs area
    with left:
        st.subheader("Population vs area")
        scatter_df = filtered_df[filtered_df["population"] > 0]
        fig2 = px.scatter(
            scatter_df, x="area.kilometers", y="population",
            color="region", hover_name="country",
            hover_data={"density": ":,.1f"},
            log_x=True, log_y=True,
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
        share_by = st.radio("Share of", ["World population", "Countries & territories"],
                            horizontal=True)
        shares = (
            filtered_df.groupby("region")
            .agg(population=("population", "sum"), countries=("country", "count"))
            .reset_index()
        )
        value_col = "population" if share_by == "World population" else "countries"
        fig3 = px.pie(
            shares, names="region", values=value_col, hole=0.5, color="region",
            hover_data=["population", "countries"],
            labels={"population": "Population", "countries": "Countries"},
        )
        fig3.update_traces(textposition="inside", texttemplate="%{percent:.1%}",
                           insidetextorientation="horizontal", sort=True,
                           hovertemplate="<b>%{label}</b><br>%{percent:.1%}"
                                         "<extra></extra>")
        fig3.update_layout(
            uniformtext_minsize=12, uniformtext_mode="hide",  # hide labels that don't fit
            legend={"orientation": "h", "y": -0.05, "x": 0.5, "xanchor": "center"},
            margin={"t": 20, "b": 20, "l": 10, "r": 10}, height=420)
        st.plotly_chart(fig3, width="stretch")
        st.caption("Switch between the two views: a region's share of people "
                   "can be very different from its share of countries. Very small "
                   "slices (e.g. Antarctic) have no label; hover over them instead.")

    left2, right2 = st.columns(2)

    # Chart 4 (bar): Countries with the most neighbours, by name
    with left2:
        st.subheader("Which countries have the most neighbours?")
        most = (filtered_df[filtered_df["border_count"] > 0]
                .nlargest(15, "border_count").sort_values("border_count"))
        if most.empty:
            st.info("None of the selected countries have land borders.")
        else:
            fig4 = px.bar(
                most, x="border_count", y="country", orientation="h", color="region",
                hover_data={"neighbours": True, "border_count": False, "region": False},
                labels={"border_count": "Number of land borders", "country": "",
                        "neighbours": "Borders"},
            )
            fig4.update_layout(height=480, xaxis={"dtick": 2},
                               yaxis={"categoryorder": "total ascending"},
                               legend={"orientation": "h", "y": -0.15, "title": None})
            st.plotly_chart(fig4, width="stretch")
            st.caption("Hover over a bar to see the neighbouring countries.")

    # Chart 5 (line): How concentrated is the population?
    with right2:
        st.subheader("How concentrated is the population?")
        ranked = (filtered_df.sort_values("population", ascending=False)
                  .reset_index(drop=True))
        total = ranked["population"].sum()
        ranked["rank"] = ranked.index + 1
        ranked["cumulative_share"] = ranked["population"].cumsum() / total * 100
        top10 = ranked.loc[min(9, len(ranked) - 1), "cumulative_share"]
        half = int((ranked["cumulative_share"] >= 50).idxmax()) + 1

        fig5 = px.area(
            ranked, x="rank", y="cumulative_share", hover_name="country",
            labels={"rank": "Countries, from most to fewest people",
                    "cumulative_share": "Share of population (%)"},
        )
        fig5.update_traces(line_color="#0072B2",
                           hovertemplate="<b>%{hovertext}</b><br>Top %{x} countries "
                                         "hold %{y:.1f}%<extra></extra>")
        fig5.add_hline(y=50, line_dash="dot", line_color="grey")
        fig5.add_vline(x=half, line_dash="dot", line_color="grey")
        fig5.add_annotation(x=half, y=50, text=f"{half} countries = half",
                            showarrow=True, arrowhead=2, ax=70, ay=35)
        fig5.update_layout(height=480, yaxis={"range": [0, 101]})
        st.plotly_chart(fig5, width="stretch")
        st.markdown(f"**The {min(10, len(ranked))} most populous hold {top10:.0f}%** of "
                    f"the people in this selection, and just **{half} of "
                    f"{len(ranked)}** countries account for half.")

    # Chart 6 (heatmap): How the measures relate to each other
    st.subheader("Which measures go together?")
    corr_cols = {v: k for k, v in METRICS.items()}
    if len(filtered_df) < 10:
        st.info("Select more countries in the sidebar to see this chart "
                "(correlations need at least 10).")
    else:
        corr = filtered_df[list(corr_cols)].corr(method="spearman").round(2)
        corr = corr.rename(index=corr_cols, columns=corr_cols)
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
    pick = st.selectbox("Look up a country's neighbours",
                        sorted(filtered_df["country"]), key="neighbour_pick")
    row = filtered_df[filtered_df["country"] == pick].iloc[0]
    if row["border_count"] == 0:
        st.write(f"**{pick}** has no land borders.")
    else:
        st.write(f"**{pick}** borders {row['border_count']} countries: {row['neighbours']}")

# ----- Map tab ---------------------------------------------------
with tab_map:
    st.subheader("World map")
    m1, m2 = st.columns([2, 1])
    map_label = m1.selectbox("Show", list(METRICS.keys()), key="map_metric")
    map_style = m2.radio("Map style", ["Bubbles", "Shaded countries"], horizontal=True)
    map_col = METRICS[map_label]

    if map_style == "Bubbles":
        # Bubble map: every country appears at its coordinates, including tiny
        # islands and places without an ISO code. Bubble area = chosen measure.
        bubble_df = filtered_df[filtered_df[map_col] > 0]
        fig_map = px.scatter_geo(
            bubble_df, lat="coordinates.lat", lon="coordinates.lng",
            size=map_col, color="region", hover_name="country",
            hover_data={map_col: ":,.1f", "coordinates.lat": False,
                        "coordinates.lng": False},
            size_max=45, projection="natural earth",
            labels={map_col: map_label},
        )
        fig_map.update_traces(marker={"opacity": 0.7,
                                      "line": {"width": 0.5, "color": "white"}})
        style_map(fig_map)
        st.plotly_chart(fig_map, width="stretch")
        st.caption("Bubble size shows the chosen measure and colour shows the region. "
                   "Places with a value of 0 are not drawn.")
        if map_col == "density":
            st.caption("Tip: a few tiny places (Macau, Monaco, Singapore) have very "
                       "high density and get the biggest bubbles. The Shaded view "
                       "uses a log scale and shows density patterns more evenly.")
    else:
        # Shaded map: needs an official ISO code to find each country's outline
        map_df = filtered_df[filtered_df["codes.alpha_3"].str.len() == 3].copy()
        use_log = map_col in ("population", "area.kilometers", "density")
        if use_log:
            map_df["colour_value"] = np.log10(map_df[map_col] + 1)
            colour_title = f"log10({map_label})"
        else:
            map_df["colour_value"] = map_df[map_col]
            colour_title = map_label

        fig_map = px.choropleth(
            map_df, locations="codes.alpha_3", color="colour_value",
            hover_name="country", hover_data={map_col: ":,.1f", "colour_value": False},
            color_continuous_scale="Viridis", projection="natural earth",
            labels={"colour_value": colour_title, map_col: map_label},
        )
        fig_map.update_traces(marker_line_color="white", marker_line_width=0.3)
        fig_map.update_layout(coloraxis_colorbar={"title": colour_title,
                                                  "thickness": 12, "len": 0.6})
        style_map(fig_map)
        st.plotly_chart(fig_map, width="stretch")

        not_mapped = filtered_df.loc[
            ~filtered_df.index.isin(map_df.index) | (filtered_df["codes.alpha_3"] == "UNK"),
            "country",
        ].tolist()
        if not_mapped:
            st.caption("Not shown on this map (no official ISO code): "
                       + ", ".join(not_mapped) + ". Switch to Bubbles to see them.")

# ----- Country profile tab ---------------------------------------
with tab_profile:
    st.subheader("Country profile")
    country = st.selectbox("Choose a country", sorted(df["country"]),
                           index=sorted(df["country"]).index("France")
                           if "France" in set(df["country"]) else 0,
                           key="profile_pick")
    c = df[df["country"] == country].iloc[0]
    st.markdown(f"**{c['names.official']}** · {c['subregion']} ({c['region']}) · "
                f"Capital: {c['capitals']}")

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Population", f"{c['population']:,}")
    p2.metric("Area (km²)", f"{c['area.kilometers']:,.0f}")
    p3.metric("Density (people/km²)", f"{c['density']:,.1f}")
    p4.metric("Land borders", int(c["border_count"]))

    left, right = st.columns([3, 2])

    # Radar chart: where the country sits among all countries (percentiles)
    with left:
        st.markdown("**How it compares with the rest of the world**")
        axes = list(METRICS.items())
        pct = {label: (df[col] < c[col]).mean() * 100 for label, col in axes}
        region_rows = df[df["region"] == c["region"]]
        region_pct = {label: (df[col] < region_rows[col].median()).mean() * 100
                      for label, col in axes}
        labels = [label for label, _ in axes]
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=[region_pct[l] for l in labels] + [region_pct[labels[0]]],
            theta=labels + [labels[0]], fill="toself", opacity=0.35,
            name=f"Typical {c['region']} country"))
        fig_radar.add_trace(go.Scatterpolar(
            r=[pct[l] for l in labels] + [pct[labels[0]]],
            theta=labels + [labels[0]], fill="toself", opacity=0.6, name=country))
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
        fig_loc = px.scatter_geo(
            pd.DataFrame({"lat": [c["coordinates.lat"]], "lon": [c["coordinates.lng"]],
                          "name": [country]}),
            lat="lat", lon="lon", hover_name="name", projection="orthographic")
        fig_loc.update_traces(marker={"size": 14, "color": "#e76f51",
                                      "line": {"width": 2, "color": "white"}})
        fig_loc.update_geos(projection_rotation={"lon": c["coordinates.lng"],
                                                 "lat": c["coordinates.lat"]},
                            showcountries=True, countrycolor="#bbbbbb",
                            showland=True, landcolor="#f2f2f2",
                            showocean=True, oceancolor="#e6f0f7")
        fig_loc.update_layout(height=300, margin={"l": 0, "r": 0, "t": 0, "b": 0})
        st.plotly_chart(fig_loc, width="stretch")

        world_rank = int((df["population"] > c["population"]).sum()) + 1
        region_rank = int((region_rows["population"] > c["population"]).sum()) + 1
        st.markdown(
            f"- **Population rank:** #{world_rank} of {len(df)} in the world, "
            f"#{region_rank} of {len(region_rows)} in {c['region']}\n"
            f"- **Languages:** {c['languages']}\n"
            f"- **Currency:** {c['currencies']}\n"
            f"- **Neighbours:** {c['neighbours']}\n"
            f"- **Landlocked:** {'Yes' if c['landlocked'] else 'No'}"
        )

# ----- Languages & currencies tab --------------------------------
with tab_diversity:
    st.subheader("Shared languages and currencies")
    kind = st.radio("Show", ["Official languages", "Currencies"], horizontal=True)
    if kind == "Official languages":
        items = explode_list(filtered_df, "languages", {"No official language", ""})
        col, word = "languages", "language"
    else:
        items = explode_list(filtered_df, "currencies", {"No currency", ""})
        col, word = "currencies", "currency"

    shared = (items.groupby(col)
              .agg(countries=("country", "count"),
                   examples=("country", lambda n: ", ".join(sorted(n)[:6])
                             + ("…" if len(n) > 6 else "")))
              .reset_index()
              .sort_values("countries", ascending=False))
    plural = "languages" if word == "language" else "currencies"
    top_items = st.slider(f"How many {plural}", 10, 40, 20, key="diversity_n")

    fig_tree = px.treemap(
        shared.head(top_items), path=[col], values="countries",
        color="countries", color_continuous_scale="Teal",
        hover_data={"examples": True},
    )
    fig_tree.update_traces(texttemplate="%{label}<br>%{value} countries",
                           hovertemplate="<b>%{label}</b><br>%{value} countries"
                                         "<br>e.g. %{customdata[0]}<extra></extra>")
    fig_tree.update_layout(height=480, margin={"l": 0, "r": 0, "t": 10, "b": 0},
                           coloraxis_showscale=False)
    st.plotly_chart(fig_tree, width="stretch")
    st.caption(f"Each box is one {word}; bigger boxes are shared by more countries "
               "and territories. Hover to see examples.")

    st.markdown(f"**Which regions are most diverse?** Number of different "
                f"{plural} used in each region")
    diversity = (items.groupby("region")[col].nunique()
                 .rename("different").reset_index()
                 .sort_values("different", ascending=False))
    fig_div = px.scatter(diversity, x="different", y="region", size="different",
                         color="region", size_max=40,
                         labels={"different": f"Different {plural}", "region": "Region"})
    fig_div.update_layout(showlegend=False, height=330,
                          yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_div, width="stretch")

# ----- Table tab -------------------------------------------------
with tab_table:
    st.subheader("Filterable table")
    search = st.text_input("Search by country name")
    table_df = filtered_df
    if search:
        table_df = table_df[table_df["country"].str.contains(search, case=False)]

    show_cols = ["country", "region", "subregion", "capitals", "population",
                 "area.kilometers", "density", "border_count", "language_count",
                 "currencies", "landlocked", "classification.sovereign"]
    st.dataframe(table_df[show_cols], width="stretch", hide_index=True)
    st.download_button("Download this table as CSV",
                       table_df[show_cols].to_csv(index=False),
                       file_name="filtered_countries.csv")

# ----- Model tab -------------------------------------------------
with tab_model:
    st.subheader("Baseline model: predicting whether a country is landlocked")
    st.caption("Naive Bayes classifier (NLTK) trained on 80% of countries using their "
               "subregion, then tested on the remaining 20%. These results use the "
               "test set only, so the sidebar filters don't apply here.")

    if not os.path.exists(MODEL_FILE):
        st.info(f"The model output isn't added yet. Save Person 2's predictions as "
                f"`{MODEL_FILE}` next to this app and they will appear here.")
    else:
        model_df = pd.read_csv(MODEL_FILE, keep_default_na=False)
        model_df = model_df.rename(columns={"Correct Answers": "actual",
                                            "Predicted Answers": "predicted"})

        # The model file stores the original row number in its first column.
        # If it has no country names, look them up from the cleaned dataset.
        if "country" not in model_df.columns:
            row_col = model_df.columns[0]
            model_df["country"] = df.loc[model_df[row_col], "country"].values

        model_df["result"] = np.where(model_df["actual"] == model_df["predicted"],
                                      "Correct", "Wrong")

        # Headline numbers, including a comparison with guessing the most common answer
        accuracy = (model_df["result"] == "Correct").mean()
        majority = model_df["actual"].value_counts(normalize=True).max()
        m1, m2, m3 = st.columns(3)
        m1.metric("Test countries", len(model_df))
        m2.metric("Model accuracy", f"{accuracy:.1%}")
        m3.metric("Always guessing the most common answer", f"{majority:.1%}")
        if accuracy <= majority:
            st.warning("The model is no more accurate than always guessing the most "
                       "common answer (not landlocked). Check the confusion matrix "
                       "to see which countries it gets wrong.")

        left, right = st.columns(2)

        # Confusion matrix
        with left:
            st.markdown("**Confusion matrix**")
            labels = [False, True]
            cm = pd.crosstab(model_df["actual"], model_df["predicted"]).reindex(
                index=labels, columns=labels, fill_value=0)
            fig_cm = px.imshow(
                cm.values, text_auto=True, color_continuous_scale="Blues",
                x=["Predicted: not landlocked", "Predicted: landlocked"],
                y=["Actually: not landlocked", "Actually: landlocked"],
            )
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_cm, width="stretch")

        # Map of the test countries, coloured by right/wrong
        with right:
            st.markdown("**Test countries on the map**")
            codes = df.set_index("country")["codes.alpha_3"]
            model_map = model_df.assign(iso=model_df["country"].map(codes))
            model_map = model_map[model_map["iso"].str.len() == 3]
            fig_mm = px.choropleth(
                model_map, locations="iso", color="result", hover_name="country",
                hover_data={"actual": True, "predicted": True, "iso": False},
                color_discrete_map={"Correct": "#2a9d8f", "Wrong": "#e76f51"},
            )
            style_map(fig_mm)
            fig_mm.update_layout(height=420)
            st.plotly_chart(fig_mm, width="stretch")

        st.markdown("**Every test prediction**")
        show_wrong = st.checkbox("Show only wrong predictions")
        table = model_df[["country", "subregion", "actual", "predicted", "result"]]
        if show_wrong:
            table = table[table["result"] == "Wrong"]
        st.dataframe(table, width="stretch", hide_index=True)
