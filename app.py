import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Countries Dashboard", layout="wide")
st.title("Countries Dashboard")
st.caption("Data: REST Countries API, cleaned by our team. Use the sidebar to filter every chart at once.")

DATA_FILE = "cleaned_countries.csv"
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
    return df


df = load_data()

METRICS = {
    "Population": "population",
    "Area (km²)": "area.kilometers",
    "Population density (people/km²)": "density",
    "Number of land borders": "border_count",
    "Number of official languages": "language_count",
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
tab_charts, tab_map, tab_table, tab_model = st.tabs(
    ["Charts", "Map", "Data table", "Model"]
)

# ----- Charts tab ------------------------------------------------
with tab_charts:
    # Chart 1: Top N by a chosen metric
    st.subheader("Top countries by a chosen measure")
    col_a, col_b = st.columns([2, 1])
    metric_label = col_a.selectbox("Measure", list(METRICS.keys()))
    top_n = col_b.slider("How many", 5, 30, 10)
    metric_col = METRICS[metric_label]

    top = filtered_df.nlargest(top_n, metric_col)
    fig1 = px.bar(
        top, x="country", y=metric_col, color="region",
        labels={metric_col: metric_label, "country": "Country"},
    )
    fig1.update_layout(xaxis={"categoryorder": "total descending"})
    st.plotly_chart(fig1, width="stretch")

    left, right = st.columns(2)

    # Chart 2: Population vs area (log scales so tiny and huge countries both fit)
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

    # Chart 3: Region / subregion totals as a sorted bar chart
    with right:
        st.subheader("Where people live")
        g1, g2 = st.columns(2)
        group_by = g1.radio("Group by", ["Region", "Subregion"], horizontal=True)
        measure = g2.radio("Measure", ["Population", "Number of countries"],
                           horizontal=True)

        group_col = "region" if group_by == "Region" else "subregion"
        grouped = (
            filtered_df.groupby(group_col)
            .agg(population=("population", "sum"), countries=("country", "count"))
            .reset_index()
        )
        value_col = "population" if measure == "Population" else "countries"
        grouped = grouped.sort_values(value_col)

        fig3 = px.bar(
            grouped, x=value_col, y=group_col, orientation="h",
            hover_data={"population": ":,", "countries": True},
            labels={group_col: group_by, "population": "Population",
                    "countries": "Number of countries"},
        )
        fig3.update_layout(height=max(350, 22 * len(grouped)))
        st.plotly_chart(fig3, width="stretch")

    # Chart 4: Countries with the most neighbours, by name
    st.subheader("Which countries have the most neighbours?")
    most = filtered_df[filtered_df["border_count"] > 0].nlargest(15, "border_count")
    most = most.sort_values("border_count")
    fig4 = px.bar(
        most, x="border_count", y="country", orientation="h",
        hover_data={"neighbours": True, "border_count": False},
        labels={"border_count": "Number of land borders", "country": "Country",
                "neighbours": "Borders"},
    )
    fig4.update_layout(height=500, xaxis={"dtick": 1})
    st.plotly_chart(fig4, width="stretch")
    st.caption("Hover over a bar to see the neighbouring countries.")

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
