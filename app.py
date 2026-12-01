
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.inference.engine import (
    FEATURE_COLUMNS,
    predict_purchase,
    get_model_information
)


# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="E-Sales Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "artifacts" / "deployment_data"

DATASETS = {
    "Cosmetics & Personal Care": "cosmetics",
    "General Retail": "retail"
}

SEGMENTS = [
    "Very High",
    "High",
    "Moderate",
    "Low"
]

COLORS = {
    "Very High": "#34D399",
    "High": "#B3B3B3",
    "Moderate": "#737373",
    "Low": "#404040"
}

ACTIONS = {
    "Very High":
        "Prioritize personalized sales follow-up",

    "High":
        "Test relevant product recommendations",

    "Moderate":
        "Consider low-cost customer nurturing",

    "Low":
        "Monitor future shopping activity"
}

BATCH_SIZE = 5000


# ==================================================
# 2. DATA RETRIEVAL
# ==================================================

def query(sql, parameters):

    with duckdb.connect(
        database=":memory:",
        config={
            "memory_limit": "128MB",
            "threads": "1",
            "preserve_insertion_order": "false"
        }
    ) as connection:

        return connection.execute(
            sql,
            parameters
        ).df()


def dataset_path(source):

    if source not in DATASETS.values():

        raise ValueError("Unsupported dataset.")

    path = DATA_DIR / (
        f"{source}_prediction_data.parquet"
    )

    if not path.is_file():

        raise FileNotFoundError(path.name)

    return str(path)


@st.cache_data(max_entries=2, show_spinner=False)
def available_dates(source):

    data = query(
        """
        SELECT DISTINCT prediction_date

        FROM read_parquet(?)

        ORDER BY prediction_date DESC
        """,
        [dataset_path(source)]
    )

    return (
        pd.to_datetime(data["prediction_date"])
        .dt.date
        .tolist()
    )


def retrieve_customers(source, date):

    return query(
        """
        SELECT *

        FROM read_parquet(?)

        WHERE prediction_date = CAST(? AS DATE)

        ORDER BY user_id
        """,
        [
            dataset_path(source),
            str(date)
        ]
    )


def retrieve_customer(source, date, customer_id):

    return query(
        """
        SELECT *

        FROM read_parquet(?)

        WHERE prediction_date = CAST(? AS DATE)

        AND user_id = ?
        """,
        [
            dataset_path(source),
            str(date),
            int(customer_id)
        ]
    )


# ==================================================
# 3. MACHINE LEARNING INFERENCE
# ==================================================

@st.cache_data(max_entries=2, show_spinner=False)
def score_customers(source, date):

    data = retrieve_customers(source, date)

    if data.empty:

        raise ValueError(
            "No eligible customers for this date."
        )

    outputs = []

    for start in range(0, len(data), BATCH_SIZE):

        batch = data.iloc[
            start:start + BATCH_SIZE
        ]

        prediction = predict_purchase(
            source,
            batch[FEATURE_COLUMNS]
        )

        behaviour = batch[
            [
                "user_id",
                "total_events_7d",
                "views_7d",
                "carts_7d",
                "purchases_7d",
                "active_days_7d",
                "recency_hours"
            ]
        ].reset_index(drop=True)

        outputs.append(
            pd.concat(
                [
                    behaviour,
                    prediction.reset_index(drop=True)
                ],
                axis=1
            )
        )

    results = pd.concat(
        outputs,
        ignore_index=True
    )

    results = results.sort_values(
        ["Purchase Probability", "user_id"],
        ascending=[False, True]
    ).reset_index(drop=True)

    total = len(results)

    results["Customer Rank"] = np.arange(
        1,
        total + 1
    )

    rank = results["Customer Rank"]

    results["Priority"] = np.select(
        [
            rank <= np.ceil(total * 0.05),
            rank <= np.ceil(total * 0.20),
            rank <= np.ceil(total * 0.50)
        ],
        [
            "Very High",
            "High",
            "Moderate"
        ],
        default="Low"
    )

    results["Recommended Action"] = (
        results["Priority"].map(ACTIONS)
    )

    results["Prediction Date"] = str(date)

    return results


# ==================================================
# 4. PRESENTATION UTILITIES
# ==================================================

def render_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#000000",
        plot_bgcolor="#000000",
        font=dict(color="#FAFAFA"),
        margin=dict(l=15, r=15, t=25, b=20),
        showlegend=False
    )

    fig.update_xaxes(gridcolor="#222222")
    fig.update_yaxes(gridcolor="#222222")

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def show_customer_table(data):

    output = data[
        [
            "Customer Rank",
            "user_id",
            "Purchase Probability",
            "Priority",
            "Predicted Outcome",
            "Recommended Action"
        ]
    ].copy()

    output = output.rename(
        columns={
            "user_id": "Customer ID",
            "Predicted Outcome": "ML Classification"
        }
    )

    output["Customer ID"] = (
        output["Customer ID"].astype(str)
    )

    output["Purchase Probability"] *= 100

    st.dataframe(
        output,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Purchase Probability":
                st.column_config.ProgressColumn(
                    "Purchase Probability",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%"
                )
        }
    )


def historical_performance(source):

    report = pd.read_csv(
        ROOT / "reports" / "final_test_results.csv"
    )

    aliases = {
        "cosmetics": [
            "cosmetics",
            "cosmetics shop"
        ],
        "retail": [
            "retail",
            "retailrocket",
            "retail rocket"
        ]
    }

    selected = report[
        report["Dataset"]
        .astype(str)
        .str.lower()
        .str.strip()
        .isin(aliases[source])
    ]

    if selected.empty:

        raise ValueError(
            "Model evaluation report unavailable."
        )

    return selected.iloc[0]


# ==================================================
# 5. APPLICATION SIDEBAR
# ==================================================

with st.sidebar:

    st.title("E-Sales")

    st.caption("CUSTOMER INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Sales Overview",
            "Customer Intelligence",
            "Individual Prediction",
            "Model Effectiveness"
        ]
    )

    st.divider()

    st.subheader("Business Data")

    dataset = st.selectbox(
        "Select demonstration dataset",
        list(DATASETS.keys())
    )

    source = DATASETS[dataset]

    dates = available_dates(source)

    prediction_date = st.selectbox(
        "Historical prediction date",
        dates,
        format_func=lambda date: date.strftime(
            "%d %B %Y"
        ),
        key=f"date_{source}"
    )

    st.caption(
        "Source: Cosmetics Shop public dataset"
        if source == "cosmetics"
        else "Source: Retailrocket public dataset"
    )

    st.divider()

    st.caption("PREDICTION WINDOW")

    st.subheader("Next 24 hours")

    st.caption(
        "Based on the preceding seven days "
        "of customer behaviour."
    )

    with st.expander("Technical model details"):

        information = get_model_information(source)

        st.write(
            "Algorithm:",
            information["Model"]
        )

        st.write(
            "Configuration:",
            information["Configuration"]
        )

        st.write(
            "Classification threshold:",
            f"{information['Threshold']:.2%}"
        )

    st.divider()

    st.caption(
        "Historical demonstration. Not connected "
        "to a live e-commerce business."
    )


# ==================================================
# 6. APPLICATION HEADER
# ==================================================

st.title("E-Sales Intelligence")

st.caption(
    "E-Commerce Customer Behaviour & Customer "
    "Purchase Propensity Prediction System "
    "Using Machine Learning"
)

st.caption(
    f"{dataset} | "
    f"{prediction_date.strftime('%d %B %Y')} | "
    "Historical demonstration"
)

try:

    with st.spinner(
        "Analyzing customer purchase opportunities..."
    ):

        results = score_customers(
            source,
            str(prediction_date)
        )

    performance = historical_performance(source)

except Exception as error:

    st.error(
        f"Unable to initialize predictions: {error}"
    )

    st.stop()

total = len(results)

positive = int(
    results["Prediction"].sum()
)

priority_count = int(
    (results["Priority"] == "Very High").sum()
)

expected_buyers = float(
    results["Purchase Probability"].sum()
)

st.divider()


# ==================================================
# 7. SALES OVERVIEW
# ==================================================

if page == "Sales Overview":

    st.header("Discover your next potential buyers")

    st.write(
        "Identify customers with strong purchase "
        "signals and prioritize sales engagement "
        "using machine learning."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Customers Analyzed",
        f"{total:,}",
        help="Eligible customers on the selected date."
    )

    c2.metric(
        "Predicted Purchasers",
        f"{positive:,}",
        help=(
            "Customers exceeding the model's "
            "classification threshold."
        )
    )

    c3.metric(
        "Priority Customers",
        f"{priority_count:,}",
        help="Highest-scoring 5% of customers."
    )

    c4.metric(
        "Historical Targeting Lift",
        f"{performance['Lift@5%']:.2f}×",
        help=(
            "Held-out test performance compared "
            "with random customer targeting."
        )
    )

    st.divider()

    left, right = st.columns([3, 2])

    with left:

        st.subheader(
            "Customer Purchase Opportunities"
        )

        summary = (
            results.groupby("Priority")
            .agg(
                Customers=("user_id", "count"),
                Mean_Probability=(
                    "Purchase Probability",
                    "mean"
                )
            )
            .reindex(SEGMENTS)
            .dropna()
            .reset_index()
        )

        fig = px.bar(
            summary,
            x="Customers",
            y="Priority",
            orientation="h",
            color="Priority",
            color_discrete_map=COLORS,
            text_auto=True,
            category_orders={
                "Priority": SEGMENTS
            }
        )

        fig.update_yaxes(
            autorange="reversed"
        )

        render_chart(fig)

    with right:

        st.subheader("Purchase Outlook")

        st.metric(
            "Estimated Purchasing Customers",
            f"{expected_buyers:,.1f}",
            help=(
                "Sum of estimated purchase "
                "probabilities. Not an actual "
                "order count."
            )
        )

        st.metric(
            "Average Purchase Probability",
            f"{results['Purchase Probability'].mean():.2%}"
        )

        st.caption(
            "The model estimates purchase likelihood, "
            "not order value, product quantity or revenue."
        )

    st.divider()

    st.subheader("Recommended Sales Actions")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("#### 01. Prioritize")

        st.write(
            f"Focus initial engagement on "
            f"{priority_count:,} highest-ranked "
            "customers."
        )

    with c2:

        st.markdown("#### 02. Personalize")

        st.write(
            "Test relevant product recommendations "
            "and timely sales follow-ups."
        )

    with c3:

        st.markdown("#### 03. Measure")

        st.write(
            "Evaluate actual conversion improvements "
            "through controlled business experiments."
        )

    st.divider()

    st.subheader("Top Purchase Opportunities")

    show_customer_table(
        results.head(10)
    )

    st.caption(
        "Customer IDs are anonymous identifiers "
        "from the historical public dataset."
    )


# ==================================================
# 8. CUSTOMER INTELLIGENCE
# ==================================================

elif page == "Customer Intelligence":

    st.header("Customer Intelligence")

    st.write(
        "Explore ranked customers and identify "
        "appropriate sales engagement opportunities."
    )

    c1, c2 = st.columns(2)

    with c1:

        priority_filter = st.selectbox(
            "Customer priority",
            ["All Customers"] + SEGMENTS
        )

    with c2:

        classification_filter = st.selectbox(
            "Purchase classification",
            [
                "All",
                "Above Threshold",
                "Below Threshold"
            ]
        )

    filtered = results.copy()

    if priority_filter != "All Customers":

        filtered = filtered[
            filtered["Priority"] == priority_filter
        ]

    if classification_filter == "Above Threshold":

        filtered = filtered[
            filtered["Prediction"] == 1
        ]

    elif classification_filter == "Below Threshold":

        filtered = filtered[
            filtered["Prediction"] == 0
        ]

    search = st.text_input(
        "Search customer ID",
        placeholder="Optional customer identifier"
    ).strip()

    if search:

        filtered = filtered[
            filtered["user_id"]
            .astype(str)
            .str.contains(search, regex=False)
        ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Matching Customers",
        f"{len(filtered):,}"
    )

    c2.metric(
        "Predicted Purchasers",
        f"{int(filtered['Prediction'].sum()):,}"
    )

    c3.metric(
        "Average Purchase Probability",
        (
            f"{filtered['Purchase Probability'].mean():.2%}"
            if not filtered.empty
            else "—"
        )
    )

    st.divider()

    if filtered.empty:

        st.info(
            "No customers match the selected filters."
        )

    else:

        page_size = 100

        total_pages = max(
            1,
            int(np.ceil(len(filtered) / page_size))
        )

        page_number = st.number_input(
            "Results page",
            min_value=1,
            max_value=total_pages,
            value=1,
            key=(
                f"page_{source}_{prediction_date}_"
                f"{priority_filter}_"
                f"{classification_filter}_{search}"
            )
        )

        start = (page_number - 1) * page_size

        show_customer_table(
            filtered.iloc[start:start + page_size]
        )

        st.caption(
            f"Showing records {start + 1:,}–"
            f"{min(start + page_size, len(filtered)):,} "
            f"of {len(filtered):,}."
        )

        st.download_button(
            "Download Customer Targeting Report",
            data=filtered.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=(
                f"{source}_targeting_"
                f"{prediction_date}.csv"
            ),
            mime="text/csv"
        )

    st.caption(
        "Priority groups represent relative rankings: "
        "top 5%, next 15%, next 30%, and remaining 50%."
    )


# ==================================================
# 9. INDIVIDUAL CUSTOMER PREDICTION
# ==================================================

elif page == "Individual Prediction":

    st.header("Understand a Customer")

    st.write(
        "Explore historical shopping behaviour "
        "and predict the likelihood of purchasing "
        "within the next 24 hours."
    )

    selection_mode = st.radio(
        "Customer selection",
        [
            "Explore Top Customers",
            "Search Customer ID"
        ],
        horizontal=True
    )

    if selection_mode == "Explore Top Customers":

        customer_id = st.selectbox(
            "Select a high-priority customer",
            results.head(100)["user_id"].tolist(),
            format_func=lambda value: f"Customer {value}",
            key=f"customer_{source}_{prediction_date}"
        )

    else:

        entered_id = st.text_input(
            "Enter existing customer ID"
        ).strip()

        if not entered_id:

            st.info(
                "Enter a customer ID from "
                "the Customer Intelligence page."
            )

            st.stop()

        if not entered_id.isdigit():

            st.warning(
                "Enter a valid numeric customer ID."
            )

            st.stop()

        customer_id = int(entered_id)

        if customer_id not in set(results["user_id"]):

            st.warning(
                "Customer not found for this dataset "
                "and prediction date."
            )

            st.stop()

    customer = retrieve_customer(
        source,
        prediction_date,
        customer_id
    )

    if customer.empty:

        st.warning("Customer record unavailable.")

        st.stop()

    behaviour = customer.iloc[0]

    ranked = results[
        results["user_id"] == customer_id
    ].iloc[0]

    st.caption(
        "Customer behaviour is retrieved automatically "
        "from the existing historical dataset."
    )

    st.subheader(
        "Shopping Behaviour — Last 7 Days"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Shopping Interactions",
        int(behaviour["total_events_7d"])
    )

    c2.metric(
        "Product Views",
        int(behaviour["views_7d"])
    )

    c3.metric(
        "Cart Additions",
        int(behaviour["carts_7d"])
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "Previous Purchase Events",
        int(behaviour["purchases_7d"])
    )

    c5.metric(
        "Active Days",
        int(behaviour["active_days_7d"])
    )

    c6.metric(
        "Last Interaction",
        f"{behaviour['recency_hours']:.2f} hrs ago"
    )

    st.divider()

    context = (
        source,
        str(prediction_date),
        int(customer_id)
    )

    if st.button(
        "Generate Purchase Prediction",
        type="primary",
        use_container_width=True
    ):

        try:

            prediction = predict_purchase(
                source,
                customer[FEATURE_COLUMNS]
            ).iloc[0]

            st.session_state["individual_prediction"] = {
                "context": context,
                "result": prediction.to_dict()
            }

        except Exception as error:

            st.session_state.pop(
                "individual_prediction",
                None
            )

            st.error(
                f"Prediction failed: {error}"
            )

    saved = st.session_state.get(
        "individual_prediction"
    )

    if saved and saved["context"] == context:

        prediction = saved["result"]

        probability = float(
            prediction["Purchase Probability"]
        )

        st.subheader("Customer Purchase Outlook")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Purchase Probability",
            f"{probability:.2%}"
        )

        c2.metric(
            "Customer Priority",
            ranked["Priority"]
        )

        c3.metric(
            "Customer Rank",
            f"#{int(ranked['Customer Rank']):,}"
        )

        st.progress(probability)

        if int(prediction["Prediction"]) == 1:

            st.success(
                "This customer exceeds the model's "
                "purchase classification threshold."
            )

        else:

            st.info(
                "This customer falls below the "
                "purchase classification threshold."
            )

        st.subheader("Recommended Sales Action")

        st.write(
            ranked["Recommended Action"]
        )

        st.caption(
            "Recommendations are rule-based suggestions, "
            "not guaranteed sales outcomes."
        )

        with st.expander("Technical prediction details"):

            st.write(
                "Decision threshold:",
                f"{prediction['Decision Threshold']:.2%}"
            )

            st.write(
                "Classification:",
                prediction["Predicted Outcome"]
            )

            features = (
                customer[FEATURE_COLUMNS]
                .T.reset_index()
            )

            features.columns = [
                "Feature",
                "Value"
            ]

            st.dataframe(
                features,
                hide_index=True,
                use_container_width=True
            )


# ==================================================
# 10. MODEL EFFECTIVENESS
# ==================================================

elif page == "Model Effectiveness":

    st.header("Does the Prediction System Work?")

    st.write(
        "The models were evaluated using historical "
        "test records excluded from model training "
        "and tuning."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "ROC-AUC",
        f"{performance['ROC-AUC']:.2%}"
    )

    c2.metric(
        "Top 5% Targeting Lift",
        f"{performance['Lift@5%']:.2f}×"
    )

    c3.metric(
        "Purchasing Cases Captured",
        f"{performance['Recall@5%']:.2%}"
    )

    st.divider()

    st.subheader(
        "Intelligent Targeting vs Random Targeting"
    )

    comparison = pd.DataFrame({
        "Targeting Method": [
            "Random Selection (Expected)",
            "Machine Learning"
        ],
        "Purchasing Cases Captured (%)": [
            5.0,
            float(performance["Recall@5%"]) * 100
        ]
    })

    fig = px.bar(
        comparison,
        x="Purchasing Cases Captured (%)",
        y="Targeting Method",
        orientation="h",
        color="Targeting Method",
        color_discrete_sequence=[
            "#525252",
            "#34D399"
        ],
        text_auto=".2f"
    )

    fig.update_xaxes(range=[0, 100])

    render_chart(fig)

    st.write(
        "By targeting the highest-scoring 5% of "
        "historical customer-day records, the model "
        "identified a greater proportion of actual "
        "purchasing cases than expected from random "
        "selection."
    )

    st.divider()

    st.subheader("What This Means for the Business")

    st.write(
        "The system supports customer prioritization, "
        "targeted engagement and informed allocation "
        "of sales and marketing resources."
    )

    st.subheader("Model Transparency")

    st.write(
        "Predictions use product views, cart additions, "
        "previous purchases, shopping frequency, "
        "customer recency and related behavioural features."
    )

    with st.expander("Complete evaluation metrics"):

        metrics = performance.to_frame(
            name="Value"
        ).reset_index()

        metrics.columns = [
            "Evaluation Metric",
            "Value"
        ]

        metrics["Value"] = (
            metrics["Value"].astype(str)
        )

        st.dataframe(
            metrics,
            hide_index=True,
            use_container_width=True
        )

    st.warning(
        "Historical targeting lift is not equivalent "
        "to revenue growth or causal sales uplift. "
        "Performance on actual B2B customers "
        "requires separate validation."
    )


# ==================================================
# 11. APPLICATION FOOTER
# ==================================================

st.divider()

st.caption(
    "E-Sales Intelligence | Customer Behaviour "
    "& Purchase Propensity Prediction"
)

st.caption(
    "Historical public e-commerce datasets · "
    "Machine learning research prototype · "
    "No live customer or revenue data"
)
