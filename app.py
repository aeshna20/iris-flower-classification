import streamlit as st
import pandas as pd

from src.predict import load_model, predict_species


# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="centered"
)


# -----------------------------
# Load model
# -----------------------------

model = load_model()


# -----------------------------
# Header
# -----------------------------

st.title("🌸 Iris Flower Classifier")

st.markdown(
    """
    Predict the species of an Iris flower using a
    machine learning classification model.
    """
)

st.divider()


# -----------------------------
# Input section
# -----------------------------

st.subheader("🌿 Flower Measurements")

col1, col2 = st.columns(2)

with col1:

    sepal_length = st.number_input(
        "Sepal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=5.1,
        step=0.1
    )

    sepal_width = st.number_input(
        "Sepal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=3.5,
        step=0.1
    )


with col2:

    petal_length = st.number_input(
        "Petal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=1.4,
        step=0.1
    )

    petal_width = st.number_input(
        "Petal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=0.2,
        step=0.1
    )


st.divider()


# -----------------------------
# Prediction
# -----------------------------

if st.button(
    "🔍 Predict Species",
    use_container_width=True
):

    predicted_species, probabilities = predict_species(
        model,
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    )

    # -------------------------
    # Prediction result
    # -------------------------

    st.success(
        f"🌸 Predicted Species: {predicted_species.title()}"
    )

    st.subheader("Prediction Probability")

    species = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    probability_df = pd.DataFrame({
        "Species": species,
        "Probability": probabilities
    })

    st.bar_chart(
        probability_df.set_index("Species")
    )

    # -------------------------
    # Probability values
    # -------------------------

    cols = st.columns(3)

    for col, name, probability in zip(
        cols,
        species,
        probabilities
    ):

        with col:

            st.metric(
                label=name,
                value=f"{probability:.2%}"
            )


# -----------------------------
# About section
# -----------------------------

st.divider()

st.subheader("ℹ️ About this project")

st.write(
    """
    This application uses a Logistic Regression model
    trained on the Iris flower dataset.

    The model uses four measurements:

    • Sepal length  
    • Sepal width  
    • Petal length  
    • Petal width

    The model predicts one of three species:
    Setosa, Versicolor, or Virginica.
    """
)