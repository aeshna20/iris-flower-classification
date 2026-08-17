import joblib
import pandas as pd


MODEL_PATH = "models/iris_model.pkl"

SPECIES = [
    "setosa",
    "versicolor",
    "virginica"
]

FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]


def load_model():
    return joblib.load(MODEL_PATH)


def predict_species(model, sepal_length, sepal_width,
                    petal_length, petal_width):

    input_data = pd.DataFrame(
        [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]],
        columns=FEATURES
    )

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    predicted_species = SPECIES[prediction]

    return predicted_species, probabilities