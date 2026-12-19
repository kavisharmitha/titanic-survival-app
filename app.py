
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# --------------------------------------------------
# 2. CONSTANTS
# --------------------------------------------------

MODEL_PATH = Path(__file__).parent / "model.joblib"

FEATURES = ["pclass", "sex", "age", "fare"]


# --------------------------------------------------
# 3. LOAD MODEL ONLY ONCE
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "model.joblib was not found in the project folder."
        )

    artifact = joblib.load(MODEL_PATH)

    # Check the saved model structure
    if not isinstance(artifact, dict):
        raise ValueError("The saved model file has an invalid format.")

    if "model" not in artifact or "features" not in artifact:
        raise ValueError("The saved model is missing required information.")

    if artifact["features"] != FEATURES:
        raise ValueError("Model feature order does not match the app.")

    return artifact["model"]


# --------------------------------------------------
# 4. APPLICATION TITLE
# --------------------------------------------------

st.title("🚢 Titanic Survival Predictor")

st.write(
    "Enter passenger details below to estimate "
    "the survival probability using a Machine Learning model."
)

st.divider()


# --------------------------------------------------
# 5. USER INPUT SECTION
# --------------------------------------------------

st.subheader("Passenger Details")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Ticket Class",
        options=[1, 2, 3],
        index=2,
        help="1 = First class, 2 = Second class, 3 = Third class"
    )

    sex = st.radio(
        "Sex",
        options=["Female", "Male"],
        horizontal=True
    )

    age = st.slider(
        "Age",
        min_value=1,
        max_value=80,
        value=30,
        step=1
    )

with col2:
    fare = st.slider(
        "Ticket Fare",
        min_value=0.0,
        max_value=500.0,
        value=30.0,
        step=1.0
    )

st.caption(
    "These controls are for an educational demonstration. "
    "They do not collect or store personal information."
)

st.divider()


# --------------------------------------------------
# 6. PREDICTION BUTTON
# --------------------------------------------------

if st.button("Predict Survival", type="primary", use_container_width=True):

    try:
        # Load the trained model
        trained_model = load_model()

        # Convert sex into the same numerical format
        # used during Project 04 training
        sex_value = 1 if sex == "Female" else 0

        # Validate inputs
        if not (1 <= age <= 80):
            st.error("Please enter a valid age.")
            st.stop()

        if not (0 <= fare <= 500):
            st.error("Please enter a valid fare.")
            st.stop()

        # Create one-row DataFrame in the correct feature order
        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        # Generate prediction
        prediction = trained_model.predict(input_data)[0]

        # Calculate probability
        if not hasattr(trained_model, "predict_proba"):
            st.error("This model does not support probability prediction.")
            st.stop()

        probabilities = trained_model.predict_proba(input_data)[0]

        # Find the probability belonging to survival class 1
        classes = list(trained_model.classes_)

        if 1 not in classes:
            st.error("The model does not contain a survival class.")
            st.stop()

        survival_index = classes.index(1)
        survival_probability = probabilities[survival_index]

        # --------------------------------------------------
        # 7. DISPLAY RESULTS
        # --------------------------------------------------

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("The model predicts: Survived")
        else:
            st.warning("The model predicts: Did not survive")

        st.metric(
            label="Estimated Survival Probability",
            value=f"{survival_probability:.1%}"
        )

        st.progress(float(survival_probability))

        st.write(
            f"Estimated probability of not surviving: "
            f"{1 - survival_probability:.1%}"
        )

        # Display the entered details
        with st.expander("View entered passenger details"):
            st.dataframe(input_data, use_container_width=True)

    except FileNotFoundError:
        st.error(
            "Model file is missing. Please upload model.joblib "
            "to the project folder."
        )

    except (ValueError, KeyError, OSError) as error:
        st.error(f"Unable to make a prediction: {error}")

    except Exception as error:
        st.error(
            "Something went wrong while making the prediction. "
            "Please check your model file and try again."
        )
        st.caption(f"Technical detail: {error}")


# --------------------------------------------------
# 8. ABOUT THE PROJECT
# --------------------------------------------------

st.divider()

st.subheader("About This Project")

st.write(
    """
    This application uses a Decision Tree Classifier trained on
    the historical Titanic passenger dataset.

    The model uses four input features:

    - Passenger ticket class
    - Sex
    - Age
    - Ticket fare

    The model was trained as part of an educational Machine
    Learning project using Python and Scikit-learn.
    """
)

st.info(
    "Educational demonstration only. The prediction is based on "
    "historical data and should not be treated as a real-world "
    "prediction or advice."
)

st.caption("Project 05 | Data Science & AI | InternCircle")
