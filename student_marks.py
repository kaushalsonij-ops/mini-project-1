import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Student Marks Prediction",
    layout="centered"
)

st.title("📚 Student Marks Prediction")
st.write(
    "This application predicts student marks based on the number of hours studied using Linear Regression."
)

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("Marks.csv")

# Features and Target
X = df[["Study_hours"]]
y = df["Marks"]

# -------------------------------
# Split Dataset
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Train Model
# -------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)

train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

# -------------------------------
# Display Dataset
# -------------------------------
with st.expander("📄 View Dataset"):
    st.dataframe(df)

# -------------------------------
# Prediction Section
# -------------------------------
with st.container(border=True):

    st.subheader("Predict Student Marks")

    hours = st.number_input(
        "Enter Study Hours",
        min_value=0.0,
        max_value=24.0,
        value=8.0,
        step=0.5
    )

    if st.button("Predict Marks"):

        input_data = pd.DataFrame(
            [[hours]],
            columns=["Study_hours"]
        )

        prediction = model.predict(input_data)

        st.success(f"Predicted Marks: {prediction[0]:.2f}")

        st.info(f"R² Score: {r2:.4f}")

        st.write(f"Training Accuracy: {train_score:.4f}")
        st.write(f"Testing Accuracy: {test_score:.4f}")

        st.write(
            f"### Regression Equation\n"
            f"**Marks = {model.coef_[0]:.2f} × Study Hours + {model.intercept_:.2f}**"
        )

        # -------------------------------
        # Plot
        # -------------------------------
        fig, ax = plt.subplots(figsize=(7, 4))

        # Original Data
        ax.scatter(
            df["Study_hours"],
            df["Marks"],
            color="blue",
            s=70,
            label="Student Data"
        )

        # Regression Line
        X_sorted = X.sort_values(by="Study_hours")

        ax.plot(
            X_sorted,
            model.predict(X_sorted),
            color="red",
            linewidth=2,
            label="Regression Line"
        )

        # Predicted Point
        ax.scatter(
            hours,
            prediction[0],
            color="green",
            marker="*",
            s=250,
            label="Predicted Marks"
        )

        ax.set_title("Student Marks vs Study Hours")
        ax.set_xlabel("Study Hours")
        ax.set_ylabel("Marks")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()

        st.pyplot(fig)