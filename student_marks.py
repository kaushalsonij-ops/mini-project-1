import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

st.set_page_config(page_title="Student Marks Prediction", layout="centered")

st.title("Student Marks Prediction")
st.write("This app predicts student marks based on number of hours studied using Linear Regression.")

df = pd.read_csv("Marks.csv")

x = df[["Study_hours"]]
y = df[["Marks"]]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

pred = model.predict(x_test)
score = r2_score(y_test, pred)


with st.container(border=True):

    hours = st.number_input("Enter number of hours studied:", min_value=0.0, step=0.1,value=8.0)

    if st.button("Predict Marks"):
        prediction = model.predict([[hours]])
        st.success(f"Predicted Marks: {prediction[0][0]:.2f}")

        st.info(f"Model Accuracy score: {score:.4f}")


        fig, ax = plt.subplots(figsize=(6,3))
        ax.scatter(x,y, color='blue', label='Student Data',s=80)

        ax.plot(x, model.predict(x), color='red', linewidth=1, label='Regression Line')

        ax.scatter(hours, prediction, color='green', s=100, label='Predicted Marks', marker='*')
        ax.set_title("Student Marks vs Hours Studied")
        ax.set_xlabel("Study hours") 
        ax.set_ylabel("Marks")
        ax.legend() 


        st.pyplot(fig)