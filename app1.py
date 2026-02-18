import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.title("Salary Prediction using Linear Regression")

# Training Data
data = {
    "Experience":[1,2,3,4,5,6,7],
    "Salary":[20000,30000,40000,50000,60000,70000,80000]
}

df = pd.DataFrame(data)
st.subheader("Training Data")
st.write(df)

# Train model
x = df[["Experience"]]
y = df["Salary"]

model = LinearRegression()
model.fit(x, y)

# Prediction
st.subheader("Predict Salary")
exp = st.number_input("Enter Years of Experience", min_value=0.0, max_value=20.0, value=2.0)

if st.button("Predict"):
    prediction = model.predict([[exp]])
    st.success(f"Predicted Salary: ₹ {prediction[0]:.0f}")

# Graph
st.subheader("Graph")
plt.scatter(df["Experience"], df["Salary"])
x_range = np.linspace(0, 10, 100)
y_range = model.predict(x_range.reshape(-1,1))
plt.plot(x_range, y_range)
plt.xlabel("Experience")
plt.ylabel("Salary")
st.pyplot(plt)
