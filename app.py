import streamlit as st
import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Page configuration
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide"
)

# Title
st.title("🚢 Titanic Survival Prediction")
st.write("Predict whether a passenger survived the Titanic disaster.")

st.divider()


# Load dataset
@st.cache_data
def load_data():
    data = sns.load_dataset("titanic")

    data = data[
        ["survived", "pclass", "sex", "age",
         "sibsp", "parch", "fare", "embarked", "alone"]
    ]

    return data


df = load_data()


# Features and target
X = df.drop("survived", axis=1)
y = df["survived"]


# Separate numerical and categorical columns
numerical_columns = ["pclass", "age", "sibsp", "parch", "fare"]
categorical_columns = ["sex", "embarked", "alone"]


# Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])


# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])


# Logistic Regression model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])


# Train and test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Train model
model.fit(X_train, y_train)


# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


# Display model accuracy
st.subheader("📊 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

with col2:
    st.metric("Total Passengers", len(df))


st.divider()


# Passenger details
st.subheader("Enter Passenger Details")

col1, col2 = st.columns(2)

with col1:

    pclass = st.selectbox(
        "Passenger Class",
        [1, 2, 3]
    )

    sex = st.selectbox(
        "Gender",
        ["male", "female"]
    )

    age = st.number_input(
        "Age",
        min_value=0.0,
        max_value=100.0,
        value=25.0
    )

    sibsp = st.number_input(
        "Number of Siblings/Spouses",
        min_value=0,
        max_value=10,
        value=0
    )


with col2:

    parch = st.number_input(
        "Number of Parents/Children",
        min_value=0,
        max_value=10,
        value=0
    )

    fare = st.number_input(
        "Ticket Fare",
        min_value=0.0,
        max_value=600.0,
        value=30.0
    )

    embarked = st.selectbox(
        "Port of Embarkation",
        ["S", "C", "Q"]
    )

    alone = st.selectbox(
        "Travelling Alone?",
        [True, False],
        format_func=lambda x: "Yes" if x else "No"
    )


# Prediction button
if st.button("Predict Survival", type="primary"):

    input_data = pd.DataFrame({
        "pclass": [pclass],
        "sex": [sex],
        "age": [age],
        "sibsp": [sibsp],
        "parch": [parch],
        "fare": [fare],
        "embarked": [embarked],
        "alone": [alone]
    })

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    survival_probability = probability[0][1] * 100

    st.divider()

    st.subheader("Prediction Result")

    if prediction[0] == 1:

        st.success("Passenger is predicted to SURVIVE.")

    else:

        st.error("Passenger is predicted NOT TO SURVIVE.")

    st.metric(
        "Predicted Survival Probability",
        f"{survival_probability:.2f}%"
    )


# Dataset preview
st.divider()

with st.expander("View Titanic Dataset"):

    st.dataframe(df)