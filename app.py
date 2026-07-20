
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="AI Defect Detection Dashboard",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 AI-Based Defect Detection in Manufacturing")

st.write(
    "This dashboard presents the performance comparison of machine learning "
    "and deep learning models used for manufacturing defect detection."
)

model_data = {
    "CNN": 95.00,
    "MobileNetV2": 94.00,
    "ResNet50": 39.88,
    "XGBoost": 90.17,
    "EfficientNetB0": 32.95,
    "DenseNet121": 95.38
}

df = pd.DataFrame(
    list(model_data.items()),
    columns=["Model", "Accuracy"]
)

best_model = df.loc[df["Accuracy"].idxmax(), "Model"]
best_accuracy = df["Accuracy"].max()

st.subheader("📌 Key Performance Indicators")

col1, col2, col3 = st.columns(3)

col1.metric("Total Models", len(df))
col2.metric("Best Model", best_model)
col3.metric("Best Accuracy", f"{best_accuracy}%")

st.subheader("📊 Model Accuracy Comparison")

st.bar_chart(
    df.set_index("Model")["Accuracy"]
)

st.subheader("📋 Model Performance Details")

st.dataframe(
    df,
    use_container_width=True
)

st.subheader("🏭 Detected Defect Classes")

classes = [
    "MT_Blowhole",
    "MT_Break",
    "MT_Crack",
    "MT_Fray",
    "MT_Free"
]

for defect_class in classes:
    st.write("🔹", defect_class)

st.success("Dashboard application started successfully!")                                                                                                                                                                                     
st.subheader("⚙️ Project Methodology")

st.write("1️⃣ Data Collection and Preprocessing")
st.write("2️⃣ Model Training and Testing")
st.write("3️⃣ Model Performance Comparison")
st.write("4️⃣ Defect Detection and Monitoring")
st.subheader("🔍 Model Selection")

selected_model = st.selectbox(
    "Select a model to view its accuracy:",
    df["Model"]
)

selected_accuracy = df[
    df["Model"] == selected_model
]["Accuracy"].values[0]

st.write("Selected Model:", selected_model)
st.write("Accuracy:", f"{selected_accuracy}%")
st.subheader("📌 Project Summary")

st.write("""
This project uses machine learning and deep learning techniques
to identify manufacturing defects.

Multiple models were trained and compared based on their accuracy.
Among the evaluated models, DenseNet121 achieved the highest accuracy
of 95.38%.
""")
