import streamlit as st
import pandas as pd

st.title("🚗 Driver Drowsiness Detection Dashboard")

# Load CSV
data = pd.read_csv("drowsiness_log.csv")

st.subheader("📊 Real-Time Data Analysis")

# Show graphs
st.line_chart(data[['EAR', 'MAR', 'Score']])

# Show stats
st.subheader("📌 Summary")
st.write("Total Records:", len(data))

# Show table (optional)
st.subheader("📄 Data Preview")
st.dataframe(data.head(10))