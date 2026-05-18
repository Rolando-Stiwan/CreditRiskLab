import streamlit as st
import plotly.graph_objects as go

st.title("TEST PLOTLY DIRECTO")

fig = go.Figure()
fig.add_trace(go.Bar(x=[1,2,3], y=[10,20,30]))

st.plotly_chart(fig)