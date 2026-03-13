import streamlit as st
import pandas as pd
import pickle

# Load model
with open("student_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load model columns
with open("model_columns.pkl", "rb") as f:
    model_cols = pickle.load(f)

# ---------------- UI STYLE ---------------- #

page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background-color: #f8d7e8;
    font-family: 'Segoe UI', sans-serif;
}

h1 {
    color: #b02a7c;
    text-align: center;
}

.stButton > button {
    background-color: #e64997;
    color: white;
    border-radius: 8px;
    padding: 10px 22px;
    font-size: 18px;
    font-weight: 600;
    width: 100%;
}

.input-box {
    background: #ffe8f3;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #ffb6d5;
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# ---------------- TITLE ---------------- #

st.title("🎓 Student Performance Prediction")

st.markdown("Enter student details to predict **Pass or Fail**.")

# ---------------- INPUT FORM ---------------- #

with st.container():

    st.markdown("<div class='input-box'>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:

        gender = st.selectbox("Gender", ["male", "female"])

        ethnic = st.selectbox(
            "Ethnic Group",
            ["group A","group B","group C","group D","group E"]
        )

        parent_edu = st.selectbox(
            "Parent Education",
            [
                "associate's degree",
                "bachelor's degree",
                "high school",
                "master's degree",
                "some college",
                "some high school"
            ]
        )

        lunch = st.selectbox("Lunch Type", ["standard", "free/reduced"])

        testprep = st.selectbox("Test Preparation", ["none", "completed"])

    with col2:

        marital = st.selectbox(
            "Parent Marital Status",
            ["married","single","divorced","widowed"]
        )

        sport = st.selectbox("Practice Sport", ["yes","no"])

        first_child = st.selectbox("First Child", ["yes","no"])

        siblings = st.slider("Number of Siblings",0,10,1)

        transport = st.selectbox(
            "Transport Means",
            ["bus","car","walk"]
        )

    st.markdown("</div>", unsafe_allow_html=True)

# Scores Section

st.subheader("📊 Academic Scores")

col3,col4,col5 = st.columns(3)

with col3:
    math = st.number_input("Math Score",0,100,50)

with col4:
    reading = st.number_input("Reading Score",0,100,50)

with col5:
    writing = st.number_input("Writing Score",0,100,50)

study_hours = st.selectbox(
    "Weekly Study Hours",
    ["<5","5-10","10-20",">20"]
)

attendance = st.slider("Attendance %",75,100,85)

# ---------------- PREPARE DATA ---------------- #

data = {
'Gender': gender,
'EthnicGroup': ethnic,
'ParentEduc': parent_edu,
'LunchType': lunch,
'TestPrep': testprep,
'ParentMaritalStatus': marital,
'PracticeSport': sport,
'IsFirstChild': first_child,
'NrSiblings': siblings,
'TransportMeans': transport,
'WklyStudyHours': study_hours,
'MathScore': math,
'ReadingScore': reading,
'WritingScore': writing,
'Attendance': attendance
}

df = pd.DataFrame([data])

# Label Encoding

label_map = {
'Gender': {'female':0,'male':1},

'EthnicGroup':{
'group A':0,'group B':1,'group C':2,'group D':3,'group E':4
},

'ParentEduc':{
"associate's degree":0,
"bachelor's degree":1,
"high school":2,
"master's degree":3,
"some college":4,
"some high school":5
},

'LunchType':{'free/reduced':0,'standard':1},

'TestPrep':{'none':0,'completed':1},

'ParentMaritalStatus':{
'divorced':0,
'married':1,
'single':2,
'widowed':3
},

'PracticeSport':{'no':0,'yes':1},

'IsFirstChild':{'no':0,'yes':1},

'TransportMeans':{'bus':0,'car':1,'walk':2},

'WklyStudyHours':{
'<5':0,
'5-10':1,
'10-20':2,
'>20':3
}
}

for col, mapping in label_map.items():
    df[col] = df[col].map(mapping)

# Align columns
df = df.reindex(columns=model_cols, fill_value=0)

# ---------------- PREDICTION ---------------- #

if st.button("🔮 Predict Result"):

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    if prediction == 1:
        st.success(f"✅ Student will PASS\nConfidence: {probability:.2%}")
    else:
        st.error(f"❌ Student may FAIL\nConfidence: {(1-probability):.2%}")

st.markdown("---")
st.caption("Built with Machine Learning and Streamlit")