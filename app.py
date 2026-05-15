import streamlit as st
import joblib
import numpy as np
import plotly.graph_objects as go

# ============================================
# PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="MathAssist AI",
    page_icon="📘",
    layout="wide"
)

# ============================================
# SESSION
# ============================================

if "show_result" not in st.session_state:
    st.session_state.show_result = False

# ============================================
# DARK UI
# ============================================

st.markdown("""
<style>

.stApp{
    background:#0f172a;
    color:white;
}

.block-container{
    max-width:1200px;
    padding-top:1rem;
}

h1,h2,h3,label,p,span{
    color:white !important;
}

section[data-testid="stSidebar"]{
    background:#111827;
}

div[data-testid="stMetric"]{
    background:#1e293b;
    padding:18px;
    border-radius:16px;
    border:1px solid #334155;
}

.card{
    background:#1e293b;
    border-radius:16px;
    padding:18px;
    margin-bottom:12px;
    border:1px solid #334155;
}

.stButton > button{
    width:100%;
    height:58px;
    border-radius:14px;
    font-size:18px;
    font-weight:bold;
    background:#2563eb;
    color:white;
    border:none;
}

.stButton > button:hover{
    background:#1d4ed8;
}

div[data-baseweb="select"]{
    color:black;
}

</style>
""", unsafe_allow_html=True)

# ============================================
# LOAD MODEL
# ============================================

model = joblib.load("student_model.pkl")
scaler = joblib.load("scaler.pkl")

# ============================================
# SIDEBAR
# ============================================

st.sidebar.title("📘 MathAssist AI")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Prediction","ℹ About"]
)

# ============================================
# ABOUT
# ============================================

if page=="ℹ About":

    st.title("About MathAssist AI")

    st.markdown("""
MathAssist AI predicts student numeracy performance using machine learning.

### Prediction Levels

⚠ At Risk  
📊 Average  
🌟 High

The system analyzes:

- Study habits
- Learning environment
- Academic behavior
- Psychological indicators
""")

# ============================================
# MAIN
# ============================================

if page=="🏠 Prediction":

    st.title("📘 MathAssist AI")

    st.subheader(
        "AI Student Numeracy Prediction System"
    )

    st.caption(
        "Analyze student learning behavior and identify numeracy performance."
    )

    st.markdown("---")

    # exact mappings

    study_options={
    "Less than 1 hour":1,
    "1–2 hours":2,
    "3–4 hours":3,
    "More than 4 hours":4
    }

    frequency_options={
    "Never":1,
    "Rarely":2,
    "Sometimes":3,
    "Often":4,
    "Always":5
    }

    sleep_options={
    "Less than 5 hours":1,
    "5–6 hours":2,
    "7–8 hours":3,
    "More than 8 hours":4
    }

    social_options={
    "Less than 1 hour":1,
    "1–2 hours":2,
    "3–4 hours":3,
    "More than 4 hours":4
    }

    grade_options={
    "Below 75":1,
    "75–79":2,
    "80–84":3,
    "85–89":4,
    "90–94":5,
    "95–100":6
    }

    st.markdown("## 📝 Student Information")

    c1,c2,c3=st.columns(3)

    with c1:

        age=st.number_input(
            "Age",
            15,30,18
        )

        grade_label=st.selectbox(
            "Previous Math Grade",
            list(grade_options.keys())
        )

        grade=grade_options[
            grade_label
        ]

        study_label=st.selectbox(
            "Study Hours",
            list(study_options.keys())
        )

        study=study_options[
            study_label
        ]

    with c2:

        review_label=st.selectbox(
            "Review Frequency",
            list(frequency_options.keys())
        )

        review=frequency_options[
            review_label
        ]

        help_label=st.selectbox(
            "Ask Help Frequency",
            list(frequency_options.keys())
        )

        helpq=frequency_options[
            help_label
        ]

        confidence=st.slider(
            "Math Confidence",
            1,5,3
        )

    with c3:

        anxiety=st.slider(
            "Math Anxiety",
            1,5,3
        )

        understanding=st.slider(
            "Understanding",
            1,5,3
        )

        attendance=st.slider(
            "Attendance",
            1,5,4
        )

    st.markdown("---")

    st.markdown("## 🌐 Environment")

    a,b,c=st.columns(3)

    with a:

        internet=st.slider(
            "Internet Quality",
            1,5,3
        )

        quiet=st.radio(
            "Quiet Study Place",
            ["No","Yes"]
        )

        quiet=1 if quiet=="Yes" else 0

    with b:

        distractions=st.slider(
            "Distractions",
            1,5,3
        )

        sleep_label=st.selectbox(
            "Sleep Hours",
            list(sleep_options.keys())
        )

        sleep=sleep_options[
            sleep_label
        ]

    with c:

        social_label=st.selectbox(
            "Social Media Usage",
            list(social_options.keys())
        )

        social=social_options[
            social_label
        ]

    st.markdown("---")

    if st.button("🚀 Analyze Student"):

        data=np.array([[

            age,
            0,
            grade,
            attendance,
            study,
            review,
            helpq,
            quiet,
            internet,
            0,
            sleep,
            social,
            distractions,
            confidence,
            anxiety,
            understanding,
            0

        ]])

        scaled=scaler.transform(data)

        st.session_state.prediction=(
            model.predict(scaled)[0]
        )

        st.session_state.prob=(
            model.predict_proba(scaled)[0]
        )

        st.session_state.show_result=True

    if st.session_state.show_result:

        prediction=st.session_state.prediction

        probability=st.session_state.prob

        confidence_score=max(probability)*100

        st.markdown("---")

        st.header(
            "📊 Assessment Result"
        )

        if prediction==0:

            color="#991b1b"
            title="⚠ AT RISK"
            level="LOW"

        elif prediction==1:

            color="#92400e"
            title="📊 AVERAGE"
            level="MODERATE"

        else:

            color="#166534"
            title="🌟 HIGH"
            level="HIGH"

        st.markdown(f"""
<div style="
background:{color};
padding:35px;
border-radius:20px;
text-align:center;
">

<h1 style="color:white;">
{title}
</h1>

<h2 style="color:white;">
Numeracy Level: {level}
</h2>

</div>
""",unsafe_allow_html=True)

        m1,m2,m3=st.columns(3)

        with m1:
            st.metric(
                "Prediction Confidence",
                f"{confidence_score:.1f}%"
            )

        with m2:
            st.metric(
                "Math Confidence",
                f"{confidence}/5"
            )

        with m3:
            st.metric(
                "Math Anxiety",
                f"{anxiety}/5"
            )

        st.markdown("### 📌 Recommendations")

        recommendations=[]

        if study<=2:
            recommendations.append(
                "Increase study time."
            )

        if confidence<=2:
            recommendations.append(
                "Practice mathematics regularly."
            )

        if anxiety>=4:
            recommendations.append(
                "Reduce anxiety through tutoring."
            )

        if sleep<=2:
            recommendations.append(
                "Improve sleep schedule."
            )

        if distractions>=4:
            recommendations.append(
                "Reduce distractions."
            )

        if social>=3:
            recommendations.append(
                "Reduce social media usage."
            )

        if len(recommendations)==0:
            st.success(
                "Current learning habits appear healthy."
            )

        for rec in recommendations:

            st.markdown(
                f"<div class='card'>✅ {rec}</div>",
                unsafe_allow_html=True
            )

        st.markdown("### 📊 Student Profile")

        categories=[
            "Confidence",
            "Study",
            "Sleep",
            "Understanding",
            "Internet"
        ]

        values=[
            confidence,
            study,
            sleep,
            understanding,
            internet
        ]

        fig=go.Figure()

        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=categories,
                fill='toself'
            )
        )

        fig.update_layout(
            paper_bgcolor="#1e293b",
            polar=dict(
                bgcolor="#1e293b",
                radialaxis=dict(
                    visible=True,
                    range=[0,5]
                )
            ),
            font=dict(color="white"),
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

st.markdown("---")
st.caption("Strong numeracy skills are one of the best defenses against unemployment, low income, and poor health outcomes.")