import pandas as pd
import numpy as np

import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer

st.set_page_config(
    page_title="Z-score What-If & Probabilistic Simulator",
    layout="wide"
)

st.markdown("""
<style>
h1, h2, h3 {
    color: #2C3E50;
}
section[data-testid="stSidebar"] {
    background-color: #1A3A5A;
}
section[data-testid="stSidebar"] h1 {
        color: white !important;
    }
section[data-testid="stSidebar"] label {
        color: white !important;
    }
section[data-testid="stSidebar"] .stText, 
    section[data-testid="stSidebar"] label, 
    section[data-testid="stSidebar"] .st-ae,
    section[data-testid="stSidebar"] p {
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.2);
    }
    /* Catchy highlight box for Metric Name and Value */
    .metric-card {
        background-color: #e0f2fe; /* Light blue background */
        border-left: 5px solid #0284c7; /* Darker blue accent */
        padding: 15px 20px;
        border-radius: 8px;
        margin-bottom: 5px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    
    .metric-label {
        color: #0369a1;
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .metric-value {
        color: #0c4a6e;
        font-size: 1.8rem;
        font-weight: 800;
        display: block;
    }
    
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
    /* Compact container for the Z-score result */
    .z-score-container-mini {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        padding: 12px 20px; /* Much smaller padding */
        border-radius: 10px;
        border-left: 5px solid #0284c7; /* Thinner accent border */
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
        display: block; 
        width:100%
        margin-top: 10px;
    }

    .z-score-label-mini {
        color: #0369a1;
        font-size: 0.9rem; /* Smaller label */
        font-weight: 600;
        margin-bottom: 2px;
        display: block;
    }

    .z-score-value-mini {
        color: #0c4a6e;
        font-size: 1.4rem; /* Scaled down from 2.5rem */
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_clean_data():
    file_id = "1Hk6AfrwqOobj2UrDon5ndv8URWpgK3ZK"
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    df = pd.read_csv(url)

    # Select only relevant columns
    cols = [
        'stream', 'gender', 'syllabus',
        'sub1_r', 'sub2_r', 'sub3_r',
        'Zscore'
    ]
    df = df[cols]

    df = df[df['gender'] != 'Major error']
    
    # Drop rows where Z-score is missing (TARGET VARIABLE)
    df = df.dropna(subset=['Zscore'])

    return df

df = load_and_clean_data()

X = df.drop(columns=['Zscore'])
y = df['Zscore']

grade_mapping = {
    'A': 4,
    'B': 3,
    'C': 2,
    'S': 1,
    'F': 0
}

for col in ['sub1_r', 'sub2_r', 'sub3_r']:
    X[col] = X[col].map(grade_mapping)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

categorical_features = ['stream', 'gender', 'syllabus']
numeric_features = ['sub1_r', 'sub2_r', 'sub3_r']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(drop='first'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('ridge', Ridge(alpha=1.0))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

residuals = y_test - y_pred
residual_std = np.std(residuals)

st.sidebar.title("📌 Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "Regression Model",
        "What-If Simulator",
        "Probabilistic Simulation",
        "Assumptions & Limitations"
    ]
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Model:** Ridge Regression")
st.sidebar.markdown("**Dataset:** G.C.E. A/L 2020, Sri Lanka")

if page == "Overview":
    st.title("📊 Z-Score Analytics Platform")

    st.markdown(
    """
    <script>
        window.scrollTo(0, 0);
    </script>
    """,
    unsafe_allow_html=True
    )

    st.info(
        "This application predicts Sri Lankan A/L Z-scores using regression "
        "and explores uncertainty using probabilistic simulation."
    )

    st.markdown("---")

    st.subheader("Dataset Overview")
    st.write("Number of students:", df.shape[0])
    st.dataframe(df.head())

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df['Zscore'], kde=True, ax=ax, color="#4C72B0")
    ax.set_title("Distribution of Z-scores", fontsize=14)
    ax.set_xlabel("Z-score")
    ax.set_ylabel("Frequency")
    sns.despine()
    st.pyplot(fig)

    st.markdown(
         """
         **Interpretation:**  
         This graph shows how Z-scores are distributed across the dataset.
        Most students cluster around the average Z-score, while fewer students
       achieve very high values. This highlights the competitive
       nature of university admission, where small differences in Z-score
       can significantly affect outcomes.
       """
    )

    st.markdown("---")
    st.caption("G.C.E A/L 2020 SRI LANKA | Z-score Prediction & Probabilistic Simulation")

elif page == "Regression Model":
    st.title("📈 Ridge Regression Performance")

    st.markdown(
    """
    <script>
        window.scrollTo(0, 0);
    </script>
    """,
    unsafe_allow_html=True
    )

    st.markdown("---")
     # --- Metrics row (aligned left & right) ---
    col_left, col_middle, col_right = st.columns([1, 3, 1])

    with col_left:
        st.metric("R² Score", round(r2, 3))

    with col_middle:
        st.write("")  # spacer

    with col_right:
        st.metric("Mean Absolute Error", round(mae, 3))
    

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, y_pred, alpha=0.4, color="#4C72B0")
    ax.plot([y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        color='black', linestyle='--')
    ax.set_title("Actual vs Predicted Z-scores", fontsize=14)
    ax.set_xlabel("Actual Z-score")
    ax.set_ylabel("Predicted Z-score")
    sns.despine()
    st.pyplot(fig)

    st.markdown(
    """
    **Interpretation:**  
    This plot compares the actual Z-scores with those predicted by the regression model.
    Points closer to the diagonal line indicate more accurate predictions.
    The overall clustering around the line suggests that the model captures
    the general relationship between subject results and Z-score reasonably well.
    """
    )

    st.markdown("---")
    st.caption("G.C.E A/L 2020 SRI LANKA | Z-score Prediction & Probabilistic Simulation")


elif page == "What-If Simulator":
    st.title("🎮 What-If Z-score Simulator")
    st.markdown(
    """
    <script>
        window.scrollTo(0, 0);
    </script>
    """,
    unsafe_allow_html=True
    )

    st.subheader("👤 Student Profile")

    col1, col2 = st.columns(2)

    with col1:
        stream = st.selectbox("Stream", df['stream'].unique())
        syllabus = st.selectbox("Syllabus", df['syllabus'].unique())

    with col2:
       gender = st.radio("Gender", df['gender'].unique())

    st.subheader("📘 Subject Results")
    sub1 = st.select_slider("Subject 1 Grade", ['F','S','C','B','A'], value='C')
    sub2 = st.select_slider("Subject 2 Grade", ['F','S','C','B','A'], value='C')
    sub3 = st.select_slider("Subject 3 Grade", ['F','S','C','B','A'], value='C')

    input_df = pd.DataFrame([{
        'stream': stream,
        'gender': gender,
        'syllabus': syllabus,
        'sub1_r': grade_mapping[sub1],
        'sub2_r': grade_mapping[sub2],
        'sub3_r': grade_mapping[sub3]
    }])

    pred_z = model.predict(input_df)[0]

    st.markdown(f"""
    <div class="z-score-container-mini">
        <span class="z-score-label-mini">🎯 Predicted Z-score</span>
        <span class="z-score-value-mini">{pred_z:.4f}</span>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.caption("G.C.E A/L 2020 SRI LANKA | Z-score Prediction & Probabilistic Simulation")

elif page == "Probabilistic Simulation":
    st.title("🎲 Probabilistic Z-score Simulation")
    st.markdown(
    """
    <script>
        window.scrollTo(0, 0);
    </script>
    """,
    unsafe_allow_html=True
    )

    n_sim = st.slider("Number of simulations", 100, 5000, 1000)

    st.subheader("👤 Student Profile")

    col1, col2 = st.columns(2)

    with col1:
        stream = st.selectbox("Stream", df['stream'].unique())
        syllabus = st.selectbox("Syllabus", df['syllabus'].unique())

    with col2:
       gender = st.radio("Gender", df['gender'].unique())

    st.subheader("📘 Subject Results")
    sub1 = st.select_slider("Subject 1 Grade", ['F','S','C','B','A'], value='C')
    sub2 = st.select_slider("Subject 2 Grade", ['F','S','C','B','A'], value='C')
    sub3 = st.select_slider("Subject 3 Grade", ['F','S','C','B','A'], value='C')

    input_df = pd.DataFrame([{
        'stream': stream,
        'gender': gender,
        'syllabus': syllabus,
        'sub1_r': grade_mapping[sub1],
        'sub2_r': grade_mapping[sub2],
        'sub3_r': grade_mapping[sub3]
     }])
    pred_z = model.predict(input_df)[0]
    simulated_z = pred_z + np.random.normal(
        loc=0,
        scale=residual_std,
        size=n_sim
    )
    
    mean_val = round(np.mean(simulated_z), 3)
    st.markdown(f"""
       <div class="metric-card">
           <span class="metric-label">Mean Simulated Z-score</span>
           <span class="metric-value">{mean_val}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
    """
    **Interpretation:**  
    The mean simulated Z-score represents the average expected outcome when uncertainty is considered.
    It should be close to the model’s predicted Z-score, confirming that the simulation is centered
    around the model’s estimate.
    """
)
    st.markdown("<br>", unsafe_allow_html=True)
    
    prob_val = f"{round(np.mean(simulated_z > 1.0) * 100, 2)}%"
    st.markdown(f"""
       <div class="metric-card">
           <span class="metric-label">Probability Z > 1.0</span>
           <span class="metric-value">{prob_val}</span>
       </div>
       """, unsafe_allow_html=True)

    st.markdown(
    """
    **Interpretation:**  
    This value represents the likelihood that the student's Z-score will exceed 1.0 based on simulated
    outcomes. A higher probability indicates a stronger chance of achieving a competitive score for
    university admission, while a lower probability suggests higher risk and the need for improved
    subject performance.
    """
)

    fig, ax = plt.subplots(figsize=(6, 6))
    sns.histplot(simulated_z, kde=True, ax=ax, color="#4C72B0")
    ax.axvline(pred_z, color='black', linestyle='--', label="Expected Z-score")
    ax.set_title("Probabilistic Z-score Distribution", fontsize=14)
    ax.set_xlabel("Z-score")
    ax.set_ylabel("Frequency")
    ax.legend()
    sns.despine()
    st.pyplot(fig)
    st.markdown(
    """
    **Interpretation:**  
    This distribution shows the range of possible Z-scores generated through probabilistic      simulation.
    The spread reflects uncertainty in exam performance, while the dashed line represents the expected Z-score predicted by the model. A wider distribution indicates higher uncertainty, whereas a narrower distribution suggests more confidence in the predicted outcome.
    """
)

    st.markdown("---")
    st.caption("G.C.E A/L 2020 SRI LANKA | Z-score Prediction & Probabilistic Simulation")

elif page == "Assumptions & Limitations":
    st.title("📌 Assumptions & Limitations")
    st.markdown(
    """
    <script>
        window.scrollTo(0, 0);
    </script>
    """,
    unsafe_allow_html=True
    )

    st.subheader("Assumptions")
    st.markdown(
        """
        - The regression model assumes a stable relationship between subject results and Z-scores.
        - Probabilistic simulations assume that uncertainty follows a normal distribution around the
          predicted Z-score.
        - Historical A/L data patterns are assumed to be representative of future examinations.
        - Subject grading and syllabus structures are assumed to remain consistent.
        """
    )

    st.subheader("Limitations")
    st.markdown(
        """
        - The model does not account for external factors such as exam stress, marking bias, or changes
          in examination difficulty.
        - Predictions are based on historical data and may not fully reflect future policy or syllabus
          changes.
        - The simulation provides probabilistic estimates, not guaranteed outcomes.
        - University admission cutoffs vary yearly and are not directly modeled.
        """
    )

    st.info(
        "This application is intended as a decision-support tool and should not be used as a definitive predictor of examination outcomes."
    )  