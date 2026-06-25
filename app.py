# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "numpy",
#     "pandas",
#     "scipy",
#     "matplotlib",
#     "scikit-learn",
#     "plotly",
#     "streamlit",
# ]
# ///

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import os
import base64
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score

# Page configuration for a premium, wide dashboard layout
st.set_page_config(
    page_title="AEGIS Validation Portal",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Function to read local image and convert to Base64 for custom HTML embedding
def get_base64_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    return None

img_base64 = get_base64_image("terry_fox_logo.png")
logo_html = f'<img src="data:image/png;base64,{img_base64}" style="width: 140px; height: auto; filter: drop-shadow(0 4px 8px rgba(0,0,0,0.15));"/>' if img_base64 else ''

# Custom CSS for the futuristic gradient background, text contrasts, and hover glowing cards
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Roboto+Mono:wght@400;500&display=swap');
    
    html, body, [class*="css"] {{
        font-family: 'Outfit', sans-serif;
    }}
    
    /* Futuristic vertical gradient flow */
    .stApp {{
        background: linear-gradient(180deg, 
            #ffffff 0%, 
            #f0f9ff 8%, 
            #e0f2fe 18%, 
            #06b6d4 35%, 
            #2563eb 55%, 
            #1e40af 75%, 
            #0f172a 90%, 
            #090d16 100%
        );
        background-attachment: fixed;
    }}
    
    /* Center Tribute Hero Card - styled for light background contrast */
    .tribute-card {{
        background: rgba(255, 255, 255, 0.9);
        border: 1px solid rgba(15, 23, 42, 0.1);
        border-radius: 20px;
        padding: 35px;
        color: #0f172a;
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.08);
        margin-bottom: 30px;
    }}
    
    /* Futuristic Dashboard Cards - Dark backing with scaling/glowing hover interactions */
    .premium-card {{
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 25px;
        color: #f8fafc;
        backdrop-filter: blur(12px);
        transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1);
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.2);
    }}
    
    .premium-card:hover {{
        transform: translateY(-5px) scale(1.015);
        box-shadow: 0 20px 40px rgba(6, 182, 212, 0.35);
        border: 1px solid #22d3ee;
    }}
    
    /* Small Headings within cards */
    .card-section-title {{
        font-size: 1.25rem;
        font-weight: 800;
        margin-bottom: 15px;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        padding-bottom: 8px;
    }}
    
    /* Circuit Flow block aesthetics */
    .circuit-container {{
        display: flex;
        justify-content: space-between;
        align-items: stretch;
        gap: 15px;
        margin-top: 15px;
        margin-bottom: 15px;
    }}
    
    .circuit-card {{
        flex: 1;
        padding: 16px;
        border-radius: 12px;
        background: rgba(30, 41, 59, 0.9);
        border: 1px solid #334155;
        transition: all 0.3s ease;
        text-align: center;
    }}
    
    .card-active-input {{
        border: 2px solid #38bdf8 !important;
        box-shadow: 0 0 20px rgba(56, 189, 248, 0.4) !important;
        background: rgba(12, 74, 110, 0.9) !important;
    }}
    
    .card-active-logic {{
        border: 2px solid #f97316 !important;
        box-shadow: 0 0 20px rgba(249, 115, 22, 0.4) !important;
        background: rgba(124, 45, 18, 0.9) !important;
    }}
    
    .card-active-output {{
        border: 2px solid #a855f7 !important;
        box-shadow: 0 0 20px rgba(168, 85, 247, 0.4) !important;
        background: rgba(88, 28, 135, 0.9) !important;
    }}
    
    .card-quiescent {{
        opacity: 0.4;
        border: 1px dashed #475569 !important;
        background: rgba(30, 41, 59, 0.4) !important;
    }}
    
    .circuit-title {{
        font-weight: 800;
        font-size: 0.95rem;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }}
    
    .circuit-arrow {{
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
        color: #475569;
    }}
    
    /* Scientific Note Panel */
    .note-panel {{
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.9), rgba(30, 41, 59, 0.8));
        border: 1px solid rgba(6, 182, 212, 0.3);
        border-radius: 12px;
        padding: 20px;
        margin-top: 20px;
    }}
</style>
""", unsafe_allow_html=True)

# ----------------- BIOLOGICAL ENGINE DEFINITIONS -----------------

class TumorSimulation:
    def __init__(self, grid_size=40, max_time=1000, mutation_rate=0.04, erl_start=300, tmz_start=600):
        self.grid_size = grid_size
        self.max_time = max_time
        self.grid = np.zeros((grid_size, grid_size), dtype=int)
        
        self.num_clones = 5
        self.clone_names = [
            "WT (Clone 0)",
            "EGFRvIII (Clone 1)",
            "EGFRvIII + PTEN- (Clone 2)",
            "MGMT-unmeth (Clone 3)",
            "MDR (Clone 4)"
        ]
        
        self.birth_rates = {1: 0.08, 2: 0.16, 3: 0.15, 4: 0.07, 5: 0.13}
        self.base_death_rates = {1: 0.02, 2: 0.02, 3: 0.02, 4: 0.02, 5: 0.005}
        
        self.erlotinib_sens = {1: 0.15, 2: 0.35, 3: 0.03, 4: 0.15, 5: 0.02}
        self.tmz_sens = {1: 0.18, 2: 0.18, 3: 0.18, 4: 0.01, 5: 0.01}
        
        self.shed_rate = 0.03
        self.decay_rate = 0.05
        
        self.biomarkers = np.zeros((max_time + 1, self.num_clones))
        self.history_counts = np.zeros((max_time + 1, self.num_clones))
        self.history_drugs = np.zeros((max_time + 1, 2))
        
        self.mutation_rate = mutation_rate
        self.erl_start = erl_start
        self.tmz_start = tmz_start
        
    def initialize_tumor(self):
        center = self.grid_size // 2
        for _ in range(30):
            x = center + np.random.randint(-4, 5)
            y = center + np.random.randint(-4, 5)
            if self.grid[x, y] == 0:
                self.grid[x, y] = 1
        for _ in range(5):
            x = center + np.random.randint(-4, 5)
            y = center + np.random.randint(-4, 5)
            if self.grid[x, y] == 0:
                self.grid[x, y] = 2

    def get_empty_neighbors(self, x, y):
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    if self.grid[nx, ny] == 0:
                        neighbors.append((nx, ny))
        return neighbors

    def mutate_clone(self, parent_clone):
        if parent_clone == 1:
            return 2 if np.random.rand() < 0.6 else 4
        elif parent_clone == 2:
            return 3
        elif parent_clone == 3:
            return 5
        elif parent_clone == 4:
            return 5
        else:
            return 5

    def run_step(self, t, c_erl, c_tmz):
        self.history_drugs[t] = [c_erl, c_tmz]
        cells = np.argwhere(self.grid > 0)
        np.random.shuffle(cells)
        
        for c in range(1, self.num_clones + 1):
            self.history_counts[t, c - 1] = np.sum(self.grid == c)
            
        if t > 0:
            self.biomarkers[t] = self.biomarkers[t - 1] * (1.0 - self.decay_rate)
        for c in range(1, self.num_clones + 1):
            cell_count = self.history_counts[t, c - 1]
            shedding = self.shed_rate * cell_count
            noise = np.random.normal(0, 0.015)
            self.biomarkers[t, c - 1] += max(0.0, shedding + noise)
            
        total_cells = len(cells)
        global_density = total_cells / (self.grid_size ** 2)
        
        for x, y in cells:
            clone = self.grid[x, y]
            if clone == 0:
                continue
                
            death_prob = self.base_death_rates[clone] + \
                         self.erlotinib_sens[clone] * c_erl + \
                         self.tmz_sens[clone] * c_tmz
            death_prob = min(1.0, death_prob)
            
            if np.random.rand() < death_prob:
                self.grid[x, y] = 0
                continue
                
            birth_prob = self.birth_rates[clone] * (1.0 - global_density)
            if np.random.rand() < birth_prob:
                neighbors = self.get_empty_neighbors(x, y)
                if neighbors:
                    nx, ny = neighbors[np.random.randint(len(neighbors))]
                    daughter_clone = clone
                    if np.random.rand() < self.mutation_rate:
                        daughter_clone = self.mutate_clone(clone)
                    self.grid[nx, ny] = daughter_clone

    def simulate(self):
        np.random.seed(42)
        self.initialize_tumor()
        for t in range(self.max_time + 1):
            c_erl = 0.0
            c_tmz = 0.0
            if self.erl_start <= t < self.tmz_start:
                c_erl = 1.0
            elif self.tmz_start <= t < 1000:
                c_tmz = 1.0
            self.run_step(t, c_erl, c_tmz)


class ChemicalNeuralNetwork:
    def __init__(self, num_inputs=5, num_outputs=5, n=3.0, Km=2.0, Vmax=1.0):
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs
        self.n = n
        self.Km = Km
        self.Vmax = Vmax
        self.weights = np.random.uniform(0.1, 0.5, (num_outputs, num_inputs))
        
    def forward(self, X, weights=None):
        if weights is None:
            weights = self.weights
        S = np.dot(X, weights.T)
        S_n = S ** self.n
        Km_n = self.Km ** self.n
        output = self.Vmax * S_n / (Km_n + S_n + 1e-9)
        return output

    def train(self, X_train, Y_train, lambda_reg=1e-4):
        for j in range(self.num_outputs):
            target = Y_train[:, j]
            def loss_func(w):
                S = np.dot(X_train, w)
                S_n = S ** self.n
                Km_n = self.Km ** self.n
                y_pred = self.Vmax * S_n / (Km_n + S_n + 1e-9)
                mse = np.mean((y_pred - target) ** 2)
                l2 = lambda_reg * np.sum(w ** 2)
                return mse + l2
            w0 = self.weights[j].copy()
            bounds = [(0.0, 15.0) for _ in range(self.num_inputs)]
            res = minimize(loss_func, w0, method='L-BFGS-B', bounds=bounds)
            self.weights[j] = res.x

# ----------------- TOP HERO SECTION: TRIBUTE & BRANDING -----------------

st.markdown(
    f"""
    <div class="tribute-card">
        <div style="display: flex; align-items: center; gap: 40px; flex-wrap: wrap;">
            <div style="flex: 0 0 auto; text-align: center; margin: 0 auto;">
                {logo_html}
            </div>
            <div style="flex: 1; min-width: 300px;">
                <h1 style="color: #0f172a; font-weight: 800; font-size: 2.8rem; margin-bottom: 5px; margin-top: 0; letter-spacing: -0.5px;">Project AEGIS</h1>
                <h3 style="color: #2563eb; font-weight: 600; font-size: 1.3rem; margin-top: 0; margin-bottom: 22px; text-transform: uppercase; letter-spacing: 1px;">
                    Autonomous Evolutionary Genome Interception System
                </h3>
                <div style="font-style: italic; font-size: 1.08rem; line-height: 1.6; color: #334155; text-align: justify; border-left: 4px solid #2563eb; padding-left: 20px;">
                    "Terry Fox crossed Canada on one leg, giving his final strength to raise fund against cancer research. 
                    Yet decades later, cancer still evolves faster than our treatments. Project AEGIS aims to change that 
                    by using engineered sentinel cells to continuously monitor tumor changes in real time, enabling earlier 
                    intervention before resistance can fully develop. The goal is simple: help medicine keep pace with cancer."
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# ----------------- MAIN COLUMN SPLIT -----------------

col_left, col_right = st.columns([1, 2.2])

# Initialize Session State Dataset
if "dataset" not in st.session_state:
    st.session_state.dataset = pd.read_csv("clinical_sample_data.csv")

# 1. LEFT COLUMN: CONFIGURATION, DATA ENTRY & NOISE CONTROLS
with col_left:
    st.markdown('<div class="premium-card">', unsafe_allow_html=True)
    st.markdown('<div class="card-section-title">Data Management Center</div>', unsafe_allow_html=True)
    
    data_source = st.radio(
        "Select Active Data Source", 
        ["Stochastic Growth Simulator", "Interactive Clinical ctDNA Portal"]
    )
    
    # Toggle noise level
    noise_pct = st.slider(
        "Biological Noise / Degradation Level (%)",
        0, 50, 15,
        help="Injects synthetic errors, dropouts, and biochemical noise to test promoter robustness."
    )
    
    if data_source == "Stochastic Growth Simulator":
        st.markdown("<br/><b>Simulation Parameters</b>", unsafe_allow_html=True)
        grid_size = st.slider("Lattice Grid Size", 20, 60, 40)
        mutation_rate = st.slider("Mutation Coefficient (μ)", 0.00, 0.10, 0.04)
        erl_start = st.slider("Erlotinib Delivery (Hour)", 100, 500, 300)
        tmz_start = st.slider("Temozolomide Delivery (Hour)", 500, 900, 600)
        
        sim = TumorSimulation(grid_size=grid_size, mutation_rate=mutation_rate, erl_start=erl_start, tmz_start=tmz_start)
        sim.simulate()
        counts = sim.history_counts
        original_biomarkers = sim.biomarkers
        drugs = sim.history_drugs
        max_time = 1000
    
    else:
        st.markdown("<br/><b>Clinical Time-Series Portal</b>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload ctDNA CSV File", type="csv")
        
        if uploaded_file is not None:
            st.session_state.dataset = pd.read_csv(uploaded_file)
            st.success("Uploaded file applied.")
            
        # File resetting option
        if st.button("Reset to Default Template"):
            st.session_state.dataset = pd.read_csv("clinical_sample_data.csv")
            st.rerun()
            
        # Dynamic Data Editor (Allows live user modification, adding rows, deleting rows)
        st.markdown("##### Live Patient Data Table")
        st.markdown("<small>Use the grid to edit concentrations directly. Add rows using the '+' button at the bottom, or select rows and press 'Delete' on your keyboard.</small>", unsafe_allow_html=True)
        
        edited_df = st.data_editor(
            st.session_state.dataset,
            num_rows="dynamic",
            use_container_width=True
        )
        st.session_state.dataset = edited_df
        
        # Sort and process the edited dataset
        df_processed = st.session_state.dataset.copy()
        df_processed = df_processed.dropna(subset=[df_processed.columns[0]])
        df_processed = df_processed.sort_values(by=df_processed.columns[0]).reset_index(drop=True)
        
        max_time = 1000
        time_new = np.arange(0, max_time + 1)
        original_biomarkers = np.zeros((max_time + 1, 5))
        
        time_col = df_processed.columns[0]
        biomarker_cols = [c for c in df_processed.columns if c != time_col]
        
        # Interpolate custom data points to a continuous timeline
        for idx in range(min(5, len(biomarker_cols))):
            original_biomarkers[:, idx] = np.interp(time_new, df_processed[time_col], df_processed[biomarker_cols[idx]])
            
        drugs = np.zeros((max_time + 1, 2))
        drugs[300:600, 0] = 1.0
        drugs[600:1000, 1] = 1.0
        counts = original_biomarkers * 100
        
    st.markdown('</div>', unsafe_allow_html=True)

# Apply noise function to create inputs
biomarkers = original_biomarkers.copy()
if noise_pct > 0:
    np.random.seed(42)
    noise_amplitude = (noise_pct / 100.0) * np.max(biomarkers)
    noise = np.random.normal(0, noise_amplitude, biomarkers.shape)
    dropout_mask = np.random.binomial(1, 1.0 - (noise_pct / 200.0), biomarkers.shape)
    biomarkers = (biomarkers + noise) * dropout_mask
    biomarkers = np.clip(biomarkers, 0, None)

# Pipeline Calculations
clone_names = ["WT (Clone 0)", "EGFRvIII (Clone 1)", "EGFRvIII + PTEN- (Clone 2)", "MGMT-unmeth (Clone 3)", "MDR (Clone 4)"]
total_pop = np.sum(counts, axis=1, keepdims=True)
total_pop[total_pop == 0] = 1.0
clone_proportions = counts / total_pop

delta_t = 100
valid_range = max_time - delta_t

X_valid = biomarkers[:valid_range + 1]
Y_target = clone_proportions[delta_t:max_time + 1]

train_end = 500 - delta_t
test_start = 500

X_train = X_valid[:train_end + 1]
Y_train = Y_target[:train_end + 1]

X_test = biomarkers[test_start:valid_range + 1]
Y_test = clone_proportions[test_start + delta_t:max_time + 1]

avg_train_conc = np.mean(X_train)
Km_tuned = max(1.0, avg_train_conc * 2.0)
chnn = ChemicalNeuralNetwork(num_inputs=5, num_outputs=5, n=3.0, Km=Km_tuned, Vmax=1.0)
chnn.train(X_train, Y_train, lambda_reg=1e-4)

Y_pred = chnn.forward(X_test)
actual_dominant = np.argmax(Y_test, axis=1)
predicted_dominant = np.argmax(Y_pred, axis=1)
test_accuracy = accuracy_score(actual_dominant, predicted_dominant)

# 2. RIGHT COLUMN: OPERATIONAL SCREEN
with col_right:
    # Card: Scrubber
    st.markdown('<div class="premium-card">', unsafe_allow_html=True)
    st.markdown('<div class="card-section-title">Real-Time Operational Scrubber</div>', unsafe_allow_html=True)
    scrub_hour = st.slider("Set active system timepoint", 0, max_time, 700)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # State mapping at selected hour
    current_biomarkers = biomarkers[scrub_hour]
    active_input_idx = np.argmax(current_biomarkers)
    max_input_signal = current_biomarkers[active_input_idx]
    
    if scrub_hour < test_start:
        is_quiescent = True
        status_text = "SYSTEM LEARNING / CALIBRATING"
        logic_active_idx = -1
        output_grna = "NONE"
    else:
        is_quiescent = False
        status_text = "SYSTEM RUNNING IN CLOSED-LOOP"
        idx_test = min(scrub_hour - test_start, len(Y_pred) - 1)
        current_outputs = Y_pred[idx_test]
        logic_active_idx = np.argmax(current_outputs)
        output_grna = f"gRNA Array {logic_active_idx} (Targeting: {clone_names[logic_active_idx]})"

    c1_class = "card-active-input" if max_input_signal > 0.05 else "card-quiescent"
    c2_class = "card-active-logic" if (not is_quiescent and current_outputs[logic_active_idx] > 0.2) else "card-quiescent"
    c3_class = "card-active-output" if (not is_quiescent and current_outputs[logic_active_idx] > 0.5) else "card-quiescent"

    # Card: Circuit Schematic & Statistics
    st.markdown('<div class="premium-card">', unsafe_allow_html=True)
    
    col_schematic, col_stats = st.columns([2, 1])
    
    with col_schematic:
        st.markdown('<div class="card-section-title">Intracellular Logic Circuit Map</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="circuit-container">
            <div class="circuit-card {c1_class}">
                <div class="circuit-title" style="color: #38bdf8;">Input Interception</div>
                <div style="font-size: 0.85rem; margin-top: 8px;">
                    ctDNA Signal: {max_input_signal:.2f}<br/>
                    Target: Biomarker {active_input_idx}
                </div>
            </div>
            <div class="circuit-arrow">➔</div>
            <div class="circuit-card {c2_class}">
                <div class="circuit-title" style="color: #f97316;">Intracellular Logic</div>
                <div style="font-size: 0.85rem; margin-top: 8px;">
                    Promoter: Gate {logic_active_idx if logic_active_idx >= 0 else 'N/A'}<br/>
                    Kinetics: n = 3.0
                </div>
            </div>
            <div class="circuit-arrow">➔</div>
            <div class="circuit-card {c3_class}">
                <div class="circuit-title" style="color: #a855f7;">Therapeutic Output</div>
                <div style="font-size: 0.85rem; margin-top: 8px;">
                    Output: {output_grna}<br/>
                    Status: Secretion Active
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_stats:
        st.markdown('<div class="card-section-title">Circuit Statistics</div>', unsafe_allow_html=True)
        status_color = "#22c55e" if test_accuracy > 0.85 else "#f97316"
        
        eval_idx_700_test = 700 - test_start
        predicted_800 = predicted_dominant[eval_idx_700_test]
        actual_800 = actual_dominant[eval_idx_700_test]
        interception_success = (predicted_800 == actual_800)
        
        st.markdown(f"""
        <div style="font-size: 0.9rem; line-height: 1.4;">
            <p style="margin: 4px 0;"><b>Mode:</b> {status_text}</p>
            <p style="margin: 4px 0;"><b>Accuracy:</b> <span style="color: {status_color}; font-weight: bold;">{test_accuracy * 100:.2f}%</span></p>
            <p style="margin: 4px 0;"><b>Hour 800 Interception:</b> <span style="color: {"#22c55e" if interception_success else "#ef4444"}; font-weight: bold;">{"SUCCESS" if interception_success else "FAILURE"}</span></p>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown('</div>', unsafe_allow_html=True)

# ----------------- TIMELINE GRAPH PANELS -----------------

# Card: Growth & Biomarkers
st.markdown('<div class="premium-card">', unsafe_allow_html=True)
st.markdown('<div class="card-section-title">Clonal & Biomarker Dynamics Timeline</div>', unsafe_allow_html=True)

col3, col4 = st.columns(2)
time_axis = np.arange(max_time + 1)

with col3:
    fig_growth = go.Figure()
    for c in range(5):
        fig_growth.add_trace(go.Scatter(
            x=time_axis, y=counts[:, c], name=clone_names[c], mode='lines', line=dict(width=2.5)
        ))
    fig_growth.add_vline(x=300, line_dash="dash", line_color="#ef4444", annotation_text="Erlotinib Start")
    fig_growth.add_vline(x=600, line_dash="dash", line_color="#a855f7", annotation_text="Chemo Start")
    fig_growth.add_vline(x=scrub_hour, line_width=2, line_color="white")
    
    fig_growth.update_layout(
        title="Tumor Growth Dynamics (Cell Counts)",
        xaxis_title="Time (Hours)",
        yaxis_title="Cell Count",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_growth, use_container_width=True)

with col4:
    fig_bio = go.Figure()
    for c in range(5):
        fig_bio.add_trace(go.Scatter(
            x=time_axis, y=original_biomarkers[:, c], name=f"Clean Biomarker {c}", mode='lines', line=dict(width=1.5, dash='dot')
        ))
        if noise_pct > 0:
            fig_bio.add_trace(go.Scatter(
                x=time_axis, y=biomarkers[:, c], name=f"Noisy Biomarker {c}", mode='lines', line=dict(width=2.5)
            ))
    fig_bio.add_vline(x=scrub_hour, line_width=2, line_color="white")
    
    fig_bio.update_layout(
        title=f"Circulating Biomarker Concentrations (Noise Level: {noise_pct}%)",
        xaxis_title="Time (Hours)",
        yaxis_title="Biomarker Signal",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_bio, use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)

# Card: Predictions vs Ground Truth & Weights
st.markdown('<div class="premium-card">', unsafe_allow_html=True)
st.markdown('<div class="card-section-title">Circuit Interception Prediction vs Ground Truth</div>', unsafe_allow_html=True)

col5, col6 = st.columns([2, 1])

with col5:
    test_time_axis = np.arange(test_start, valid_range + 1)
    target_time_axis = test_time_axis + delta_t
    
    fig_pred = go.Figure()
    fig_pred.add_trace(go.Scatter(
        x=target_time_axis, y=actual_dominant, name="Actual Dominant Clone (Ground Truth)", mode="markers", marker=dict(size=8, color='#22d3ee')
    ))
    fig_pred.add_trace(go.Scatter(
        x=target_time_axis, y=predicted_dominant, name="ChNN Predicted Dominant Clone", mode="lines", line=dict(shape='hv', color='#f97316', width=2)
    ))
    fig_pred.add_vline(x=scrub_hour + delta_t, line_width=2, line_color="white")
    
    fig_pred.update_layout(
        title="Validation Phase Target (100h In Advance)",
        xaxis_title="Future Target Time (Hours)",
        yaxis_title="Dominant Clone Index",
        yaxis=dict(tickmode='array', tickvals=[0, 1, 2, 3, 4], ticktext=[f"Clone {i}" for i in range(5)]),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_pred, use_container_width=True)

with col6:
    fig_weights = go.Figure(data=go.Heatmap(
        z=chnn.weights,
        x=[f"Biomarker {i}" for i in range(5)],
        y=[f"Promoter {i} (gRNA)" for i in range(5)],
        colorscale="Viridis",
        zmin=0
    ))
    fig_weights.update_layout(
        title="Intracellular Promoter Affinities (w_ji)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Biochemical Input (ctDNA)",
        yaxis_title="CRISPR Output Gate"
    )
    st.plotly_chart(fig_weights, use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)

# Card: Scientific Note
st.markdown('<div class="premium-card">', unsafe_allow_html=True)
st.markdown('<div class="card-section-title">Computational Scientific Note: DNA Strand Displacement & Noise Filtering</div>', unsafe_allow_html=True)
st.markdown(
    """
    The biological perceptron exploits ultrasensitive transcriptional kinetics modeled via the Hill equation 
    (cooperativity coefficient n = 3.0). This structural cooperativity acts as a high-fidelity threshold filter. 
    Even when the input signals are degraded, degraded by biological noise (e.g. up to 30%), the sigmoid activation function 
    ensures that the downstream CRISPR gRNA triggers remain binary (0 to 1). This ensures robustness in clinical applications, 
    preventing false-positive therapeutics in healthy tissue while maintaining predictive targeting in complex, heterogeneous tumor microenvironments.
    """,
    unsafe_allow_html=True
)
st.markdown('</div>', unsafe_allow_html=True)
