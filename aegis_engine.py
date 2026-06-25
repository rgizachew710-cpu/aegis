# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "numpy",
#     "pandas",
#     "scipy",
#     "matplotlib",
#     "scikit-learn",
# ]
# ///

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, roc_auc_score

# Set random seed for reproducibility
np.random.seed(42)

class TumorSimulation:
    def __init__(self, grid_size=40, max_time=1000):
        self.grid_size = grid_size
        self.max_time = max_time
        self.grid = np.zeros((grid_size, grid_size), dtype=int)
        
        # Clone Definitions:
        # 0: Empty
        # 1: Clone 0 (WT) - Sensitive to all therapies
        # 2: Clone 1 (EGFRvIII) - Fast growth, sensitive to Erlotinib
        # 3: Clone 2 (EGFRvIII + PTEN-) - Resistant to Erlotinib (downstream PTEN bypass)
        # 4: Clone 3 (MGMT-unmeth) - Resistant to Temozolomide (TMZ)
        # 5: Clone 4 (MDR: EGFRvIII + PTEN- + MGMT-unmeth + TP53-) - Resistant to both, low apoptosis
        self.num_clones = 5
        self.clone_names = [
            "WT (Clone 0)",
            "EGFRvIII (Clone 1)",
            "EGFRvIII + PTEN- (Clone 2)",
            "MGMT-unmeth (Clone 3)",
            "MDR (Clone 4)"
        ]
        
        # Intrinsic replication rates (fitness)
        self.birth_rates = {
            1: 0.08,  # WT
            2: 0.16,  # EGFRvIII (aggressive driver)
            3: 0.15,  # EGFRvIII + PTEN-
            4: 0.07,  # MGMT-unmeth (slower growth penalty)
            5: 0.13   # MDR
        }
        
        # Baseline death rates (apoptosis)
        self.base_death_rates = {
            1: 0.02,
            2: 0.02,
            3: 0.02,
            4: 0.02,
            5: 0.005  # TP53- mutation decreases apoptosis
        }
        
        # Drug sensitivities (increase death rate)
        # Erlotinib (Targeted EGFR Inhibitor)
        self.erlotinib_sens = {
            1: 0.15,
            2: 0.35,  # Highly sensitive EGFRvIII amplification
            3: 0.03,  # Resistant (PTEN- bypasses EGFR inhibition)
            4: 0.15,
            5: 0.02   # Resistant
        }
        
        # Temozolomide (TMZ - Alkylating Chemotherapy)
        self.tmz_sens = {
            1: 0.18,
            2: 0.18,
            3: 0.18,
            4: 0.01,  # Resistant (MGMT unmethylated DNA repair active)
            5: 0.01   # Resistant
        }
        
        # Biomarker shedding and clearance parameters
        self.shed_rate = 0.03
        self.decay_rate = 0.05  # half-life ~14 hours
        
        # Time-series datasets
        self.biomarkers = np.zeros((max_time + 1, self.num_clones))
        self.history_counts = np.zeros((max_time + 1, self.num_clones))
        self.history_drugs = np.zeros((max_time + 1, 2))  # [Erlotinib, TMZ]
        
        # Mutation rate per division attempt
        self.mutation_rate = 0.04
        
    def initialize_tumor(self):
        center = self.grid_size // 2
        # Initialize wild type population
        for _ in range(30):
            x = center + np.random.randint(-4, 5)
            y = center + np.random.randint(-4, 5)
            if self.grid[x, y] == 0:
                self.grid[x, y] = 1
                
        # Initialize a small seed of EGFRvIII (Clone 1) cells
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
        # Evolutionary pathways:
        # WT (1) -> EGFRvIII (2) (prob 0.6) or MGMT-unmeth (4) (prob 0.4)
        # EGFRvIII (2) -> EGFRvIII + PTEN- (3) (prob 1.0)
        # EGFRvIII + PTEN- (3) -> MDR (5) (prob 1.0)
        # MGMT-unmeth (4) -> MDR (5) (prob 1.0)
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
        
        # Find active tumor cells
        cells = np.argwhere(self.grid > 0)
        np.random.shuffle(cells)
        
        # Count current cell populations
        for c in range(1, self.num_clones + 1):
            self.history_counts[t, c - 1] = np.sum(self.grid == c)
            
        # Update biomarker shedding and decay
        if t > 0:
            self.biomarkers[t] = self.biomarkers[t - 1] * (1.0 - self.decay_rate)
        for c in range(1, self.num_clones + 1):
            cell_count = self.history_counts[t, c - 1]
            shedding = self.shed_rate * cell_count
            noise = np.random.normal(0, 0.015)
            self.biomarkers[t, c - 1] += max(0.0, shedding + noise)
            
        total_cells = len(cells)
        global_density = total_cells / (self.grid_size ** 2)
        
        # Iterate over cells for death and division
        for x, y in cells:
            clone = self.grid[x, y]
            if clone == 0:
                continue  # already died in this step
                
            # 1. Death step
            death_prob = self.base_death_rates[clone] + \
                         self.erlotinib_sens[clone] * c_erl + \
                         self.tmz_sens[clone] * c_tmz
            death_prob = min(1.0, death_prob)
            
            if np.random.rand() < death_prob:
                self.grid[x, y] = 0
                continue
                
            # 2. Replication step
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
        self.initialize_tumor()
        for t in range(self.max_time + 1):
            # Define therapy schedule
            c_erl = 0.0
            c_tmz = 0.0
            if 300 <= t < 600:
                c_erl = 1.0  # Erlotinib selection phase
            elif 600 <= t < 1000:
                c_tmz = 1.0  # Temozolomide selection phase
                
            self.run_step(t, c_erl, c_tmz)


class ChemicalNeuralNetwork:
    def __init__(self, num_inputs=5, num_outputs=5, n=3.0, Km=2.0, Vmax=1.0):
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs
        self.n = n          # Hill cooperativity coefficient
        self.Km = Km        # Threshold coefficient
        self.Vmax = Vmax    # Maximal expression rate
        # Weights matrix w_ji (binding affinities): output j, input i
        self.weights = np.random.uniform(0.1, 0.5, (num_outputs, num_inputs))
        
    def forward(self, X, weights=None):
        if weights is None:
            weights = self.weights
        # Input concentrations X: shape (T, num_inputs)
        # S_j = sum_i (w_ji * X_i)
        S = np.dot(X, weights.T) # shape (T, num_outputs)
        
        # Ultrasensitive Hill activation: Output = Vmax * S^n / (Km^n + S^n)
        S_n = S ** self.n
        Km_n = self.Km ** self.n
        # Avoid division by zero
        output = self.Vmax * S_n / (Km_n + S_n + 1e-9)
        return output

    def train(self, X_train, Y_train, lambda_reg=1e-4):
        # Y_train: shape (T, num_outputs) - Target future clone proportion
        # Optimize weights of each perceptron output independently using L-BFGS-B
        for j in range(self.num_outputs):
            target = Y_train[:, j]
            
            def loss_func(w):
                S = np.dot(X_train, w)
                S_n = S ** self.n
                Km_n = self.Km ** self.n
                y_pred = self.Vmax * S_n / (Km_n + S_n + 1e-9)
                
                # MSE + L2 regularization for sparse/realistic weights
                mse = np.mean((y_pred - target) ** 2)
                l2 = lambda_reg * np.sum(w ** 2)
                return mse + l2
            
            # Non-negative weights constraint
            w0 = self.weights[j].copy()
            bounds = [(0.0, 15.0) for _ in range(self.num_inputs)]
            res = minimize(loss_func, w0, method='L-BFGS-B', bounds=bounds)
            self.weights[j] = res.x


def run_validation_pipeline():
    print("=== Starting AEGIS In Silico Validation Pipeline ===")
    
    # 1. Run Tumor Evolution Simulation
    max_time = 1000
    sim = TumorSimulation(grid_size=40, max_time=max_time)
    print("Running Stochastic Agent-Based Simulation (1000 hours)...")
    sim.simulate()
    print("Simulation complete.")
    
    # Calculate clone proportions
    total_population = np.sum(sim.history_counts, axis=1, keepdims=True)
    # Avoid divide by zero
    total_population[total_population == 0] = 1.0
    clone_proportions = sim.history_counts / total_population
    
    # 2. Prepare Train-Test Datasets
    # Prediction offset: we want the ChNN to predict dominant clone delta_t hours in the future
    delta_t = 100
    
    # Biomarker concentrations: inputs X
    X = sim.biomarkers
    
    # Target future clone proportions
    # At time t, target is clone proportions at t + delta_t
    # Thus, length of valid target is max_time - delta_t
    valid_range = max_time - delta_t
    X_valid = X[:valid_range + 1]
    Y_target = clone_proportions[delta_t:max_time + 1]
    
    # Clean train-test split at 500-hour mark
    train_end = 500 - delta_t  # hour 400
    
    X_train = X_valid[:train_end + 1]
    Y_train = Y_target[:train_end + 1]
    
    # Testing starts at hour 500
    test_start = 500
    X_test = X[test_start:valid_range + 1]
    # Corresponding target time is test_start + delta_t (600) to max_time (1000)
    Y_test = clone_proportions[test_start + delta_t:max_time + 1]
    
    # 3. Initialize & Train ChNN
    # Tuning Km based on average biomarker concentration to keep Hill sensitivity functional
    avg_biomarker_conc = np.mean(X_train)
    Km_tuned = max(1.0, avg_biomarker_conc * 2.0)
    print(f"Tuning ChNN threshold Km to {Km_tuned:.3f} based on training data concentration scale.")
    
    chnn = ChemicalNeuralNetwork(num_inputs=5, num_outputs=5, n=3.0, Km=Km_tuned, Vmax=1.0)
    print("Optimizing Intracellular Promoters Binding Affinities (ChNN Training)...")
    chnn.train(X_train, Y_train, lambda_reg=1e-4)
    print("Optimization complete.")
    
    # 4. Predict and Evaluate on Test Data (500h - 1000h)
    print("Evaluating Predictor Performance on Withheld Test Phase (500h - 1000h)...")
    Y_pred = chnn.forward(X_test)
    
    # Predictions and actual ground truth dominant clones
    actual_dominant_clones = np.argmax(Y_test, axis=1)
    predicted_dominant_clones = np.argmax(Y_pred, axis=1)
    
    # Metrics
    test_accuracy = accuracy_score(actual_dominant_clones, predicted_dominant_clones)
    
    # Multi-class ROC AUC score
    try:
        # One-vs-Rest ROC AUC score
        # Needs probability outputs of shape (n_samples, n_classes) that sum to 1.0 row-wise
        Y_pred_probs = Y_pred / (np.sum(Y_pred, axis=1, keepdims=True) + 1e-9)
        auc_score = roc_auc_score(actual_dominant_clones, Y_pred_probs, multi_class='ovr', average='macro', labels=[0, 1, 2, 3, 4])
    except Exception as e:
        auc_score = float('nan')
        print(f"Warning: Could not calculate multi-class AUC due to class structure: {e}")
        
    print(f"--> Test Phase Dominant Clone Classification Accuracy: {test_accuracy * 100:.2f}%")
    if not np.isnan(auc_score):
        print(f"--> Test Phase One-vs-Rest ROC AUC Score: {auc_score:.4f}")
        
    # 5. Evaluate the Specific Interception Challenge at Hour 800
    # Biomarker data at hour 700 (which predicts hour 800 since delta_t = 100)
    idx_700_global = 700
    idx_700_test = idx_700_global - test_start
    
    predicted_clone_800 = predicted_dominant_clones[idx_700_test]
    actual_clone_800 = actual_dominant_clones[idx_700_test]
    
    print("\n================ INTERCEPTION CHALLENGE RESULTS ================")
    print(f"At Hour 700, predicting tumor clonal dominance for Hour 800:")
    print(f"-> Predicted Dominant Clone: {sim.clone_names[predicted_clone_800]}")
    print(f"-> Actual Dominant Clone:    {sim.clone_names[actual_clone_800]}")
    
    interception_success = (predicted_clone_800 == actual_clone_800)
    if interception_success:
        print("[SUCCESS] Interception Challenge: The intracellular biocomputing circuit correctly predicted clonal dominance 100 hours in advance! CRISPR gRNA released.")
    else:
        print("[FAILURE] Interception Challenge: The intracellular circuit failed to predict the dominant clone in advance.")
    print("================================================================\n")
    
    # 6. Generate Diagnostics Plots
    print("Generating validation diagnostics plots...")
    fig, axs = plt.subplots(2, 2, figsize=(15, 12))
    
    # Panel A: Tumor growth curves
    time_axis = np.arange(max_time + 1)
    for c in range(5):
        axs[0, 0].plot(time_axis, sim.history_counts[:, c], label=sim.clone_names[c], linewidth=2.0)
    axs[0, 0].axvline(x=300, color='r', linestyle='--', label='Erlotinib Administered')
    axs[0, 0].axvline(x=600, color='purple', linestyle='--', label='TMZ Administered')
    axs[0, 0].set_title("A. Clonal Tumor Growth Dynamics", fontsize=12, fontweight='bold')
    axs[0, 0].set_xlabel("Time (Hours)", fontsize=10)
    axs[0, 0].set_ylabel("Cell Count", fontsize=10)
    axs[0, 0].legend(loc='upper left', fontsize=9)
    axs[0, 0].grid(True, linestyle=':', alpha=0.6)
    
    # Panel B: Biomarker Concentrations
    for c in range(5):
        axs[0, 1].plot(time_axis, sim.biomarkers[:, c], label=f"Biomarker {c} (shed by Clone {c})", linewidth=1.8)
    axs[0, 1].axvline(x=300, color='r', linestyle='--')
    axs[0, 1].axvline(x=600, color='purple', linestyle='--')
    axs[0, 1].set_title("B. Circulating Biomarker Dynamics (ctDNA/Exosome Shedding)", fontsize=12, fontweight='bold')
    axs[0, 1].set_xlabel("Time (Hours)", fontsize=10)
    axs[0, 1].set_ylabel("Concentration", fontsize=10)
    axs[0, 1].legend(loc='upper left', fontsize=9)
    axs[0, 1].grid(True, linestyle=':', alpha=0.6)
    
    # Panel C: Prediction performance vs Ground Truth
    test_time_axis = np.arange(test_start, valid_range + 1)
    # Target time axis is test_time_axis + delta_t
    target_time_axis = test_time_axis + delta_t
    
    axs[1, 0].scatter(target_time_axis, actual_dominant_clones, color='blue', alpha=0.7, label='Actual Dominant Clone (Ground Truth)', s=15)
    axs[1, 0].step(target_time_axis, predicted_dominant_clones, where='mid', color='darkorange', alpha=0.8, label='ChNN Predicted Dominant Clone', linewidth=1.5)
    axs[1, 0].axvline(x=800, color='green', linestyle=':', label='Hour 800 Evaluation Target', linewidth=2.0)
    axs[1, 0].set_title("C. Dominant Clone Prediction (Withheld Testing Phase)", fontsize=12, fontweight='bold')
    axs[1, 0].set_xlabel("Future Time (Hours)", fontsize=10)
    axs[1, 0].set_ylabel("Clone Index", fontsize=10)
    axs[1, 0].set_yticks(range(5))
    axs[1, 0].set_yticklabels([f"Clone {i}" for i in range(5)])
    axs[1, 0].legend(loc='lower left', fontsize=9)
    axs[1, 0].grid(True, linestyle=':', alpha=0.6)
    
    # Panel D: Heatmap of biological weights
    im = axs[1, 1].imshow(chnn.weights, cmap='viridis', aspect='auto', vmin=0)
    axs[1, 1].set_title("D. Optimized Promoters Synaptic Affinities (w_ji)", fontsize=12, fontweight='bold')
    axs[1, 1].set_xticks(range(5))
    axs[1, 1].set_xticklabels([f"Biomarker {i}" for i in range(5)], rotation=25)
    axs[1, 1].set_yticks(range(5))
    axs[1, 1].set_yticklabels([f"Promoter {i} (gRNA)" for i in range(5)])
    axs[1, 1].set_xlabel("Biochemical Input (ctDNA)", fontsize=10)
    axs[1, 1].set_ylabel("CRISPR Output Gate", fontsize=10)
    fig.colorbar(im, ax=axs[1, 1], label='Affinity Coefficient (w)')
    
    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(__file__), "aegis_validation_results.png")
    plt.savefig(plot_path, dpi=200)
    print(f"Diagnostics plots successfully saved to: {plot_path}")
    plt.close()

if __name__ == "__main__":
    run_validation_pipeline()
