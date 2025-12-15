"""
Weighted Ensemble Optimization using OpenMDAO
Finds optimal weights for each model to minimize RMSE.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import openmdao.api as om
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Global data storage
PREDICTIONS_DATA = None
GROUND_TRUTH = None

def load_data(file_path, skip_rows=122):
    """Load prediction data and convert to numeric."""
    print(f"Loading data from: {file_path}")
    df_full = pd.read_csv(file_path)
    df = df_full.iloc[skip_rows:].reset_index(drop=True)
    
    # Convert all columns to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Drop rows with NaN
    df = df.dropna()
    print(f"Loaded {len(df)} samples after cleaning\n")
    return df

class WeightedEnsembleComponent(om.ExplicitComponent):
    """
    OpenMDAO component that computes RMSE for weighted ensemble predictions.
    """
    
    def initialize(self):
        self.options.declare('n_models', types=int, desc='Number of models')
        self.options.declare('n_samples', types=int, desc='Number of samples')
    
    def setup(self):
        n_models = self.options['n_models']
        n_samples = self.options['n_samples']
        
        # Inputs: weights for each model
        for i in range(n_models):
            self.add_input(f'w{i}', val=1.0/n_models, desc=f'Weight for model {i}')
        
        # Outputs: RMSE
        self.add_output('rmse', val=1.0, desc='Root Mean Square Error')
        
        # Declare partials
        self.declare_partials('*', '*', method='fd')
    
    def compute(self, inputs, outputs):
        """Compute weighted ensemble RMSE."""
        n_models = self.options['n_models']
        
        # Extract weights
        weights = np.array([inputs[f'w{i}'][0] for i in range(n_models)])
        
        # Compute weighted predictions
        weighted_pred = np.zeros(len(GROUND_TRUTH))
        for i in range(n_models):
            weighted_pred += weights[i] * PREDICTIONS_DATA[:, i]
        
        # Calculate RMSE
        rmse = np.sqrt(mean_squared_error(GROUND_TRUTH, weighted_pred))
        outputs['rmse'] = rmse


def setup_optimization_problem(predictions, ground_truth, n_models):
    """Setup OpenMDAO optimization problem."""
    
    # Store data globally for the component
    global PREDICTIONS_DATA, GROUND_TRUTH
    PREDICTIONS_DATA = predictions
    GROUND_TRUTH = ground_truth
    
    # Create problem
    prob = om.Problem()
    
    # Add independent variable component for weights
    indeps = prob.model.add_subsystem('indeps', om.IndepVarComp(), promotes=['*'])
    for i in range(n_models):
        indeps.add_output(f'w{i}', val=1.0/n_models)
    
    # Add weighted ensemble component
    prob.model.add_subsystem('weighted_ensemble', 
                            WeightedEnsembleComponent(n_models=n_models, 
                                                     n_samples=len(ground_truth)),
                            promotes=['*'])
    
    # Add constraint: sum of weights = 1
    prob.model.add_subsystem('sum_constraint',
                            om.ExecComp(f'sum_w = {" + ".join([f"w{i}" for i in range(n_models)])}',
                                       **{f'w{i}': 1.0/n_models for i in range(n_models)}),
                            promotes=['*'])
    
    # Setup optimizer - Using Particle Swarm Optimization (gradient-free)
    try:
        prob.driver = om.pyOptSparseDriver()
        prob.driver.options['optimizer'] = 'ALPSO'  # Augmented Lagrangian Particle Swarm Optimizer
        prob.driver.options['print_results'] = True
        
        # PSO specific options
        prob.driver.opt_settings['SwarmSize'] = 50  # Number of particles
        prob.driver.opt_settings['maxOuterIter'] = 200  # Maximum iterations
        prob.driver.opt_settings['maxInnerIter'] = 10  # Inner iterations for constraint handling
        prob.driver.opt_settings['rtol'] = 1e-6  # Relative tolerance
        prob.driver.opt_settings['atol'] = 1e-8  # Absolute tolerance
        prob.driver.opt_settings['dtol'] = 1e-4  # Diversity tolerance
        
        print("Using Particle Swarm Optimization (ALPSO) - gradient-free method")
        print(f"  Swarm size: 50 particles")
        print(f"  Max iterations: 200\n")
        
    except Exception as e:
        print(f"Warning: Could not load pyOptSparse/ALPSO: {e}")
        print("Falling back to SciPy SLSQP (gradient-based)\n")
        prob.driver = om.ScipyOptimizeDriver()
        prob.driver.options['optimizer'] = 'SLSQP'
        prob.driver.options['maxiter'] = 500
        prob.driver.options['tol'] = 1e-8
    
    # Add design variables (weights)
    for i in range(n_models):
        prob.model.add_design_var(f'w{i}', lower=0.0, upper=1.0)
    
    # Add objective (minimize RMSE)
    prob.model.add_objective('rmse')
    
    # Add constraint (sum of weights = 1)
    prob.model.add_constraint('sum_w', equals=1.0)
    
    return prob


def optimize_weights(df, model_columns):
    """Run optimization to find best weights."""
    print("="*70)
    print("WEIGHT OPTIMIZATION USING OpenMDAO")
    print("="*70)
    print()
    
    # Prepare data
    ground_truth = df['VO2_per_kg_true'].values
    predictions = df[model_columns].values
    n_models = len(model_columns)
    
    print(f"Optimizing weights for {n_models} models...")
    print(f"Number of samples: {len(ground_truth)}")
    print(f"Models: {', '.join(model_columns)}\n")
    
    # Setup and run optimization
    prob = setup_optimization_problem(predictions, ground_truth, n_models)
    prob.setup()
    
    # Initial guess: equal weights
    print("Initial weights (equal weighting):")
    for i in range(n_models):
        print(f"  {model_columns[i]:40s}: {1.0/n_models:.4f}")
    
    # Calculate initial RMSE
    initial_pred = predictions.mean(axis=1)
    initial_rmse = np.sqrt(mean_squared_error(ground_truth, initial_pred))
    print(f"\nInitial RMSE (equal weights): {initial_rmse:.4f}\n")
    
    print("Running optimization...")
    prob.run_driver()
    
    # Extract optimized weights
    optimized_weights = {}
    for i in range(n_models):
        optimized_weights[model_columns[i]] = prob.get_val(f'w{i}')[0]
    
    optimal_rmse = prob.get_val('rmse')[0]
    
    print("\n" + "="*70)
    print("OPTIMIZATION RESULTS")
    print("="*70)
    print("\nOptimized weights:")
    for model, weight in optimized_weights.items():
        print(f"  {model:40s}: {weight:.4f}")
    
    print(f"\nOptimized RMSE: {optimal_rmse:.4f}")
    print(f"Improvement: {initial_rmse - optimal_rmse:.4f} ({(initial_rmse - optimal_rmse)/initial_rmse * 100:.2f}%)")
    
    # Verify constraint
    sum_weights = sum(optimized_weights.values())
    print(f"\nSum of weights: {sum_weights:.6f} (should be 1.0)")
    
    return optimized_weights, optimal_rmse


def evaluate_weighted_ensemble(df, model_columns, weights):
    """Evaluate the weighted ensemble with optimized weights."""
    ground_truth = df['VO2_per_kg_true'].values
    
    # Compute weighted prediction
    weighted_pred = np.zeros(len(ground_truth))
    for model, weight in weights.items():
        weighted_pred += weight * df[model].values
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(ground_truth, weighted_pred))
    mae = mean_absolute_error(ground_truth, weighted_pred)
    r2 = r2_score(ground_truth, weighted_pred)
    
    print("\n" + "="*70)
    print("WEIGHTED ENSEMBLE PERFORMANCE")
    print("="*70)
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"R²:   {r2:.4f}")
    
    return weighted_pred, rmse, mae, r2


def plot_weights(weights, save_path='optimized_weights.png'):
    """Plot optimized weights."""
    models = list(weights.keys())
    weight_values = list(weights.values())
    
    # Clean model names
    clean_names = [m.replace('_VO2_per_kg_predicted', '').replace('_per_kg_predicted', '') 
                   for m in models]
    
    # Define colors by category
    colors = []
    for model in models:
        if 'TCN' in model or 'PATCHTST' in model or 'LSTM' in model:
            colors.append('#9400D3')  # Purple for temporal
        elif 'XGBoost' in model:
            colors.append('#32CD32')  # Green for tree
        else:
            colors.append('#FFD700')  # Yellow for linear
    
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(range(len(models)), weight_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax.set_xlabel('Model', fontsize=13, fontweight='bold')
    ax.set_ylabel('Optimized Weight', fontsize=13, fontweight='bold')
    ax.set_title('Optimized Model Weights (OpenMDAO Optimization)', fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(clean_names, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.axhline(y=1.0/len(models), color='red', linestyle='--', linewidth=2, alpha=0.7, label='Equal Weight')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, weight_values)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nWeights plot saved to: {save_path}")
    plt.close()


def plot_comparison(df, model_columns, weights, save_path='optimized_vs_equal_weights.png'):
    """Compare optimized weights vs equal weights."""
    ground_truth = df['VO2_per_kg_true'].values
    
    # Equal weights prediction
    equal_pred = df[model_columns].mean(axis=1).values
    
    # Optimized weights prediction
    optimized_pred = np.zeros(len(ground_truth))
    for model, weight in weights.items():
        optimized_pred += weight * df[model].values
    
    # Calculate metrics
    equal_rmse = np.sqrt(mean_squared_error(ground_truth, equal_pred))
    opt_rmse = np.sqrt(mean_squared_error(ground_truth, optimized_pred))
    
    fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
    x_values = np.arange(len(ground_truth))
    
    # Plot 1: Equal weights
    axes[0].plot(x_values, ground_truth, label='Ground Truth', 
                 color='black', linewidth=3, linestyle='-', alpha=1.0, zorder=10)
    axes[0].plot(x_values, equal_pred, label=f'Equal Weights (RMSE={equal_rmse:.4f})', 
                 color='blue', linewidth=2.5, linestyle='-', alpha=0.7, zorder=5)
    axes[0].set_ylabel('VO₂/kg (ml/kg/min)', fontsize=12, fontweight='bold')
    axes[0].set_title('Equal Weights Ensemble', fontsize=13, fontweight='bold', pad=10)
    axes[0].legend(loc='upper right', fontsize=11, framealpha=0.95)
    axes[0].grid(True, alpha=0.3, linestyle='--')
    
    # Plot 2: Optimized weights
    axes[1].plot(x_values, ground_truth, label='Ground Truth', 
                 color='black', linewidth=3, linestyle='-', alpha=1.0, zorder=10)
    axes[1].plot(x_values, optimized_pred, label=f'Optimized Weights (RMSE={opt_rmse:.4f})', 
                 color='red', linewidth=2.5, linestyle='-', alpha=0.7, zorder=5)
    axes[1].set_xlabel('Time (Sample Index)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('VO₂/kg (ml/kg/min)', fontsize=12, fontweight='bold')
    axes[1].set_title('Optimized Weights Ensemble (OpenMDAO)', fontsize=13, fontweight='bold', pad=10)
    axes[1].legend(loc='upper right', fontsize=11, framealpha=0.95)
    axes[1].grid(True, alpha=0.3, linestyle='--')
    
    fig.suptitle(f'Ensemble Comparison: Improvement = {equal_rmse - opt_rmse:.4f} RMSE', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved to: {save_path}")
    plt.close()


def save_results(weights, metrics, save_path='optimized_weights_results.csv'):
    """Save optimization results to CSV."""
    results = []
    for model, weight in weights.items():
        clean_name = model.replace('_VO2_per_kg_predicted', '').replace('_per_kg_predicted', '')
        results.append({
            'Model': clean_name,
            'Optimized_Weight': weight
        })
    
    df_results = pd.DataFrame(results)
    
    # Add metrics as a separate row
    metrics_row = pd.DataFrame([{
        'Model': 'ENSEMBLE_METRICS',
        'Optimized_Weight': f"RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, R²={metrics['r2']:.4f}"
    }])
    
    df_results = pd.concat([df_results, metrics_row], ignore_index=True)
    df_results.to_csv(save_path, index=False)
    print(f"Results saved to: {save_path}\n")


if __name__ == "__main__":
    # Load data
    csv_path = "Other_model_result/VO2_Predicted_vs_actual.csv"
    df = load_data(csv_path, skip_rows=122)
    
    # Define model columns
    model_columns = [
        'XGBoost_VO2_per_kg_predicted',
        'OLS_VO2_per_kg_predicted',
        'RIDGE_VO2_per_kg_predicted',
        'Lasso_VO2_per_kg_predicted',
        'ElasticNet_VO2_per_kg_predicted',
        'TCN_per_kg_predicted',
        'PATCHTST_per_kg_predicted',
        'LSTM_per_kg_predicted'
    ]
    
    # Optimize weights
    optimized_weights, optimal_rmse = optimize_weights(df, model_columns)
    
    # Evaluate weighted ensemble
    weighted_pred, rmse, mae, r2 = evaluate_weighted_ensemble(df, model_columns, optimized_weights)
    
    # Save weighted predictions to dataframe
    df['Optimized_Weighted_Ensemble'] = weighted_pred
    
    # Create visualizations
    print("\nCreating visualizations...")
    plot_weights(optimized_weights)
    plot_comparison(df, model_columns, optimized_weights)
    
    # Save results
    metrics = {'rmse': rmse, 'mae': mae, 'r2': r2}
    save_results(optimized_weights, metrics)
    
    print("\n" + "="*70)
    print("OPTIMIZATION COMPLETE!")
    print("="*70)
