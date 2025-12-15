"""
Model Ensemble Analysis
Creates ensemble predictions by averaging different model combinations and compares performance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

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

def create_ensembles(df):
    """Create ensemble predictions by averaging different model combinations."""
    print("Creating ensemble predictions...")
    
    # Define model groups
    temporal_models = ['TCN_per_kg_predicted', 'PATCHTST_per_kg_predicted', 'LSTM_per_kg_predicted']
    tree_models = ['XGBoost_VO2_per_kg_predicted']
    linear_models = ['OLS_VO2_per_kg_predicted', 'RIDGE_VO2_per_kg_predicted', 
                     'Lasso_VO2_per_kg_predicted', 'ElasticNet_VO2_per_kg_predicted']
    
    # Create ensemble columns
    df['Temporal_Only'] = df[temporal_models].mean(axis=1)
    print(f"Temporal_Only: min={df['Temporal_Only'].min():.2f}, max={df['Temporal_Only'].max():.2f}, NaN count={df['Temporal_Only'].isna().sum()}")
    
    df['Tree_Only'] = df[tree_models].mean(axis=1)  # Just XGBoost
    df['Linear_Only'] = df[linear_models].mean(axis=1)
    
    # Combined ensembles
    df['Linear_Temporal'] = df[linear_models + temporal_models].mean(axis=1)
    df['Tree_Temporal'] = df[tree_models + temporal_models].mean(axis=1)
    df['Linear_Tree'] = df[linear_models + tree_models].mean(axis=1)
    df['All_Models'] = df[linear_models + tree_models + temporal_models].mean(axis=1)
    
    ensemble_names = ['Temporal_Only', 'Tree_Only', 'Linear_Only', 
                      'Linear_Temporal', 'Tree_Temporal', 'Linear_Tree', 'All_Models']
    
    print(f"Created {len(ensemble_names)} ensemble predictions:")
    for name in ensemble_names:
        print(f"  - {name}")
    print()
    
    return df, ensemble_names

def calculate_metrics(df, ensemble_names):
    """Calculate performance metrics for each ensemble."""
    print("Calculating performance metrics...\n")
    
    metrics_data = []
    ground_truth = df['VO2_per_kg_true'].values
    
    for ensemble in ensemble_names:
        predictions = df[ensemble].values
        
        rmse = np.sqrt(mean_squared_error(ground_truth, predictions))
        mae = mean_absolute_error(ground_truth, predictions)
        r2 = r2_score(ground_truth, predictions)
        
        metrics_data.append({
            'Ensemble': ensemble,
            'RMSE': rmse,
            'MAE': mae,
            'R²': r2
        })
        
        print(f"{ensemble:20s} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
    
    metrics_df = pd.DataFrame(metrics_data)
    print()
    return metrics_df

def plot_metrics_comparison(metrics_df, save_path='ensemble_metrics_comparison.png'):
    """Plot comparison of ensemble metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    ensembles = metrics_df['Ensemble'].values
    x_pos = np.arange(len(ensembles))
    
    # Color scheme
    colors = ['#9400D3', '#32CD32', '#FFD700', '#FF69B4', '#00CED1', '#FFA500', '#8B4513']
    
    # RMSE
    axes[0].bar(x_pos, metrics_df['RMSE'], color=colors, alpha=0.8, edgecolor='black')
    axes[0].set_xlabel('Ensemble', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('RMSE (ml/kg/min)', fontsize=12, fontweight='bold')
    axes[0].set_title('Root Mean Square Error', fontsize=13, fontweight='bold')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(ensembles, rotation=45, ha='right')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add values on bars
    for i, v in enumerate(metrics_df['RMSE']):
        axes[0].text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    
    # MAE
    axes[1].bar(x_pos, metrics_df['MAE'], color=colors, alpha=0.8, edgecolor='black')
    axes[1].set_xlabel('Ensemble', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('MAE (ml/kg/min)', fontsize=12, fontweight='bold')
    axes[1].set_title('Mean Absolute Error', fontsize=13, fontweight='bold')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(ensembles, rotation=45, ha='right')
    axes[1].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(metrics_df['MAE']):
        axes[1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    
    # R²
    axes[2].bar(x_pos, metrics_df['R²'], color=colors, alpha=0.8, edgecolor='black')
    axes[2].set_xlabel('Ensemble', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('R² Score', fontsize=12, fontweight='bold')
    axes[2].set_title('R² Score (Higher is Better)', fontsize=13, fontweight='bold')
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(ensembles, rotation=45, ha='right')
    axes[2].grid(axis='y', alpha=0.3)
    axes[2].set_ylim([0, 1])
    
    for i, v in enumerate(metrics_df['R²']):
        axes[2].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Metrics comparison plot saved to: {save_path}\n")
    plt.close()

def plot_time_series_comparison(df, ensemble_names, save_path='ensemble_timeseries_comparison.png'):
    """Plot time series of all ensembles vs ground truth."""
    fig, ax = plt.subplots(figsize=(18, 8))
    
    x_values = np.arange(len(df))
    ground_truth = df['VO2_per_kg_true'].values
    
    # Plot ground truth
    ax.plot(x_values, ground_truth, label='Ground Truth', 
            color='black', linewidth=3.5, linestyle='-', alpha=1.0, zorder=10)
    
    # Color scheme for ensembles
    colors = ['#9400D3', '#32CD32', '#FFD700', '#FF69B4', '#00CED1', '#FFA500', '#8B4513']
    
    # Plot each ensemble
    for i, ensemble in enumerate(ensemble_names):
        ax.plot(x_values, df[ensemble].values, 
               label=ensemble.replace('_', ' '), 
               linewidth=2, linestyle='-', alpha=0.7, 
               color=colors[i % len(colors)], zorder=5)
    
    ax.set_xlabel('Time (Sample Index)', fontsize=13, fontweight='bold')
    ax.set_ylabel('VO₂/kg (ml/kg/min)', fontsize=13, fontweight='bold')
    ax.set_title('Ensemble Predictions vs Ground Truth', fontsize=15, fontweight='bold', pad=20)
    ax.legend(loc='upper left', fontsize=10, framealpha=0.95, ncol=2)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Time series comparison plot saved to: {save_path}\n")
    plt.close()

def plot_ensemble_subplots(df, ensemble_names, save_path='ensemble_subplots_comparison.png'):
    """Plot ensembles in separate subplots for clarity."""
    fig, axes = plt.subplots(4, 2, figsize=(20, 16), sharex=True)
    axes = axes.flatten()
    
    x_values = np.arange(len(df))
    ground_truth = df['VO2_per_kg_true'].values
    
    colors = ['#9400D3', '#32CD32', '#FFD700', '#FF69B4', '#00CED1', '#FFA500', '#8B4513']
    
    for i, ensemble in enumerate(ensemble_names):
        ax = axes[i]
        
        # Plot ground truth
        ax.plot(x_values, ground_truth, label='Ground Truth', 
                color='black', linewidth=3, linestyle='-', alpha=1.0, zorder=10)
        
        # Plot ensemble
        ax.plot(x_values, df[ensemble].values, 
               label=ensemble.replace('_', ' '), 
               linewidth=2.5, linestyle='-', alpha=0.8, 
               color=colors[i % len(colors)], zorder=5)
        
        ax.set_ylabel('VO₂/kg (ml/kg/min)', fontsize=11, fontweight='bold')
        ax.set_title(ensemble.replace('_', ' '), fontsize=12, fontweight='bold', pad=10)
        ax.legend(loc='upper right', fontsize=9, framealpha=0.95)
        ax.grid(True, alpha=0.3, linestyle='--')
    
    # Hide extra subplot
    axes[-1].axis('off')
    
    # Set x-label for bottom plots
    axes[-2].set_xlabel('Time (Sample Index)', fontsize=12, fontweight='bold')
    axes[-3].set_xlabel('Time (Sample Index)', fontsize=12, fontweight='bold')
    
    fig.suptitle('Ensemble Model Predictions Comparison', fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Subplot comparison plot saved to: {save_path}\n")
    plt.close()

def save_ensemble_data(df, ensemble_names, save_path='ensemble_predictions.csv'):
    """Save ensemble predictions to CSV."""
    # Select columns to save
    cols_to_save = ['VO2_per_kg_true'] + ensemble_names
    df_save = df[cols_to_save].copy()
    
    df_save.to_csv(save_path, index=False)
    print(f"Ensemble predictions saved to: {save_path}\n")

if __name__ == "__main__":
    print("="*70)
    print("MODEL ENSEMBLE ANALYSIS")
    print("="*70)
    print()
    
    # Load data
    csv_path = "Other_model_result/VO2_Predicted_vs_actual.csv"
    df = load_data(csv_path, skip_rows=122)
    
    # Create ensembles
    df, ensemble_names = create_ensembles(df)
    
    # Calculate metrics
    metrics_df = calculate_metrics(df, ensemble_names)
    
    # Save ensemble data
    save_ensemble_data(df, ensemble_names)
    
    # Create visualizations
    print("Creating visualizations...")
    plot_metrics_comparison(metrics_df)
    plot_time_series_comparison(df, ensemble_names)
    plot_ensemble_subplots(df, ensemble_names)
    
    # Print summary
    print("="*70)
    print("SUMMARY - Best Performing Ensembles:")
    print("="*70)
    print(f"\nLowest RMSE: {metrics_df.loc[metrics_df['RMSE'].idxmin(), 'Ensemble']} "
          f"({metrics_df['RMSE'].min():.4f})")
    print(f"Lowest MAE:  {metrics_df.loc[metrics_df['MAE'].idxmin(), 'Ensemble']} "
          f"({metrics_df['MAE'].min():.4f})")
    print(f"Highest R²:  {metrics_df.loc[metrics_df['R²'].idxmax(), 'Ensemble']} "
          f"({metrics_df['R²'].max():.4f})")
    print("\nAll outputs saved successfully!")
