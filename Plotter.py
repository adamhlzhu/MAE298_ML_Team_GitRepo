import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os


def plot_model_comparison(base_folder, filter_type="lowpass_filter", save_path="model_comparison.png"):
    """
    Create a comprehensive model comparison plot with 4 subplots:
    1. Top-left: RMSE per participant
    2. Bottom-left: R² per participant
    3. Top-right: R (correlation) per participant
    4. Bottom-right: True vs Predicted VO2/kg scatter plot
    
    Parameters:
    -----------
    base_folder : str
        Path to the Train_result folder (e.g., "Train_result/lowpass_filter")
    filter_type : str
        Type of filter used ("lowpass_filter" or "no_filter")
    save_path : str
        Path to save the comparison plot
    """
    
    # Read overall summary
    summary_path = os.path.join(base_folder, "overall_summary.csv")
    if not os.path.exists(summary_path):
        print(f"Error: {summary_path} not found!")
        return
    
    summary_df = pd.read_csv(summary_path)
    
    # Collect all test results for scatter plot
    all_true_values = []
    all_pred_values = []
    
    for test_id in summary_df['test_id']:
        # Find the test results file
        id_folder = os.path.join(base_folder, f"ID_{test_id}")
        
        # Find the test results file (with seed suffix)
        test_files = [f for f in os.listdir(id_folder) if f.startswith(f"test_results_ID_{test_id}")]
        if test_files:
            test_results_path = os.path.join(id_folder, test_files[0])
            test_df = pd.read_csv(test_results_path)
            
            # Check which column names exist (handle both old and new format)
            if 'VO2_per_kg_true' in test_df.columns:
                all_true_values.extend(test_df['VO2_per_kg_true'].values)
                all_pred_values.extend(test_df['VO2_per_kg_predicted'].values)
            elif 'VO2_true_per_kg' in test_df.columns:
                all_true_values.extend(test_df['VO2_true_per_kg'].values)
                all_pred_values.extend(test_df['VO2_predicted_per_kg'].values)
            else:
                print(f"Warning: Could not find VO2 columns in {test_files[0]}")
    
    # Create figure with 4 subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Extract data from summary
    participant_ids = summary_df['test_id'].values
    rmse_values = summary_df['best_rmse_per_kg'].values
    r2_values = summary_df['best_r_squared'].values
    r_values = summary_df['best_pearson_r'].values
    
    # Calculate means
    mean_rmse = np.mean(rmse_values)
    mean_r2 = np.mean(r2_values)
    mean_r = np.mean(r_values)
    
    # ========================================
    # Subplot 1: Top-left - RMSE per participant
    # ========================================
    ax1 = axes[0, 0]
    ax1.bar(participant_ids, rmse_values, color='steelblue', alpha=0.7, edgecolor='black')
    ax1.axhline(y=mean_rmse, color='red', linestyle='--', linewidth=2, 
                label=f'Mean RMSE = {mean_rmse:.4f}')
    ax1.set_xlabel('Participant ID', fontsize=12, fontweight='bold')
    ax1.set_ylabel('RMSE (ml/kg/min)', fontsize=12, fontweight='bold')
    ax1.set_title('RMSE per Participant', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(False)
    ax1.set_xticks(participant_ids)
    
    # ========================================
    # Subplot 2: Bottom-left - R² per participant
    # ========================================
    ax2 = axes[1, 0]
    ax2.bar(participant_ids, r2_values, color='green', alpha=0.7, edgecolor='black')
    ax2.axhline(y=mean_r2, color='red', linestyle='--', linewidth=2, 
                label=f'Mean R² = {mean_r2:.4f}')
    ax2.set_xlabel('Participant ID', fontsize=12, fontweight='bold')
    ax2.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax2.set_title('R² Score per Participant', fontsize=14, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=10)
    ax2.grid(False)
    ax2.set_xticks(participant_ids)
    ax2.set_ylim([0, 1])
    
    # ========================================
    # Subplot 3: Top-right - R (correlation) per participant
    # ========================================
    ax3 = axes[0, 1]
    ax3.bar(participant_ids, r_values, color='orange', alpha=0.7, edgecolor='black')
    ax3.axhline(y=mean_r, color='red', linestyle='--', linewidth=2, 
                label=f'Mean R = {mean_r:.4f}')
    ax3.set_xlabel('Participant ID', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Pearson R', fontsize=12, fontweight='bold')
    ax3.set_title('Correlation per Participant', fontsize=14, fontweight='bold')
    ax3.legend(loc='lower right', fontsize=10)
    ax3.grid(False)
    ax3.set_xticks(participant_ids)
    ax3.set_ylim([0, 1])
    
    # ========================================
    # Subplot 4: Bottom-right - True vs Predicted scatter
    # ========================================
    ax4 = axes[1, 1]
    
    # Scatter plot
    ax4.scatter(all_true_values, all_pred_values, alpha=0.5, s=20, 
                color='blue', edgecolors='black', linewidth=0.5, label='Predictions')
    
    # Perfect prediction line (red dashed)
    min_val = min(min(all_true_values), min(all_pred_values))
    max_val = max(max(all_true_values), max(all_pred_values))
    ax4.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, 
             label='Perfect Prediction')
    
    ax4.set_xlabel('True VO2/kg (ml/kg/min)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Predicted VO2/kg (ml/kg/min)', fontsize=12, fontweight='bold')
    ax4.set_title('True vs Predicted VO2/kg', fontsize=14, fontweight='bold')
    ax4.legend(loc='upper left', fontsize=10)
    ax4.grid(False)
    ax4.set_aspect('equal', adjustable='box')
    
    # Overall title
    fig.suptitle(f'Model Performance Comparison - {filter_type.replace("_", " ").title()}', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved to: {save_path}")
    plt.show()
    
    return fig


def plot_training_curves(base_folder, filter_type="lowpass_filter"):
    """
    Plot training and validation loss curves for each participant model.
    Saves individual plots back to each ID folder.
    
    Parameters:
    -----------
    base_folder : str
        Path to the Train_result folder (e.g., "Train_result/lowpass_filter")
    filter_type : str
        Type of filter used ("lowpass_filter" or "no_filter")
    """
    
    # Read overall summary to get participant IDs
    summary_path = os.path.join(base_folder, "overall_summary.csv")
    if not os.path.exists(summary_path):
        print(f"Error: {summary_path} not found!")
        return
    
    summary_df = pd.read_csv(summary_path)
    
    print(f"Generating training curves for {len(summary_df)} participants...")
    
    for _, row in summary_df.iterrows():
        test_id = int(row['test_id'])  # Convert to int to avoid float issues
        id_folder = os.path.join(base_folder, f"ID_{test_id}")
        
        # Find the training record file
        training_files = [f for f in os.listdir(id_folder) if f.startswith(f"training_record_ID_{test_id}")]
        if not training_files:
            print(f"  Warning: No training record found for ID {test_id}")
            continue
        
        training_record_path = os.path.join(id_folder, training_files[0])
        training_df = pd.read_csv(training_record_path)
        
        # Filter out the test metrics rows (non-numeric epochs)
        numeric_df = training_df[pd.to_numeric(training_df['epoch'], errors='coerce').notna()].copy()
        numeric_df['epoch'] = numeric_df['epoch'].astype(int)
        
        # Extract test metrics (from the extra rows at the end)
        test_metrics = training_df[pd.to_numeric(training_df['epoch'], errors='coerce').isna()]
        
        # Get test metrics values
        test_rmse_raw = None
        test_rmse_perkg = None
        test_r = None
        test_r2 = None
        
        for _, metric_row in test_metrics.iterrows():
            metric_name = metric_row['epoch']
            if metric_name == 'TEST_RMSE_RAW':
                test_rmse_raw = metric_row['train_rmse']
            elif metric_name == 'TEST_RMSE_PER_KG':
                test_rmse_perkg = metric_row['train_rmse']
            elif metric_name == 'TEST_R':
                test_r = metric_row['train_rmse']
            elif metric_name == 'TEST_R_SQUARED':
                test_r2 = metric_row['train_rmse']
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot training and validation RMSE (convert to numpy arrays)
        ax.plot(numeric_df['epoch'].values, numeric_df['train_rmse'].values, 
                label='Training RMSE', color='blue', linewidth=2, marker='o', markersize=3)
        ax.plot(numeric_df['epoch'].values, numeric_df['val_rmse'].values, 
                label='Validation RMSE', color='orange', linewidth=2, marker='s', markersize=3)
        
        ax.set_xlabel('Iterations (Epochs)', fontsize=12, fontweight='bold')
        ax.set_ylabel('RMSE (ml/min)', fontsize=12, fontweight='bold')
        ax.set_title(f'Training Curves - Participant ID {test_id}', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=11)
        ax.grid(False)
        
        # Add text box with test metrics
        textstr = f'Test Metrics:\n'
        if test_rmse_perkg is not None:
            textstr += f'RMSE (VO2/kg): {test_rmse_perkg:.4f}\n'
        if test_r is not None:
            textstr += f'R: {test_r:.4f}\n'
        if test_r2 is not None:
            textstr += f'R²: {test_r2:.4f}'
        
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        plt.tight_layout()
        
        # Save to the participant's folder
        save_path = os.path.join(id_folder, f"training_curve_ID_{test_id}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Saved training curve for ID {test_id} to: {save_path}")
    
    print(f"All training curves generated and saved to individual ID folders!")


def plot_vo2_time_series(base_folder, filter_type="lowpass_filter"):
    """
    Plot VO2_per_kg ground truth vs predicted over time for each participant.
    Each participant gets their own plot with:
    - Black solid line: Ground truth VO2_per_kg
    - Colored dashed line: Predicted VO2_per_kg
    
    Parameters:
    -----------
    base_folder : str
        Path to the Train_result folder (e.g., "Train_result/lowpass_filter")
    filter_type : str
        Type of filter used ("lowpass_filter" or "no_filter")
    """
    
    # Read overall summary
    summary_path = os.path.join(base_folder, "overall_summary.csv")
    if not os.path.exists(summary_path):
        print(f"Error: {summary_path} not found!")
        return
    
    summary_df = pd.read_csv(summary_path)
    
    print(f"Generating VO2 time series plots for {len(summary_df)} participants...")
    
    for _, row in summary_df.iterrows():
        test_id = int(row['test_id'])
        id_folder = os.path.join(base_folder, f"ID_{test_id}")
        
        # Find the test results file
        test_files = [f for f in os.listdir(id_folder) if f.startswith(f"test_results_ID_{test_id}")]
        if not test_files:
            print(f"  Warning: No test results found for ID {test_id}")
            continue
        
        test_results_path = os.path.join(id_folder, test_files[0])
        test_df = pd.read_csv(test_results_path)
        
        # Check which column names exist (handle both old and new format)
        if 'VO2_per_kg_true' in test_df.columns:
            y_true = test_df['VO2_per_kg_true'].values
            y_pred = test_df['VO2_per_kg_predicted'].values
        elif 'VO2_true_per_kg' in test_df.columns:
            y_true = test_df['VO2_true_per_kg'].values
            y_pred = test_df['VO2_predicted_per_kg'].values
        else:
            print(f"  Warning: VO2 columns not found for ID {test_id}")
            continue
        
        # Check if 'Time' column exists, otherwise use index
        if 'Time' in test_df.columns:
            time = test_df['Time'].values
            x_label = 'Time'
        else:
            time = np.arange(len(y_true))
            x_label = 'Sample Index'
        
        # Calculate metrics
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        r = np.corrcoef(y_true, y_pred)[0, 1]
        ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
        ss_residual = np.sum((y_true - y_pred) ** 2)
        r2 = 1 - (ss_residual / ss_total)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Plot ground truth (black solid line)
        ax.plot(time, y_true, 
                label='Ground Truth', color='black', linewidth=2.5, linestyle='-')
        
        # Plot prediction (colored dashed line)
        ax.plot(time, y_pred, 
                label='Predicted', color='crimson', linewidth=2, linestyle='--', alpha=0.8)
        
        ax.set_xlabel(x_label, fontsize=12, fontweight='bold')
        ax.set_ylabel('VO₂ (ml/kg/min)', fontsize=12, fontweight='bold')
        ax.set_title(f'VO₂ Time Series - Participant ID {test_id}', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=11)
        ax.grid(False)
        
        # Add text box with metrics
        textstr = f'RMSE: {rmse:.3f} ml/kg/min\nR: {r:.4f}\nR²: {r2:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        plt.tight_layout()
        
        # Save to the participant's folder
        save_path = os.path.join(id_folder, f"vo2_timeseries_ID_{test_id}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Saved VO2 time series for ID {test_id} to: {save_path}")
    
    print(f"All VO2 time series plots generated and saved to individual ID folders!")

def plot_vo2_time_series_ground_truth_only(base_folder, filter_type="lowpass_filter"):
    """
    Plot ONLY the ground truth VO2_per_kg over time for each participant.
    Each participant gets their own plot with just the black solid line showing ground truth.
    
    Parameters:
    -----------
    base_folder : str
        Path to the Train_result folder (e.g., "Train_result/lowpass_filter")
    filter_type : str
        Type of filter used ("lowpass_filter" or "no_filter")
    """
    
    # Read overall summary
    summary_path = os.path.join(base_folder, "overall_summary.csv")
    if not os.path.exists(summary_path):
        print(f"Error: {summary_path} not found!")
        return
    
    summary_df = pd.read_csv(summary_path)
    
    print(f"Generating ground truth only VO2 time series plots for {len(summary_df)} participants...")
    
    for _, row in summary_df.iterrows():
        test_id = int(row['test_id'])
        id_folder = os.path.join(base_folder, f"ID_{test_id}")
        
        # Find the test results file
        test_files = [f for f in os.listdir(id_folder) if f.startswith(f"test_results_ID_{test_id}")]
        if not test_files:
            print(f"  Warning: No test results found for ID {test_id}")
            continue
        
        test_results_path = os.path.join(id_folder, test_files[0])
        test_df = pd.read_csv(test_results_path)
        
        # Check which column names exist (handle both old and new format)
        if 'VO2_per_kg_true' in test_df.columns:
            y_true = test_df['VO2_per_kg_true'].values
        elif 'VO2_true_per_kg' in test_df.columns:
            y_true = test_df['VO2_true_per_kg'].values
        else:
            print(f"  Warning: VO2 columns not found for ID {test_id}")
            continue
        
        # Check if 'Time' column exists, otherwise use index
        if 'Time' in test_df.columns:
            time = test_df['Time'].values
            x_label = 'Time'
        else:
            time = np.arange(len(y_true))
            x_label = 'Sample Index'
        
        # Calculate basic statistics
        mean_vo2 = np.mean(y_true)
        std_vo2 = np.std(y_true)
        min_vo2 = np.min(y_true)
        max_vo2 = np.max(y_true)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Plot ground truth only (black solid line)
        ax.plot(time, y_true, 
                label='Ground Truth VO₂', color='black', linewidth=2.5, linestyle='-')
        
        ax.set_xlabel(x_label, fontsize=12, fontweight='bold')
        ax.set_ylabel('VO₂ (ml/kg/min)', fontsize=12, fontweight='bold')
        ax.set_title(f'Ground Truth VO₂ Time Series - Participant ID {test_id}', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Add text box with statistics
        textstr = f'Mean: {mean_vo2:.3f} ml/kg/min\nStd: {std_vo2:.3f}\nMin: {min_vo2:.3f}\nMax: {max_vo2:.3f}'
        props = dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props, fontweight='bold')
        
        plt.tight_layout()
        
        # Save to the participant's folder with different filename
        save_path = os.path.join(id_folder, f"vo2_groundtruth_only_ID_{test_id}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Saved ground truth VO2 for ID {test_id} to: {save_path}")
    
    print(f"All ground truth only VO2 time series plots generated and saved!")

if __name__ == "__main__":
    # Plot for lowpass filtered data
    print("="*60)
    print("LOWPASS FILTER - Creating comparison plot")
    print("="*60)
    plot_model_comparison(
        base_folder="Train_result_Best_HyperP/lowpass_filter",
        filter_type="lowpass_filter",
        save_path="model_comparison_lowpass_filter_Best_HyperP.png"
    )

    plot_model_comparison(
        base_folder="Train_result_Claude_HyperP/lowpass_filter",
        filter_type="lowpass_filter",
        save_path="model_comparison_lowpass_filter_Claude_HyperP.png"
    )
    
    print("\n" + "="*60)
    print("LOWPASS FILTER - Creating training curves")
    print("="*60)
    plot_training_curves(
        base_folder="Train_result_Best_HyperP/lowpass_filter",
        filter_type="lowpass_filter"
    )
    
    print("\n" + "="*60)
    print("LOWPASS FILTER - Creating VO2 time series plots")
    print("="*60)
    plot_vo2_time_series(
        base_folder="Train_result_Best_HyperP/lowpass_filter",
        filter_type="lowpass_filter"
    )
    
    print("\n" + "="*60)
    print("LOWPASS FILTER - Creating ground truth only VO2 plots")
    print("="*60)
    plot_vo2_time_series_ground_truth_only(
        base_folder="Train_result_Best_HyperP/lowpass_filter",
        filter_type="lowpass_filter"
    )
    
