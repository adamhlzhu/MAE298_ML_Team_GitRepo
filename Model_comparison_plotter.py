import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
import seaborn as sns
# Plot participant 9

def load_rf_model_predictions(file_path, skip_rows=122):
    """
    Load RF model predictions and rotate from row-based to column-based format.
    
    The input CSV has structure:
    - Row 1: Participant 1 ground truth (time series)
    - Row 2: Participant 1 RF prediction (time series)
    - Row 3: Participant 2 ground truth (time series)
    - Row 4: Participant 2 RF prediction (time series)
    - ... (32 rows total for 16 participants)
    
    Note: Different participants have different time series lengths, so rows have
    different numbers of fields. We handle this by reading line-by-line.
    
    Parameters:
    -----------
    file_path : str
        Path to the RF predictions CSV file
    skip_rows : int
        Number of initial samples to skip (default 122 for temporal alignment)
        
    Returns:
    --------
    df : pandas.DataFrame
        DataFrame with columns: Participant_1_GT, Participant_1_RF, ..., Participant_16_GT, Participant_16_RF
    """
    print(f"Loading RF predictions from: {file_path}")
    
    # Read line by line since different participants have different lengths
    all_series = []
    with open(file_path, 'r') as f:
        for line in f:
            values = [float(x) for x in line.strip().split(',')]
            all_series.append(values)
    
    n_rows = len(all_series)
    print(f"  Total rows read: {n_rows}")
    
    # Each pair of rows is one participant (GT, Prediction)
    n_participants = n_rows // 2
    print(f"  Number of participants: {n_participants}")
    
    # Find the maximum length across all series
    max_len = max(len(s) for s in all_series)
    print(f"  Maximum time series length: {max_len}")
    
    # Create a dictionary to hold data for each participant
    data_dict = {}
    
    for i in range(n_participants):
        gt_idx = i * 2
        pred_idx = i * 2 + 1
        
        gt_series = all_series[gt_idx]
        pred_series = all_series[pred_idx]
        
        # Pad shorter series with NaN to match max length
        if len(gt_series) < max_len:
            gt_series = gt_series + [float('nan')] * (max_len - len(gt_series))
        if len(pred_series) < max_len:
            pred_series = pred_series + [float('nan')] * (max_len - len(pred_series))
        
        data_dict[f'Participant_{i+1}_GroundTruth'] = gt_series
        data_dict[f'Participant_{i+1}_RF_Prediction'] = pred_series
    
    # Create DataFrame
    df = pd.DataFrame(data_dict)
    print(f"  DataFrame shape before skipping: {df.shape}")
    
    # Skip initial rows if specified (for temporal alignment)
    if skip_rows > 0 and len(df) > skip_rows:
        df = df.iloc[skip_rows:]
        print(f"  After skipping {skip_rows} rows: {df.shape}")
    
    # Reset index
    df = df.reset_index(drop=True)
    
    print(f"  Final shape: {df.shape}")
    print(f"  First few columns: {df.columns.tolist()[:4]}")
    
    return df


def merge_rf_with_meta_df(meta_df, rf_df, participant_id=9):
    """
    Merge RF predictions for a specific participant with the meta dataframe.
    
    Parameters:
    -----------
    meta_df : pandas.DataFrame
        The main dataframe with all other model predictions
    rf_df : pandas.DataFrame  
        The RF predictions dataframe from load_rf_model_predictions()
    participant_id : int
        Which participant to extract (default 9)
        
    Returns:
    --------
    merged_df : pandas.DataFrame
        Combined dataframe with RF predictions added
    """
    # Extract participant 9 columns
    gt_col = f'Participant_{participant_id}_GroundTruth'
    rf_col = f'Participant_{participant_id}_RF_Prediction'
    
    if gt_col not in rf_df.columns or rf_col not in rf_df.columns:
        raise ValueError(f"Participant {participant_id} not found in RF dataframe")
    
    # Create a copy of meta_df
    merged_df = meta_df.copy()
    
    # Add RF prediction column
    # Ensure alignment by matching on length
    if len(rf_df) != len(meta_df):
        print(f"Warning: Length mismatch - meta_df: {len(meta_df)}, rf_df: {len(rf_df)}")
        min_len = min(len(meta_df), len(rf_df))
        merged_df = merged_df.iloc[:min_len].copy()
        merged_df['RF_VO2_per_kg_predicted'] = rf_df[rf_col].iloc[:min_len].values
    else:
        merged_df['RF_VO2_per_kg_predicted'] = rf_df[rf_col].values
    
    print(f"\nMerged RF predictions for Participant {participant_id}")
    print(f"Final shape: {merged_df.shape}")
    print(f"Columns: {merged_df.columns.tolist()}")
    
    return merged_df


def load_model_predictions(file_path, model_names=None, skip_rows=0):
    """
    Load model predictions from the comparison CSV file.
    
    Model Categories:
    - Decision-tree based ML: XGBoost
    - Linear Regression: OLS, RIDGE, Lasso, ElasticNet
    - Temporal: TCN, PATCHTST, LSTM (starts from row 122)
    
    Parameters:
    -----------
    file_path : str
        Path to the VO2_Predicted_vs_actual.csv file
    model_names : list, optional
        List of model column names to extract. If None, extracts all available.
    skip_rows : int
        Number of rows to skip (122 for temporal models)
        
    Returns:
    --------
    df : pandas.DataFrame
        DataFrame with ground truth and selected model predictions
    """
    # Read the CSV - if skip_rows > 0, we need to handle header correctly
    if skip_rows > 0:
        # Read the full file first to get column names
        df_full = pd.read_csv(file_path)
        # Then slice to skip the first skip_rows data rows (keeping header)
        df = df_full.iloc[skip_rows:].reset_index(drop=True)
    else:
        # Read normally
        df = pd.read_csv(file_path)
    
    # Define model categories
    model_categories = {
        'decision_tree_ml': ['XGBoost_VO2_per_kg_predicted'],
        'linear_regression': [
            'OLS_VO2_per_kg_predicted',
            'RIDGE_VO2_per_kg_predicted', 
            'Lasso_VO2_per_kg_predicted',
            'ElasticNet_VO2_per_kg_predicted'
        ],
        'temporal': [
            'TCN_per_kg_predicted',
            'PATCHTST_per_kg_predicted',
            'LSTM_per_kg_predicted'
        ]
    }
    
    # If no specific models requested, use all available
    if model_names is None:
        # Check which columns exist
        available_cols = ['VO2_per_kg_true']
        for category in model_categories.values():
            for col in category:
                if col in df.columns:
                    available_cols.append(col)
        model_names = available_cols
    else:
        # Ensure ground truth is included
        if 'VO2_per_kg_true' not in model_names:
            model_names = ['VO2_per_kg_true'] + model_names
    
    # Extract the requested columns
    result_df = df[model_names].copy()
    
    # Add model category labels as metadata
    result_df.attrs['model_categories'] = model_categories
    
    return result_df


def get_model_category(model_name):
    """
    Get the category of a model based on its name.
    
    Parameters:
    -----------
    model_name : str
        Name of the model column
        
    Returns:
    --------
    category : str
        Category name: 'Decision-Tree ML', 'Linear Regression', 'Temporal', or 'Unknown'
    """
    if any(x in model_name for x in ['XGBoost', 'RF']):
        return 'Decision-Tree ML'
    elif any(x in model_name for x in ['OLS', 'RIDGE', 'Lasso', 'ElasticNet']):
        return 'Linear Regression'
    elif any(x in model_name for x in ['TCN', 'PATCHTST', 'LSTM']):
        return 'Temporal'
    else:
        return 'Unknown'


def load_specific_model(file_path, model_column, skip_rows=0):
    """
    Load a specific model's predictions with category label.
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file
    model_column : str
        Name of the model column to load
    skip_rows : int
        Number of rows to skip (use 122 for temporal models)
        
    Returns:
    --------
    df : pandas.DataFrame
        DataFrame with ground truth and the specified model's predictions
    """
    # Read the CSV - if skip_rows > 0, handle header correctly
    if skip_rows > 0:
        # Read the full file first to get column names
        df_full = pd.read_csv(file_path)
        # Then slice to skip the first skip_rows data rows (keeping header)
        df = df_full.iloc[skip_rows:].reset_index(drop=True)
    else:
        # Read normally
        df = pd.read_csv(file_path)
    
    # Get model category
    category = get_model_category(model_column)
    
    result_df = df[['VO2_per_kg_true', model_column]].copy()
    result_df.attrs['model_category'] = category
    result_df.attrs['model_name'] = model_column
    
    return result_df


def plot_time_series_comparison(df, save_path=None, title="VO2 Prediction Comparison"):
    """
    Plot time series comparison with separate subplots for each model category.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with 'VO2_per_kg_true' and model prediction columns
    save_path : str, optional
        Path to save the plot
    title : str
        Plot title
    """
    # Print data info for debugging
    print(f"\nPlotting data info:")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    print(f"  First 5 rows of VO2_per_kg_true:")
    print(f"  {df['VO2_per_kg_true'].head().tolist()}")
    print(f"  Data types:")
    print(df.dtypes)
    
    # Convert all prediction columns to numeric, coercing errors to NaN
    for col in df.columns:
        if col != 'VO2_per_kg_true':
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Also ensure ground truth is numeric
    df['VO2_per_kg_true'] = pd.to_numeric(df['VO2_per_kg_true'], errors='coerce')
    
    # Drop any rows with NaN values
    initial_rows = len(df)
    df = df.dropna()
    if len(df) < initial_rows:
        print(f"  Warning: Dropped {initial_rows - len(df)} rows with non-numeric values")
    
    print(f"  Final data shape after cleaning: {df.shape}")
    print(f"  VO2 range: {df['VO2_per_kg_true'].min():.2f} to {df['VO2_per_kg_true'].max():.2f}")
    
    # Categorize models
    tree_models = []
    linear_models = []
    temporal_models = []
    
    for col in df.columns:
        if col != 'VO2_per_kg_true':
            category = get_model_category(col)
            if category == 'Decision-Tree ML':
                tree_models.append(col)
            elif category == 'Linear Regression':
                linear_models.append(col)
            elif category == 'Temporal':
                temporal_models.append(col)
    
    # Create figure with 3 subplots (vertical stack)
    fig, axes = plt.subplots(3, 1, figsize=(18, 14), sharex=True)
    
    # Create x-axis values (time/sample index)
    x_values = np.arange(len(df))
    ground_truth = df['VO2_per_kg_true'].values
    
    # Define color palettes
    linear_colors = ['#FFD700', '#FFA500', '#FF8C00', '#FF6347']  # Yellow to orange
    temporal_colors = ['#9400D3', '#FF1493', '#DDA0DD']  # Dark Violet, Deep Pink, Plum (high contrast purple family)
    tree_colors = ['#32CD32', "#0A929C"]  # Green
    
    # === SUBPLOT 1: Linear Regression Models (TOP) ===
    ax1 = axes[0]
    ax1.plot(x_values, ground_truth, label='Ground Truth', 
             color='black', linewidth=1.5, linestyle='-', alpha=1.0, zorder=10)
    
    for idx, col in enumerate(linear_models):
        clean_name = col.replace('_VO2_per_kg_predicted', '').replace('_per_kg_predicted', '')
        ax1.plot(x_values, df[col].values, label=clean_name,
                linewidth=1.5, linestyle='-', alpha=0.8, 
                color=linear_colors[idx % len(linear_colors)], zorder=5)
    
    ax1.set_title('Linear Regression Models', fontsize=13, fontweight='bold', pad=10)
    ax1.legend(loc='upper left', fontsize=10, framealpha=0.95)
    ax1.grid(True, alpha=0.1, linestyle='--')
    
    # === SUBPLOT 2: Decision-Tree Models (MIDDLE) ===
    ax2 = axes[1]
    ax2.plot(x_values, ground_truth, label='Ground Truth', 
             color='black', linewidth=1.5, linestyle='-', alpha=1.0, zorder=10)
    
    for idx, col in enumerate(tree_models):
        clean_name = col.replace('_VO2_per_kg_predicted', '').replace('_per_kg_predicted', '')
        ax2.plot(x_values, df[col].values, label=clean_name,
                linewidth=1.5, linestyle='-', alpha=0.8, 
                color=tree_colors[idx % len(tree_colors)], zorder=5)
    
    ax2.set_ylabel('VO₂/kg (ml/kg/min)', fontsize=12, fontweight='bold')
    ax2.set_title('Decision-Tree Models', fontsize=13, fontweight='bold', pad=10)
    ax2.legend(loc='upper left', fontsize=10, framealpha=0.95)
    ax2.grid(True, alpha=0.1, linestyle='--')
    
    # === SUBPLOT 3: Temporal Models (BOTTOM) ===
    ax3 = axes[2]
    ax3.plot(x_values, ground_truth, label='Ground Truth', 
             color='black', linewidth=1.5, linestyle='-', alpha=1.0, zorder=10)
    
    for idx, col in enumerate(temporal_models):
        clean_name = col.replace('_VO2_per_kg_predicted', '').replace('_per_kg_predicted', '')
        ax3.plot(x_values, df[col].values, label=clean_name,
                linewidth=1.5, linestyle='-', alpha=0.8, 
                color=temporal_colors[idx % len(temporal_colors)], zorder=5)
    
    ax3.set_xlabel('Time', fontsize=12, fontweight='bold')
    # ax3.set_ylabel('VO₂/kg (ml/kg/min)', fontsize=12, fontweight='bold')
    ax3.set_title('Temporal Models', fontsize=13, fontweight='bold', pad=10)
    ax3.legend(loc='upper left', fontsize=10, framealpha=0.95)
    ax3.grid(True, alpha=0.1, linestyle='--')
    
    # Overall title
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Time series plot saved to: {save_path}")
    
    plt.show()
    return fig


def plot_scatter_comparison(df, save_path=None, title="True vs Predicted VO2"):
    """
    Create scatter plots comparing true vs predicted values for each model.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with 'VO2_per_kg_true' and model prediction columns
    save_path : str, optional
        Path to save the plot
    title : str
        Plot title
    """
    model_cols = [col for col in df.columns if col != 'VO2_per_kg_true']
    n_models = len(model_cols)
    
    # Calculate grid dimensions
    n_cols = 3
    n_rows = int(np.ceil(n_models / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    # Define colors for different model categories
    category_colors = {
        'Decision-Tree ML': 'tab:blue',
        'Linear Regression': 'tab:orange',
        'Temporal': 'tab:green'
    }
    
    for idx, col in enumerate(model_cols):
        row = idx // n_cols
        col_idx = idx % n_cols
        ax = axes[row, col_idx]
        
        # Get data
        y_true = df['VO2_per_kg_true'].values
        y_pred = df[col].values
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        r = np.corrcoef(y_true, y_pred)[0, 1]
        
        # Get model info
        category = get_model_category(col)
        color = category_colors.get(category, 'gray')
        clean_name = col.replace('_VO2_per_kg_predicted', '').replace('_per_kg_predicted', '')
        
        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.5, s=20, color=color, edgecolors='black', linewidth=0.5)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        ax.set_xlabel('True VO₂ (ml/kg/min)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Predicted VO₂ (ml/kg/min)', fontsize=11, fontweight='bold')
        ax.set_title(f'{clean_name}\n({category})', fontsize=12, fontweight='bold')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')
        
        # Add metrics text box
        textstr = f'RMSE: {rmse:.3f}\nR²: {r2:.4f}\nR: {r:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=props)
    
    # Hide empty subplots
    for idx in range(n_models, n_rows * n_cols):
        row = idx // n_cols
        col_idx = idx % n_cols
        axes[row, col_idx].axis('off')
    
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Scatter plot saved to: {save_path}")
    
    plt.show()
    return fig


def plot_model_performance_comparison(df, save_path=None):
    """
    Create bar plots comparing model performance metrics.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with 'VO2_per_kg_true' and model prediction columns
    save_path : str, optional
        Path to save the plot
    """
    model_cols = [col for col in df.columns if col != 'VO2_per_kg_true']
    
    # Calculate metrics for each model
    metrics = []
    for col in model_cols:
        y_true = df['VO2_per_kg_true'].values
        y_pred = df[col].values
        
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        r = np.corrcoef(y_true, y_pred)[0, 1]
        
        category = get_model_category(col)
        clean_name = col.replace('_VO2_per_kg_predicted', '').replace('_per_kg_predicted', '')
        
        metrics.append({
            'Model': clean_name,
            'Category': category,
            'RMSE': rmse,
            'R²': r2,
            'R': r
        })
    
    metrics_df = pd.DataFrame(metrics)
    
    # Create subplots for each metric
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Define colors for categories
    category_colors = {
        'Decision-Tree ML': 'tab:blue',
        'Linear Regression': 'tab:orange',
        'Temporal': 'tab:green'
    }
    colors = [category_colors.get(cat, 'gray') for cat in metrics_df['Category']]
    
    # Plot 1: RMSE
    ax1 = axes[0]
    bars1 = ax1.bar(range(len(metrics_df)), metrics_df['RMSE'], color=colors, edgecolor='black', linewidth=1.2)
    ax1.set_xlabel('Models', fontsize=12, fontweight='bold')
    ax1.set_ylabel('RMSE (ml/kg/min)', fontsize=12, fontweight='bold')
    ax1.set_title('Root Mean Square Error', fontsize=13, fontweight='bold')
    ax1.set_xticks(range(len(metrics_df)))
    ax1.set_xticklabels(metrics_df['Model'], rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Plot 2: R²
    ax2 = axes[1]
    bars2 = ax2.bar(range(len(metrics_df)), metrics_df['R²'], color=colors, edgecolor='black', linewidth=1.2)
    ax2.set_xlabel('Models', fontsize=12, fontweight='bold')
    ax2.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax2.set_title('R² Score (Coefficient of Determination)', fontsize=13, fontweight='bold')
    ax2.set_xticks(range(len(metrics_df)))
    ax2.set_xticklabels(metrics_df['Model'], rotation=45, ha='right')
    ax2.set_ylim([0, 1])
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Plot 3: Pearson R
    ax3 = axes[2]
    bars3 = ax3.bar(range(len(metrics_df)), metrics_df['R'], color=colors, edgecolor='black', linewidth=1.2)
    ax3.set_xlabel('Models', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Pearson R', fontsize=12, fontweight='bold')
    ax3.set_title('Pearson Correlation Coefficient', fontsize=13, fontweight='bold')
    ax3.set_xticks(range(len(metrics_df)))
    ax3.set_xticklabels(metrics_df['Model'], rotation=45, ha='right')
    ax3.set_ylim([0, 1])
    ax3.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars3):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Add legend for categories
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=category_colors[cat], edgecolor='black', label=cat) 
                      for cat in category_colors.keys() if cat in metrics_df['Category'].values]
    fig.legend(handles=legend_elements, loc='upper center', ncol=3, fontsize=11, 
              bbox_to_anchor=(0.5, 1.02), frameon=True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"Performance comparison plot saved to: {save_path}")
    
    plt.show()
    return fig, metrics_df


if __name__ == "__main__":
    # Example usage
    file_path = "Other_model_result/VO2_Predicted_vs_actual.csv"
    rf_file_path = "Other_model_result/Optimizaed_RF.csv"
    
    print("="*70)
    print("PLOTTING: All Models Time Series (Starting from row 122)")
    print("="*70)
    
    if os.path.exists(file_path):
        # Load ALL models starting from row 122
        all_models = [
            'VO2_per_kg_true',
            'XGBoost_VO2_per_kg_predicted',      # Decision-Tree (Green)
            'OLS_VO2_per_kg_predicted',          # Linear Regression (Yellow)
            'RIDGE_VO2_per_kg_predicted',        # Linear Regression (Yellow)
            'Lasso_VO2_per_kg_predicted',        # Linear Regression (Yellow)
            'ElasticNet_VO2_per_kg_predicted',   # Linear Regression (Yellow)
            'TCN_per_kg_predicted',              # Temporal (Purple)
            'PATCHTST_per_kg_predicted',         # Temporal (Purple)
            'LSTM_per_kg_predicted'              # Temporal (Purple)
        ]
        
        print("\nLoading all models starting from row 122...")
        df_all = load_model_predictions(file_path, model_names=all_models, skip_rows=122)
        
        print(f"Data shape: {df_all.shape}")
        print(f"Loaded {len(df_all)} samples")
        
        # Load RF predictions if file exists
        if os.path.exists(rf_file_path):
            print("\n" + "="*70)
            print("Loading RF model predictions...")
            print("="*70)
            try:
                rf_df = load_rf_model_predictions(rf_file_path, skip_rows=122)
                
                # Merge RF predictions for participant 9
                df_all = merge_rf_with_meta_df(df_all, rf_df, participant_id=9)
                
            except Exception as e:
                print(f"Error loading RF predictions: {e}")
                print("Continuing without RF model...")
        
        # Show model categories
        print("\nModel Categories:")
        print("  Decision-Tree ML (Green):")
        for col in df_all.columns:
            if col != 'VO2_per_kg_true' and get_model_category(col) == 'Decision-Tree ML':
                print(f"    - {col}")
        
        print("  Linear Regression (Yellow/Orange):")
        for col in df_all.columns:
            if col != 'VO2_per_kg_true' and get_model_category(col) == 'Linear Regression':
                print(f"    - {col}")
        
        print("  Temporal (Purple):")
        for col in df_all.columns:
            if col != 'VO2_per_kg_true' and get_model_category(col) == 'Temporal':
                print(f"    - {col}")
        
        # Create the time series plot
        print("\nCreating time series comparison plot...")
        plot_time_series_comparison(df_all,
                                   save_path="all_models_timeseries_from_row122.png",
                                   title="VO2 GroundTruth vs Prediction Time Series ")
        
        print("\n" + "="*70)
        print("Plot generated successfully!")
        print("Saved as: all_models_timeseries_from_row122.png")
        print("="*70)
    else:
        print(f"Error: File not found - {file_path}")   