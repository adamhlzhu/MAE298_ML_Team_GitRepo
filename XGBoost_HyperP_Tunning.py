import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error
import optuna
from optuna.trial import TrialState
from xgboost import XGBRegressor
from scipy.signal import butter, filtfilt
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')


def low_pass_filter_per_ID(data, fs, fc, order):
    data = data.copy()

    # Design Butterworth low-pass filter
    wn = fc / (fs / 2.0)
    b, a = butter(N=order, Wn=wn, btype="low")

    cols_to_filter = ["VE", "ACC", "HR", "CAD", "dHR(bpm)", "BF"]

    # make sure these columns are float, so filtfilt outputs fit cleanly
    for col in cols_to_filter:
        if col in data.columns:
            data[col] = data[col].astype(float)

    for pid in data["ID"].unique():
        mask = data["ID"] == pid
        for col in cols_to_filter:
            if col not in data.columns:
                continue
            x = data.loc[mask, col].values
            if len(x) < 15:
                continue
            x_filt = filtfilt(b, a, x)
            # Ensure proper dtype assignment
            data.loc[mask, col] = x_filt.astype(np.float64)

    return data


def post_process_clean_df(file_path, lowpass_filter):
    # load data
    df = pd.read_csv(file_path)

    # calulate dHR and add as new feature
    delta_hr = df.groupby("ID")["HR"].diff().fillna(0)
    df["dHR(bpm)"] = delta_hr

    # calculate vo2 per kg and add as new feature
    df["VO2_per_kg"] = df["VO2"] / df["Weight"]
    df["VO2_per_kg"] = df["VO2_per_kg"].replace([np.inf, -np.inf], np.nan).fillna(0)

    # low-pass filter per ID
    if lowpass_filter == True:
        df = low_pass_filter_per_ID(df, fs=1.0, fc=0.01, order=4)
        df.to_csv("Processed_data_with_dHR_lowpass_filter.csv", index=False)
        print("Applied low-pass filter and saved to Processed_data_with_dHR_lowpass_filter.csv")
    elif lowpass_filter == False:
        df.to_csv("Processed_data_with_dHR_no_filter.csv", index=False)
        print("Saved processed data without filtering to Processed_data_with_dHR_no_filter.csv")

    return df


def plot_all_raw_data(df, save_path, figsize=(16, 10)):
    """
    Plot all raw data features in subplots, color-coded by ID.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset containing features and ID column
    save_path : str
        Path to save the plot (default: "raw_data_plots.png")
    figsize : tuple
        Figure size (width, height) in inches (default: (16, 10))
    """
    
    # Define columns to plot
    plot_cols = ["VE", "ACC", "HR", "CAD", "VO2", "dHR(bpm)", "BF", "Weight"]
    
    # Filter to only columns that exist in the dataframe
    plot_cols = [col for col in plot_cols if col in df.columns]
    
    # Get unique IDs and create color map
    unique_ids = sorted(df["ID"].unique())
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_ids)))
    id_color_map = dict(zip(unique_ids, colors))
    
    # Calculate subplot layout
    n_plots = len(plot_cols)
    n_cols = 3
    n_rows = int(np.ceil(n_plots / n_cols))
    
    # Create figure and subplots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_plots > 1 else [axes]
    
    # Plot each feature
    for idx, col in enumerate(plot_cols):
        ax = axes[idx]
        
        # Plot data for each ID
        for pid in unique_ids:
            pid_data = df[df["ID"] == pid].reset_index(drop=True)
            x_values = np.arange(len(pid_data))
            y_values = pid_data[col].values
            ax.plot(x_values, y_values, 
                   color=id_color_map[pid], alpha=0.6, linewidth=0.8,
                   label=f"ID {pid}")
        
        ax.set_title(f"{col}", fontsize=12, fontweight='bold')
        ax.set_xlabel("Sample Index", fontsize=10)
        ax.set_ylabel(col, fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Only show legend on first plot to avoid clutter
        if idx == 0:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', 
                     fontsize=8, ncol=1)
    
    # Hide unused subplots
    for idx in range(n_plots, len(axes)):
        axes[idx].axis('off')
    
    # Overall title
    fig.suptitle("Raw Data - All Features by ID", 
                fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    print(f"Plot saved to {save_path}")
    plt.show()
    
    return fig


def leave_one_id_out_cv_with_optuna(df, feature_cols, target_col, n_trials, lp_filter, save_results=True):
    """
    Perform leave-one-ID-out cross-validation with Optuna Bayesian optimization for XGBoost.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset containing features, target, and ID columns
    feature_cols : list
        List of feature column names
    target_col : str
        Name of the target column
    n_trials : int
        Number of Optuna trials to run (default: 100)
    save_results : bool
        Whether to save trial results to CSV (default: True)
    
    Returns:
    --------
    study : optuna.Study
        The completed Optuna study object
    best_model : XGBRegressor
        Model trained with best hyperparameters on full dataset
    """
    
    X = df[feature_cols]
    y = df[target_col]
    groups = df["ID"].values
    unique_ids = df["ID"].unique()
    
    print(f"Total samples: {len(df)}")
    print(f"Number of unique IDs: {len(unique_ids)}")
    print(f"Features: {feature_cols}")
    print(f"Target: {target_col}")
    print(f"\nStarting leave-one-ID-out CV with {n_trials} Optuna trials...\n")
    
    def objective(trial):
        """Optuna objective function with leave-one-ID-out CV"""
        
        # Hyperparameter search space
        params = {
            "objective": "reg:squarederror",
            "tree_method": "hist",  # Fast histogram-based method
            "eval_metric": "rmse",
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0),
            "early_stopping_rounds": 70,
            "random_state": 123,
            "n_jobs": -1,  # Use all CPU cores
        }
        
        rmses = []
        
        # Leave-one-ID-out cross-validation
        for left_out_id in unique_ids:
            # Split data: leave one ID out for validation
            train_mask = groups != left_out_id
            val_mask = groups == left_out_id
            
            X_train = X[train_mask]
            y_train = y[train_mask]
            X_val = X[val_mask]
            y_val = y[val_mask]
            
            # Skip if validation set is too small
            if len(X_val) < 5:
                continue
            
            # Train model
            model = XGBRegressor(**params)
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            
            # Predict and calculate RMSE
            preds = model.predict(X_val)
            rmse = mean_squared_error(y_val, preds, squared=False)
            rmses.append(rmse)
        
        # Return mean RMSE across all leave-one-out folds
        return float(np.mean(rmses))
    
    # Run Optuna optimization
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    print(f"\n{'='*60}")
    print("OPTIMIZATION COMPLETE")
    print(f"{'='*60}")
    print(f"Best CV RMSE: {study.best_value:.4f}")
    print(f"\nBest hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    # Train final model with best parameters on full dataset
    best_params = study.best_params.copy()
    
    # Remove early_stopping_rounds since we're training on full dataset without validation
    best_params.pop("early_stopping_rounds", None)
    
    best_params.update({
        "objective": "reg:squarederror",
        "tree_method": "hist",  # Fast histogram-based method
        "eval_metric": "rmse",
        "random_state": 123,
        "n_jobs": -1,  # Use all CPU cores
    })
    
    best_model = XGBRegressor(**best_params)
    best_model.fit(X, y, verbose=False)
    
    print(f"\nTrained final model on full dataset with best hyperparameters.")
    
    # Save trial results
    if save_results:
        import os
        
        records = []
        for t in study.trials:
            if t.state != TrialState.COMPLETE:
                continue
            rec = {"trial_number": t.number, "cv_rmse": t.value}
            rec.update(t.params)
            records.append(rec)
        
        trials_df = pd.DataFrame(records)
        trials_df = trials_df.sort_values("cv_rmse")
        
        # Create output folder if it doesn't exist
        folder = "optuna_results_hyperparameter"
        os.makedirs(folder, exist_ok=True)
        
        if lp_filter:
            output_file = os.path.join(folder, "optuna_trials_leave_one_id_out_lowpass_filter.csv")
        else:
            output_file = os.path.join(folder, "optuna_trials_leave_one_id_out_no_filter.csv")
        trials_df.to_csv(output_file, index=False)
        print(f"Saved {len(trials_df)} trial results to {output_file}")
    
    return study, best_model


if __name__ == "__main__":
    # Step 1: Preprocess and save filtered data
    file_path = "TB-File-01.csv"
    print("="*60)
    print("STEP 1: Data Preprocessing")
    print("="*60)
    df_lp_filter = post_process_clean_df(file_path, lowpass_filter=True)
    df_no_filter = post_process_clean_df(file_path, lowpass_filter=False)
    
    # # Step 1.5: Plot raw data
    # print("\n" + "="*60)
    # print("STEP 1.5: Plotting Raw Data")
    # print("="*60)
    # plot_all_raw_data(df_lp_filter, save_path="lp_data_all_features.png")
    # plot_all_raw_data(df_no_filter, save_path="no_filter_data_all_features.png")
    
    # Step 2: Run hyperparameter optimization with leave-one-ID-out CV
    print("\n" + "="*60)
    print("STEP 2: Hyperparameter Optimization")
    print("="*60)
    
    # Define features and target
    feature_cols = ["BF", "VE", "ACC", "HR", "CAD", "dHR(bpm)"]
    target_col = "VO2_per_kg"
    
    # Run optimization on filtered data
    study_filtered, best_model_filtered = leave_one_id_out_cv_with_optuna(
        df=df_lp_filter,
        feature_cols=feature_cols,
        target_col=target_col,
        n_trials=1000,
        lp_filter=True,
        save_results=True
    )

    # Run optimization on unfiltered data
    # study_unfiltered, best_model_unfiltered = leave_one_id_out_cv_with_optuna(
    #     df=df_no_filter,
    #     feature_cols=feature_cols,
    #     target_col=target_col,
    #     n_trials=200,
    #     lp_filter=False,
    #     save_results=True
    # )
    
    # # Step 3: Compare results
    # print("\n" + "="*60)
    # print("STEP 3: Comparison Summary")
    # print("="*60)
    # print(f"\nLowpass Filtered Data:")
    # print(f"  Best CV RMSE: {study_filtered.best_value:.4f}")
    # print(f"\nNo Filter Data:")
    # print(f"  Best CV RMSE: {study_unfiltered.best_value:.4f}")
    
    # if study_filtered.best_value < study_unfiltered.best_value:
    #     improvement = study_unfiltered.best_value - study_filtered.best_value
    #     print(f"\n✓ Lowpass filter performs BETTER by {improvement:.4f} RMSE")
    # else:
    #     improvement = study_filtered.best_value - study_unfiltered.best_value
    #     print(f"\n✓ No filter performs BETTER by {improvement:.4f} RMSE")
    
    # print("\n" + "="*60)
    # print("ALL STEPS COMPLETE")
    # print("="*60)
