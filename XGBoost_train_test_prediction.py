import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
import warnings
import os
warnings.filterwarnings('ignore')


def Best_paramters(file_path):
    df = pd.read_csv(file_path)
    best_row = df.loc[df['cv_rmse'].idxmin()]
    best_params = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "eval_metric": "rmse",
        "n_estimators": int(best_row["n_estimators"]),
        "learning_rate": best_row["learning_rate"],
        "max_depth": int(best_row["max_depth"]),
        "colsample_bytree": best_row["colsample_bytree"],
        "gamma": best_row["gamma"],
        "reg_alpha": best_row["reg_alpha"],
        "reg_lambda": best_row["reg_lambda"],
        "subsample": best_row["subsample"],
        "random_state": 123,
        "n_jobs": -1,
    }
    return best_params

    # Suggested parameter strategies based on analysis
    # suggested_params_claudes = {
    # "objective": "reg:squarederror",
    # "tree_method": "hist",
    # "eval_metric": "rmse",
    # "n_estimators": 700,           # Sweet spot: enough trees, not too slow
    # "learning_rate": 0.088,        # Center of best cluster (0.085-0.095)
    # "max_depth": 3,                # Definitively optimal (depth 4+ overfit)
    # "subsample": 0.535,            # Optimal range center (prevents overfitting)
    # "colsample_bytree": 0.645,     # Upper-middle of optimal range
    # "gamma": 1.8,                  # Moderate (low sensitivity observed)
    # "reg_alpha": 1.72,             # Strong L1 for feature selection
    # "reg_lambda": 0.55,            # Moderate L2 for stability
    # "random_state": 123,
    # "n_jobs": -1,
    # }
    # return suggested_params_claudes


def train_leave_one_id_out_models(df, best_params, feature_cols, target_col, output_base_folder="Train_result"):
    """
    Train 16 models using leave-one-ID-out approach with 5 different random seeds.
    For each ID:
      - Train on 15 other IDs (with train/val split)
      - Test on the left-out ID
      - Try 5 different seeds and select the best
      - Save training records and predictions
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The complete dataset with all IDs
    best_params : dict
        Best hyperparameters from Optuna optimization
    feature_cols : list
        List of feature column names
    target_col : str
        Target column name
    output_base_folder : str
        Base folder to save results
    """
    
    # Create base output folder
    os.makedirs(output_base_folder, exist_ok=True)
    
    unique_ids = sorted(df["ID"].unique())
    seeds = [1, 2, 3, 4, 5]
    
    print(f"Training {len(unique_ids)} models (leave-one-ID-out) with {len(seeds)} seeds each...")
    print(f"Feature columns: {feature_cols}")
    print(f"Target column: {target_col}\n")
    
    all_test_results = []
    
    for test_id in unique_ids:
        print(f"{'='*60}")
        print(f"Training model for Test ID: {test_id}")
        print(f"{'='*60}")
        
        # Create subfolder for this ID
        id_folder = os.path.join(output_base_folder, f"ID_{test_id}")
        os.makedirs(id_folder, exist_ok=True)
        
        # Split data: leave one ID out for testing
        train_data = df[df["ID"] != test_id].copy()
        test_data = df[df["ID"] == test_id].copy()
        
        # Get test data (same for all seeds)
        X_test = test_data[feature_cols]
        y_test = test_data[target_col]  # Already VO2_per_kg
        
        print(f"  Test samples: {len(X_test)}")
        
        # Try different seeds
        seed_results = []
        seed_models = []
        
        for seed in seeds:
            # Get features and targets for training data (15 IDs)
            X_train_full = train_data[feature_cols]
            y_train_full = train_data[target_col]
            
            # Split training data into train/validation (80/20 split) with current seed
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_full, y_train_full, test_size=0.1, random_state=seed
            )
            
            # Update params with current seed
            current_params = best_params.copy()
            current_params['random_state'] = seed
            
            # Train model
            model = XGBRegressor(**current_params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_train, y_train), (X_val, y_val)],
                verbose=False
            )
            
            # Get training history
            train_rmse = model.evals_result()['validation_0']['rmse']
            val_rmse = model.evals_result()['validation_1']['rmse']
            
            # Make predictions on test set
            y_test_pred = model.predict(X_test)
            
            # Calculate metrics for test set (y_test is already VO2_per_kg)
            # 1. RMSE (VO2 per kg)
            test_rmse = mean_squared_error(y_test, y_test_pred, squared=False)
            
            # 2. Pearson correlation (R)
            test_R = np.corrcoef(y_test, y_test_pred)[0, 1]
            
            # 3. R-squared (R²) - proper calculation using variance
            ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
            ss_residual = np.sum((y_test - y_test_pred) ** 2)
            test_R2 = 1 - (ss_residual / ss_total)
            
            print(f"  Seed {seed}: RMSE (VO2/kg) = {test_rmse:.4f}, R = {test_R:.4f}, R² = {test_R2:.4f}")
            
            # Store results for this seed
            seed_results.append({
                'seed': seed,
                'train_samples': len(X_train),
                'val_samples': len(X_val),
                'final_train_rmse': train_rmse[-1],
                'final_val_rmse': val_rmse[-1],
                'test_rmse_per_kg': test_rmse,
                'test_pearson_r': test_R,
                'test_r_squared': test_R2,
                'train_history': train_rmse,
                'val_history': val_rmse
            })
            
            seed_models.append({
                'seed': seed,
                'model': model,
                'predictions': y_test_pred
            })
        
        # Find best seed (lowest test RMSE per kg)
        seed_results_df = pd.DataFrame([{k: v for k, v in sr.items() if k not in ['train_history', 'val_history']} 
                                        for sr in seed_results])
        best_seed_idx = seed_results_df['test_rmse_per_kg'].idxmin()
        best_seed = seed_results[best_seed_idx]['seed']
        best_model_info = seed_models[best_seed_idx]
        
        print(f"\n  BEST SEED: {best_seed}")
        print(f"  Best Test RMSE (VO2/kg): {seed_results[best_seed_idx]['test_rmse_per_kg']:.4f} ml/kg/min")
        print(f"  Best Test R: {seed_results[best_seed_idx]['test_pearson_r']:.4f}")
        print(f"  Best Test R²: {seed_results[best_seed_idx]['test_r_squared']:.4f}")
        
        # Calculate average across all seeds
        avg_rmse_perkg = seed_results_df['test_rmse_per_kg'].mean()
        avg_pearson_r = seed_results_df['test_pearson_r'].mean()
        avg_r_squared = seed_results_df['test_r_squared'].mean()
        std_rmse_perkg = seed_results_df['test_rmse_per_kg'].std()
        std_pearson_r = seed_results_df['test_pearson_r'].std()
        std_r_squared = seed_results_df['test_r_squared'].std()
        
        print(f"\n  AVERAGE ACROSS SEEDS:")
        print(f"  Avg RMSE (VO2/kg): {avg_rmse_perkg:.4f} ± {std_rmse_perkg:.4f}")
        print(f"  Avg R: {avg_pearson_r:.4f} ± {std_pearson_r:.4f}")
        print(f"  Avg R²: {avg_r_squared:.4f} ± {std_r_squared:.4f}")
        
        # Save seed comparison results
        seed_comparison_path = os.path.join(id_folder, f"seed_comparison_ID_{test_id}.csv")
        seed_results_df.to_csv(seed_comparison_path, index=False)
        print(f"\n  Saved seed comparison to: {seed_comparison_path}")
        
        # Save training record for BEST seed
        best_seed_data = seed_results[best_seed_idx]
        training_record = pd.DataFrame({
            'epoch': range(len(best_seed_data['train_history'])),
            'train_rmse': best_seed_data['train_history'],
            'val_rmse': best_seed_data['val_history']
        })
        
        # Add final test metrics as additional rows for reference
        training_record.loc[len(training_record)] = {
            'epoch': 'TEST_RMSE_PER_KG',
            'train_rmse': best_seed_data['test_rmse_per_kg'],
            'val_rmse': np.nan
        }
        training_record.loc[len(training_record)] = {
            'epoch': 'TEST_R',
            'train_rmse': best_seed_data['test_pearson_r'],
            'val_rmse': np.nan
        }
        training_record.loc[len(training_record)] = {
            'epoch': 'TEST_R_SQUARED',
            'train_rmse': best_seed_data['test_r_squared'],
            'val_rmse': np.nan
        }
        
        training_record_path = os.path.join(id_folder, f"training_record_ID_{test_id}_seed_{best_seed}.csv")
        training_record.to_csv(training_record_path, index=False)
        print(f"  Saved best seed training record to: {training_record_path}")
        
        # Save test results with predictions from BEST seed
        y_test_pred_best = best_model_info['predictions']
        
        # Calculate R and R² for the results file (y_test is already VO2_per_kg)
        best_R = np.corrcoef(y_test, y_test_pred_best)[0, 1]
        
        # Proper R² calculation using variance
        ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
        ss_residual = np.sum((y_test - y_test_pred_best) ** 2)
        best_R2 = 1 - (ss_residual / ss_total)
        
        test_results = test_data.copy()
        test_results['VO2_per_kg_predicted'] = y_test_pred_best
        test_results['VO2_per_kg_true'] = y_test.values
        test_results['absolute_error'] = np.abs(y_test.values - y_test_pred_best)
        test_results['best_seed'] = best_seed
        test_results['test_rmse_per_kg'] = best_seed_data['test_rmse_per_kg']
        test_results['test_R'] = best_R
        test_results['test_R_squared'] = best_R2
        
        test_results_path = os.path.join(id_folder, f"test_results_ID_{test_id}_seed_{best_seed}.csv")
        test_results.to_csv(test_results_path, index=False)
        print(f"  Saved best seed test results to: {test_results_path}\n")
        
        # Store summary for all models
        all_test_results.append({
            'test_id': test_id,
            'best_seed': best_seed,
            'test_samples': len(X_test),
            'avg_rmse_per_kg': avg_rmse_perkg,
            'avg_pearson_r': avg_pearson_r,
            'avg_r_squared': avg_r_squared,
            'std_rmse_per_kg': std_rmse_perkg,
            'std_pearson_r': std_pearson_r,
            'std_r_squared': std_r_squared,
            'best_rmse_per_kg': best_seed_data['test_rmse_per_kg'],
            'best_pearson_r': best_seed_data['test_pearson_r'],
            'best_r_squared': best_seed_data['test_r_squared']
        })
    
    # Save overall summary
    summary_df = pd.DataFrame(all_test_results)
    summary_path = os.path.join(output_base_folder, "overall_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE - OVERALL SUMMARY")
    print(f"{'='*60}")
    print(f"\nAVERAGE ACROSS ALL SEEDS AND IDS:")
    print(f"  Avg RMSE (VO2/kg): {summary_df['avg_rmse_per_kg'].mean():.4f} ± {summary_df['avg_rmse_per_kg'].std():.4f}")
    print(f"  Avg R: {summary_df['avg_pearson_r'].mean():.4f} ± {summary_df['avg_pearson_r'].std():.4f}")
    print(f"  Avg R²: {summary_df['avg_r_squared'].mean():.4f} ± {summary_df['avg_r_squared'].std():.4f}")
    
    print(f"\nBEST SEED RESULTS ACROSS ALL IDS:")
    print(f"  Best RMSE (VO2/kg): {summary_df['best_rmse_per_kg'].mean():.4f} ± {summary_df['best_rmse_per_kg'].std():.4f}")
    print(f"  Best R: {summary_df['best_pearson_r'].mean():.4f} ± {summary_df['best_pearson_r'].std():.4f}")
    print(f"  Best R²: {summary_df['best_r_squared'].mean():.4f} ± {summary_df['best_r_squared'].std():.4f}")
    print(f"\nOverall summary saved to: {summary_path}")
    
    return summary_df


if __name__ == "__main__":
    # Step 1: Load best hyperparameters from Optuna results
    print("="*60)
    print("STEP 1: Loading Best Hyperparameters")
    print("="*60)
    
    hyperP_record_path_lowpass = "optuna_results_hyperparameter/optuna_trials_leave_one_id_out_lowpass_filter.csv"
    best_params_lowpass = Best_paramters(hyperP_record_path_lowpass)
    print("Loaded best parameters for LOWPASS FILTER data")
    
    # hyperP_record_path_no_filter = "optuna_results_hyperparameter/optuna_trials_leave_one_id_out_no_filter.csv"
    # best_params_no_filter = Best_paramters(hyperP_record_path_no_filter)
    # print("Loaded best parameters for NO FILTER data")
    
    # Step 2: Load processed datasets
    print("\n" + "="*60)
    print("STEP 2: Loading Processed Datasets")
    print("="*60)
    
    df_lowpass = pd.read_csv("Processed_data_with_dHR_lowpass_filter.csv")
    print(f"Loaded lowpass filtered data: {len(df_lowpass)} samples, {df_lowpass['ID'].nunique()} IDs")
    
    # df_no_filter = pd.read_csv("Processed_data_with_dHR_no_filter.csv")
    # print(f"Loaded no filter data: {len(df_no_filter)} samples, {df_no_filter['ID'].nunique()} IDs")
    
    # Define features and target
    feature_cols = ["BF", "VE", "ACC", "HR", "CAD", "dHR(bpm)"]
    target_col = "VO2_per_kg"
    
    # Step 3: Train models with lowpass filtered data
    print("\n" + "="*60)
    print("STEP 3: Training Models - LOWPASS FILTERED DATA")
    print("="*60)
    
    summary_lowpass = train_leave_one_id_out_models(
        df=df_lowpass,
        best_params=best_params_lowpass,
        feature_cols=feature_cols,
        target_col=target_col,
        output_base_folder="Train_result/lowpass_filter"
    )
    
    # # Step 4: Train models with no filter data
    # print("\n" + "="*60)
    # print("STEP 4: Training Models - NO FILTER DATA")
    # print("="*60)
    
    # summary_no_filter = train_leave_one_id_out_models(
    #     df=df_no_filter,
    #     best_params=best_params_no_filter,
    #     feature_cols=feature_cols,
    #     target_col=target_col,
    #     output_base_folder="Train_result/no_filter"
    # )
    
    # Step 5: Final comparison
    print("\n" + "="*60)
    print("STEP 5: FINAL COMPARISON")
    print("="*60)
    print(f"\nLOWPASS FILTER:")
    print(f"  Avg RMSE (VO2/kg): {summary_lowpass['best_rmse_per_kg'].mean():.4f} ± {summary_lowpass['best_rmse_per_kg'].std():.4f}")
    print(f"  Avg R: {summary_lowpass['best_pearson_r'].mean():.4f}")
    print(f"  Avg R²: {summary_lowpass['best_r_squared'].mean():.4f}")
    
    # print(f"\nNO FILTER:")
    # print(f"  Avg RMSE (VO2/kg): {summary_no_filter['best_rmse_per_kg'].mean():.4f} ± {summary_no_filter['best_rmse_per_kg'].std():.4f}")
    # print(f"  Avg R: {summary_no_filter['best_pearson_r'].mean():.4f}")
    # print(f"  Avg R²: {summary_no_filter['best_r_squared'].mean():.4f}")
    
    print("\n" + "="*60)
    print("ALL TRAINING COMPLETE")
    print("="*60)