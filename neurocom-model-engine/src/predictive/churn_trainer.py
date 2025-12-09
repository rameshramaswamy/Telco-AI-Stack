import xgboost as xgb
import pandas as pd
import mlflow
import os
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score
from src.utils.logger import get_logger
from src.utils.config_loader import load_config

logger = get_logger("ChurnPipeline")

class ModelGatekeeper:
    """
    Safety mechanism: Ensures we never replace a Production model (Champion)
    with a worse performing new model (Challenger).
    """
    def __init__(self, registry_path):
        self.registry_path = registry_path

    def evaluate_challenger(self, challenger_model, X_test, y_test) -> bool:
        """
        Returns True if Challenger is better than Champion (or if no Champion exists).
        """
        # 1. Evaluate Challenger
        try:
            challenger_preds = challenger_model.predict_proba(X_test)[:, 1]
            challenger_auc = roc_auc_score(y_test, challenger_preds)
            logger.info(f"⚔️ Challenger AUC: {challenger_auc:.4f}")
        except Exception as e:
            logger.error(f"Failed to evaluate challenger: {e}")
            return False

        # 2. Load Champion (if exists)
        if not os.path.exists(self.registry_path):
            logger.info("🏆 No Champion found. Challenger promoted automatically.")
            return True

        try:
            champion_model = xgb.XGBClassifier()
            champion_model.load_model(self.registry_path)
            
            champ_preds = champion_model.predict_proba(X_test)[:, 1]
            champ_auc = roc_auc_score(y_test, champ_preds)
            logger.info(f"🛡️ Champion AUC: {champ_auc:.4f}")

            # 3. Compare (Require at least parity)
            if challenger_auc >= champ_auc:
                logger.info("✅ Challenger promoted! (Better or Equal Performance)")
                return True
            else:
                logger.warning("⛔ Challenger rejected. (Worse Performance)")
                return False

        except Exception as e:
            logger.warning(f"Error loading champion: {e}. Promoting challenger fallback.")
            return True

class ChurnModelFactory:
    def __init__(self):
        self.cfg = load_config()
        self.feature_store_path = self.cfg.pred.feature_store_path
        # Ensure registry directory exists
        os.makedirs(os.path.dirname(self.cfg.pred.churn_model_path), exist_ok=True)

    def load_data(self):
        """
        Simulates fetching Features from the Phase 1 Feature Store (Feast).
        """
        logger.info("Fetching Features from Feature Store...")
        # Mock Data reflecting Phase 1 Schema with some patterns for the model to learn
        data = {
            "avg_data_usage_30d": [5000, 100, 200, 8000, 50, 6000, 20, 100, 4500, 30],
            "tenure_days": [365, 30, 700, 1000, 15, 200, 5, 400, 300, 10],
            "num_complaints": [0, 5, 0, 1, 3, 0, 4, 1, 0, 6],
            "competitor_signal": [0, 1, 0, 0, 1, 0, 1, 0, 0, 1],
            "is_churned": [0, 1, 0, 0, 1, 0, 1, 0, 0, 1]
        }
        # Duplicate to create enough data for Cross Validation to work
        df = pd.DataFrame(data)
        return pd.concat([df] * 50, ignore_index=True)

    def train_and_tune(self):
        """
        Main Pipeline: Load -> Split -> GridSearch (GPU) -> Gatekeeper -> Save
        """
        mlflow.set_tracking_uri(self.cfg.train.mlflow_tracking_uri)
        mlflow.set_experiment("neurocom_churn_prediction")

        with mlflow.start_run() as run:
            logger.info(f"Starting MLflow Run ID: {run.info.run_id}")
            
            # 1. Data Prep
            df = self.load_data()
            X = df.drop("is_churned", axis=1)
            y = df["is_churned"]

            # Create Holdout set for Gatekeeper (20%)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

            # 2. Define Hyperparameter Grid
            param_grid = {
                'max_depth': [3, 5, 6],
                'learning_rate': [0.01, 0.1, 0.2],
                'n_estimators': [50, 100, 200],
                'scale_pos_weight': [1, 5] # Imbalance handling
            }

            logger.info("Starting GPU-Accelerated Grid Search...")
            
            # --- OPTIMIZATION: GPU Acceleration ---
            # 'gpu_hist' builds histograms on GPU. 
            # 'gpu_predictor' accelerates inference.
            xgb_model = xgb.XGBClassifier(
                objective='binary:logistic',
                eval_metric='auc',
                tree_method='gpu_hist', 
                predictor='gpu_predictor',
                use_label_encoder=False,
                n_jobs=-1 
            )

            # 3. Stratified CV to handle imbalance
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            
            grid = GridSearchCV(
                estimator=xgb_model,
                param_grid=param_grid,
                scoring='roc_auc',
                cv=cv,
                verbose=1
            )
            
            # Fit on Training Data
            try:
                grid.fit(X_train, y_train)
            except xgb.core.XGBoostError as e:
                logger.warning("GPU not detected or configured correctly. Fallback to CPU.")
                xgb_model.set_params(tree_method='hist', predictor='cpu_predictor')
                grid.estimator = xgb_model
                grid.fit(X_train, y_train)

            # 4. Log Best Run
            best_model = grid.best_estimator_
            best_params = grid.best_params_
            best_score = grid.best_score_

            logger.info(f"Best CV AUC: {best_score:.4f} with params: {best_params}")
            
            mlflow.log_params(best_params)
            mlflow.log_metric("cv_auc", best_score)

            # 5. Gatekeeper Check (The "Safety" Opt)
            logger.info("Evaluating Best Model against Champion...")
            gatekeeper = ModelGatekeeper(self.cfg.pred.churn_model_path)
            
            is_promoted = gatekeeper.evaluate_challenger(best_model, X_test, y_test)
            
            mlflow.log_param("promoted_to_production", is_promoted)

            if is_promoted:
                # 6. Save Artifacts
                # Save using MLflow's native XGBoost flavor
                mlflow.xgboost.log_model(best_model, "model")
                
                # Save local copy for latency-critical app usage (Phase 4 apps)
                best_model.save_model(self.cfg.pred.churn_model_path)
                logger.info(f"✅ Model successfully saved to {self.cfg.pred.churn_model_path}")
                return best_model
            else:
                logger.info("❌ Model was not promoted. Pipeline finished without update.")
                return None

if __name__ == "__main__":
    # Test run
    factory = ChurnModelFactory()
    factory.train_and_tune()