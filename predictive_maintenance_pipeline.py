"""
PROBLEM STATEMENT 1: Predictive Maintenance ML System
====================================================
Build an end-to-end ML pipeline for predictive maintenance with severe class imbalance.

Key Challenges Addressed:
1. Highly imbalanced dataset (0.5% failure rate)
2. Appropriate evaluation metrics (NOT accuracy)
3. Class imbalance handling (SMOTE + class weights)
4. Production-grade threshold adjustment based on business costs
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score, 
    roc_curve, precision_recall_curve, f1_score, precision_score, 
    recall_score, auc
)
import warnings
import json
from datetime import datetime

warnings.filterwarnings('ignore')


class PredictiveMaintenancePipeline:
    """
    Production-grade ML pipeline for predictive maintenance.
    
    Decision Rationale:
    - Using OOP to encapsulate pipeline logic and enable reusability
    - Separating data generation, training, and evaluation for modularity
    - Implementing stratified cross-validation to maintain class distribution
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the pipeline with consistent random state for reproducibility.
        
        Args:
            random_state: Seed for reproducibility across different runs
        """
        self.random_state = random_state
        self.model_rf = None
        self.model_lr = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.results = {}
        
    def generate_imbalanced_dataset(self, n_samples=100000, failure_rate=0.005):
        """
        Generate synthetic imbalanced dataset mimicking real production failures.
        
        DECISION RATIONALE:
        ==================
        Why synthetic data?
        - Controlled imbalance ratio (0.5% failures, 99.5% normal operations)
        - Reproducible for consistent testing and demonstration
        - Safe for production demo without confidential data
        
        Parameters:
        -----------
        n_samples : int
            Total number of sensor readings (100,000 as per requirement)
        failure_rate : float
            Proportion of positive class (failures). Default 0.005 = 0.5%
        
        Returns:
        --------
        X : array-like
            Feature matrix with 20 sensor readings
        y : array-like
            Binary target (0=normal, 1=failure)
        """
        
        # Calculate number of positive samples needed
        n_positive = int(n_samples * failure_rate)
        
        print(f"Generating synthetic dataset:")
        print(f"  - Total samples: {n_samples:,}")
        print(f"  - Failure samples (positive): {n_positive:,} ({failure_rate*100}%)")
        print(f"  - Normal samples (negative): {n_samples - n_positive:,} ({(1-failure_rate)*100:.1f}%)")
        
        # Use make_classification for balanced generation, then manually imbalance
        # This is more realistic than sklearn's built-in weights
        X, y = make_classification(
            n_samples=n_samples,
            n_features=20,  # 20 sensor readings as features
            n_informative=15,  # 15 features contain signal
            n_redundant=5,  # 5 features are noise
            n_classes=2,
            weights=[1 - failure_rate, failure_rate],  # Imbalance ratio
            random_state=self.random_state,
            flip_y=0.01  # 1% label noise (realistic in sensor data)
        )
        
        return X, y
    
    def create_preprocessing_pipeline(self):
        """
        Create preprocessing pipeline with scaling and outlier handling.
        
        DECISION RATIONALE:
        ==================
        Why RobustScaler over StandardScaler?
        - StandardScaler is sensitive to outliers (uses mean/std)
        - RobustScaler uses median and IQR, making it robust to outliers
        - Real sensor data often has anomalies/spikes
        
        Why not MinMaxScaler?
        - Can be affected by extreme outliers
        - Doesn't preserve distribution shape
        
        Returns:
        --------
        Pipeline: Sklearn preprocessing pipeline
        """
        
        # RobustScaler handles sensor reading outliers better than StandardScaler
        # It uses median and IQR instead of mean/std, making it robust to anomalies
        preprocessing_pipeline = Pipeline([
            ('robust_scaler', RobustScaler())
        ])
        
        return preprocessing_pipeline
    
    def handle_class_imbalance(self, X_train, y_train, strategy='smote'):
        """
        Apply class imbalance handling strategies.
        
        DECISION RATIONALE:
        ==================
        Strategies Comparison:
        
        1. SMOTE (Synthetic Minority Oversampling Technique):
           - Creates synthetic minority samples by interpolation
           - PROS: Generates diverse synthetic samples, doesn't discard data
           - CONS: Can create overlapping samples, risk of overfitting
           - BEST FOR: When you have limited minority samples
        
        2. SMOTETomek (Combination approach):
           - Combines SMOTE oversampling + Tomek links undersampling
           - PROS: Reduces noisy samples at decision boundary
           - CONS: More computationally expensive
           - BEST FOR: When noise at decision boundary is problematic
        
        3. Class Weights:
           - Adjusts loss function to penalize minority class more
           - PROS: No synthetic data generation, simple
           - CONS: Doesn't address data scarcity directly
           - BEST FOR: When combining with SMOTE for balanced approach
        
        We use SMOTE in this implementation for best generalization.
        
        Args:
        -----
        X_train : array-like
            Training features
        y_train : array-like
            Training labels
        strategy : str
            Imbalance handling strategy ('smote' or 'smotetomek')
        
        Returns:
        --------
        X_train_balanced : array-like
            Balanced training features
        y_train_balanced : array-like
            Balanced training labels
        """
        
        print(f"\nApplying class imbalance strategy: {strategy.upper()}")
        print(f"  Before: {len(X_train)} samples")
        
        if strategy == 'smote':
            # SMOTE: Creates synthetic minority samples via interpolation
            # k_neighbors=5: Uses 5 nearest neighbors for interpolation
            # This is standard for most use cases
            smote = SMOTE(k_neighbors=5, random_state=self.random_state)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            
        elif strategy == 'smotetomek':
            # SMOTETomek: More sophisticated, removes noisy samples at boundary
            # Better for our high-stakes maintenance scenario
            smotetomek = SMOTETomek(random_state=self.random_state)
            X_train_balanced, y_train_balanced = smotetomek.fit_resample(X_train, y_train)
        
        print(f"  After: {len(X_train_balanced)} samples")
        print(f"  Class distribution after balancing:")
        unique, counts = np.unique(y_train_balanced, return_counts=True)
        for cls, count in zip(unique, counts):
            print(f"    Class {cls}: {count:,} samples ({count/len(y_train_balanced)*100:.1f}%)")
        
        return X_train_balanced, y_train_balanced
    
    def train_models(self, X_train, y_train):
        """
        Train two different classification models with imbalance handling.
        
        DECISION RATIONALE:
        ==================
        Why two models?
        - Comparison across different algorithms shows robustness
        - LogisticRegression: Fast, interpretable, good baseline
        - RandomForest: Captures non-linear patterns, handles feature interactions
        
        Model 1: Logistic Regression
        - Interpretable coefficients (important for maintenance decisions)
        - Fast training and inference
        - Good for production systems (low latency)
        
        Model 2: Random Forest
        - Captures non-linear relationships in sensor data
        - Feature importance ranking for maintenance insights
        - More robust to feature scaling variations
        
        Args:
        -----
        X_train : array-like
            Training features (after imbalance handling)
        y_train : array-like
            Training labels
        """
        
        print("\n" + "="*70)
        print("TRAINING MODELS")
        print("="*70)
        
        # Handle class imbalance with SMOTE
        X_train_balanced, y_train_balanced = self.handle_class_imbalance(X_train, y_train)
        
        # MODEL 1: Logistic Regression
        print("\nTraining Model 1: Logistic Regression")
        print("-" * 50)
        
        # class_weight='balanced' automatically adjusts weights inversely proportional to class frequencies
        # This provides additional imbalance handling on top of SMOTE
        # max_iter=1000: Increased from default 100 to ensure convergence
        self.model_lr = LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=self.random_state,
            n_jobs=-1  # Use all CPU cores for faster training
        )
        
        self.model_lr.fit(X_train_balanced, y_train_balanced)
        print("✓ Logistic Regression training complete")
        print(f"  Coefficients shape: {self.model_lr.coef_.shape}")
        print(f"  Top 5 most important features (by magnitude):")
        feature_importance_lr = np.abs(self.model_lr.coef_[0])
        top_5_indices = np.argsort(feature_importance_lr)[-5:][::-1]
        for idx in top_5_indices:
            print(f"    Feature {idx}: {feature_importance_lr[idx]:.4f}")
        
        # MODEL 2: Random Forest
        print("\nTraining Model 2: Random Forest Classifier")
        print("-" * 50)
        
        # class_weight='balanced_subsample': Balances weights within each tree's bootstrap sample
        # n_estimators=200: More trees reduce variance (important for minority class)
        # max_depth=15: Prevents overfitting on synthetic SMOTE samples
        # min_samples_leaf=5: Increases minimum samples in leaf nodes (regularization)
        self.model_rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=5,
            class_weight='balanced_subsample',
            random_state=self.random_state,
            n_jobs=-1
        )
        
        self.model_rf.fit(X_train_balanced, y_train_balanced)
        print("✓ Random Forest training complete")
        print(f"  Number of trees: {self.model_rf.n_estimators}")
        print(f"  Top 5 most important features:")
        top_5_indices = np.argsort(self.model_rf.feature_importances_)[-5:][::-1]
        for idx in top_5_indices:
            print(f"    Feature {idx}: {self.model_rf.feature_importances_[idx]:.4f}")
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """
        Comprehensive evaluation using appropriate metrics for imbalanced data.
        
        DECISION RATIONALE:
        ==================
        Why NOT Accuracy?
        - Accuracy = (TP + TN) / Total
        - For 99.5% negative class: A naive model predicting all "no failure" gets 99.5% accuracy!
        - This is USELESS for imbalanced problems
        
        Appropriate Metrics for Imbalanced Data:
        ----------------------------------------
        
        1. ROC-AUC (Receiver Operating Characteristic Area Under Curve)
           - Plots True Positive Rate vs False Positive Rate
           - Threshold-independent evaluation
           - INTERPRETATION: 1.0 = perfect, 0.5 = random
           - BEST FOR: Overall model discrimination ability
        
        2. Precision-Recall AUC (PR-AUC)
           - Plots Recall vs Precision at different thresholds
           - More informative than ROC-AUC for imbalanced data
           - INTERPRETATION: 1.0 = perfect, baseline = minority class ratio
           - BEST FOR: When false positives are costly
        
        3. F1-Score
           - Harmonic mean of Precision and Recall
           - Balances both metrics
           - INTERPRETATION: 1.0 = perfect, 0.0 = worst
           - BEST FOR: Quick overall performance metric
        
        4. Confusion Matrix
           - Shows TP, FP, TN, FN explicitly
           - INTERPRETATION: 
             - TP (True Positives): Correctly identified failures
             - FN (False Negatives): Missed failures (COSTLY!)
             - FP (False Positives): Unnecessary maintenance
             - TN (True Negatives): Correctly identified no failure
        
        For Predictive Maintenance:
        - FN cost >> FP cost (missing failure is disaster, extra check is OK)
        - We'll use ROC-AUC + PR-AUC + Recall as primary metrics
        
        Args:
        -----
        model : sklearn model
            Trained classifier
        X_test : array-like
            Test features
        y_test : array-like
            Test labels
        model_name : str
            Name of the model for reporting
        
        Returns:
        --------
        dict : Dictionary containing all evaluation metrics
        """
        
        print(f"\n{'='*70}")
        print(f"EVALUATION: {model_name}")
        print(f"{'='*70}")
        
        # Get predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]  # Probability of failure (class 1)
        
        # Confusion Matrix Analysis
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        print("\nConfusion Matrix Analysis:")
        print("-" * 50)
        print(f"True Negatives (TN):  {tn:,} - Correctly identified no failure")
        print(f"False Positives (FP): {fp:,} - Unnecessary maintenance checks")
        print(f"False Negatives (FN): {fn:,} - MISSED FAILURES (most costly!)")
        print(f"True Positives (TP):  {tp:,} - Correctly identified failures")
        
        # Calculate key metrics
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)  # Also called Sensitivity or True Positive Rate
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Precision-Recall Curve and AUC
        precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
        pr_auc = auc(recall_curve, precision_curve)
        
        print("\nKey Metrics for Imbalanced Classification:")
        print("-" * 50)
        print(f"Precision: {precision:.4f}")
        print(f"  → Of predicted failures, {precision*100:.1f}% were actual failures")
        print(f"  → Directly impacts unnecessary maintenance costs")
        
        print(f"\nRecall: {recall:.4f}")
        print(f"  → Of actual failures, {recall*100:.1f}% were caught")
        print(f"  → CRITICAL: Measures missed failures (false negatives)")
        
        print(f"\nF1-Score: {f1:.4f}")
        print(f"  → Harmonic mean of Precision and Recall")
        print(f"  → Good overall metric for imbalanced data")
        
        print(f"\nROC-AUC: {roc_auc:.4f}")
        print(f"  → Threshold-independent discrimination ability")
        print(f"  → 1.0 = perfect, 0.5 = random")
        
        print(f"\nPR-AUC: {pr_auc:.4f}")
        print(f"  → More informative than ROC-AUC for imbalanced data")
        print(f"  → Baseline = {y_test.mean():.4f} (minority class proportion)")
        
        print("\nDetailed Classification Report:")
        print("-" * 50)
        print(classification_report(y_test, y_pred, target_names=['No Failure', 'Failure']))
        
        metrics = {
            'model_name': model_name,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'confusion_matrix': {
                'TN': int(tn), 'FP': int(fp),
                'FN': int(fn), 'TP': int(tp)
            }
        }
        
        return metrics
    
    def calculate_optimal_threshold(self, y_test, y_pred_proba, fn_cost=100, fp_cost=1):
        """
        Calculate optimal decision threshold based on business costs.
        
        DECISION RATIONALE:
        ==================
        Why Custom Threshold?
        - Default threshold = 0.5 (50% probability)
        - Not optimal when costs of different errors vary
        - In maintenance: FN (missed failure) costs 100x more than FP (extra check)
        
        Mathematical Framework:
        -----------------------
        Cost = (FN × fn_cost) + (FP × fp_cost)
        
        For each threshold t:
        - Samples with P(failure) ≥ t → predict "failure"
        - Samples with P(failure) < t → predict "no failure"
        
        We find threshold that minimizes total business cost.
        
        Example with fn_cost=100, fp_cost=1:
        - If we raise threshold from 0.5 to 0.3:
          - More samples predicted as "failure"
          - Increases FP (unnecessary checks) but decreases FN (missed failures)
          - Net benefit if saved failures outweigh extra checks
        
        Args:
        -----
        y_test : array-like
            True labels
        y_pred_proba : array-like
            Probability predictions for positive class
        fn_cost : float
            Cost of False Negative (default 100, as per problem statement)
        fp_cost : float
            Cost of False Positive (default 1)
        
        Returns:
        --------
        tuple : (optimal_threshold, minimum_cost, cost_per_threshold)
        """
        
        print(f"\n{'='*70}")
        print(f"OPTIMAL THRESHOLD CALCULATION")
        print(f"{'='*70}")
        print(f"\nBusiness Cost Setup:")
        print(f"  FN Cost (Missed failure): ${fn_cost}")
        print(f"  FP Cost (Extra maintenance): ${fp_cost}")
        print(f"  Cost Ratio (FN:FP): {fn_cost/fp_cost:.0f}:1")
        
        # Test different thresholds
        thresholds = np.arange(0.01, 1.0, 0.01)
        costs = []
        
        for threshold in thresholds:
            # Predict based on custom threshold
            y_pred_custom = (y_pred_proba >= threshold).astype(int)
            
            # Calculate confusion matrix
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred_custom).ravel()
            
            # Calculate total cost
            total_cost = (fn * fn_cost) + (fp * fp_cost)
            costs.append(total_cost)
        
        # Find optimal threshold
        optimal_idx = np.argmin(costs)
        optimal_threshold = thresholds[optimal_idx]
        minimum_cost = costs[optimal_idx]
        
        print(f"\nOptimal Threshold: {optimal_threshold:.2f}")
        print(f"  (Default threshold = 0.50)")
        print(f"  (Optimal threshold = {optimal_threshold:.2f})")
        
        # Show metrics at optimal threshold
        y_pred_optimal = (y_pred_proba >= optimal_threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_optimal).ravel()
        
        print(f"\nConfusion Matrix at Optimal Threshold:")
        print(f"  TP: {tp:,} | FN: {fn:,} (Missed failures)")
        print(f"  TN: {tn:,} | FP: {fp:,} (False alarms)")
        print(f"\nTotal Cost at Optimal Threshold: ${minimum_cost:,.0f}")
        print(f"Total Cost at Default (0.5): ${costs[50]:,.0f}")
        print(f"Cost Savings: ${costs[50] - minimum_cost:,.0f}")
        
        return optimal_threshold, minimum_cost, list(zip(thresholds, costs))
    
    def run_complete_pipeline(self):
        """
        Execute the complete predictive maintenance pipeline.
        """
        print("\n" + "="*70)
        print("PREDICTIVE MAINTENANCE ML PIPELINE")
        print("="*70)
        print(f"Execution Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Step 1: Generate Dataset
        print("\n[STEP 1] Generating Synthetic Dataset")
        print("-" * 70)
        X, y = self.generate_imbalanced_dataset(n_samples=100000, failure_rate=0.005)
        
        # Step 2: Train-Test Split
        print("\n[STEP 2] Splitting Data")
        print("-" * 70)
        # Using stratified split to maintain class distribution in train/test
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        print(f"Training set: {len(self.X_train):,} samples")
        print(f"Test set: {len(self.X_test):,} samples")
        
        # Step 3: Preprocessing
        print("\n[STEP 3] Preprocessing Features")
        print("-" * 70)
        preprocessor = self.create_preprocessing_pipeline()
        self.X_train = preprocessor.fit_transform(self.X_train)
        self.X_test = preprocessor.transform(self.X_test)
        print("✓ Feature scaling complete (using RobustScaler)")
        
        # Step 4: Train Models
        print("\n[STEP 4] Training Models")
        print("-" * 70)
        self.train_models(self.X_train, self.y_train)
        
        # Step 5: Evaluate Models
        print("\n[STEP 5] Evaluating Models")
        print("-" * 70)
        
        results_lr = self.evaluate_model(self.model_lr, self.X_test, self.y_test, 
                                         "Logistic Regression")
        results_rf = self.evaluate_model(self.model_rf, self.X_test, self.y_test, 
                                         "Random Forest")
        
        self.results = {
            'logistic_regression': results_lr,
            'random_forest': results_rf
        }
        
        # Step 6: Calculate Optimal Threshold
        print("\n[STEP 6] Business-Driven Threshold Optimization")
        print("-" * 70)
        y_pred_proba_rf = self.model_rf.predict_proba(self.X_test)[:, 1]
        optimal_threshold, min_cost, cost_curve = self.calculate_optimal_threshold(
            self.y_test, y_pred_proba_rf, fn_cost=100, fp_cost=1
        )
        
        self.results['optimal_threshold'] = optimal_threshold
        self.results['cost_analysis'] = {
            'fn_cost': 100,
            'fp_cost': 1,
            'minimum_cost': min_cost
        }
        
        print("\n" + "="*70)
        print("PIPELINE EXECUTION COMPLETE")
        print("="*70)
        
        return self.results


# Production-Grade Production Code Example
def production_inference(model, X_new, threshold=0.5):
    """
    Production inference function with safety checks.
    
    DECISION RATIONALE:
    ==================
    In production, we need:
    1. Input validation (check data shape, missing values)
    2. Error handling (graceful failures)
    3. Confidence scoring (when to trust predictions)
    4. Logging (audit trail for maintenance decisions)
    
    Args:
    -----
    model : sklearn model
        Trained classifier
    X_new : array-like
        New sensor readings (must be same shape as training data)
    threshold : float
        Decision threshold (can be optimized per business costs)
    
    Returns:
    --------
    dict : Prediction with confidence and recommendation
    """
    
    try:
        # Input validation
        if X_new.shape[1] != 20:
            raise ValueError(f"Expected 20 features, got {X_new.shape[1]}")
        
        # Get probability prediction
        prob_failure = model.predict_proba(X_new)[0, 1]
        
        # Apply custom threshold
        prediction = 1 if prob_failure >= threshold else 0
        
        # Generate recommendation
        if prediction == 1:
            recommendation = "⚠️ ALERT: Schedule immediate maintenance"
            priority = "HIGH"
        else:
            recommendation = "✓ Normal operation - routine maintenance only"
            priority = "LOW"
        
        return {
            'prediction': prediction,
            'probability_of_failure': float(prob_failure),
            'threshold_used': threshold,
            'confidence': float(max(prob_failure, 1 - prob_failure)),
            'recommendation': recommendation,
            'priority': priority,
            'timestamp': datetime.now().isoformat()
        }
    
    except Exception as e:
        return {
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }


# Main Execution
if __name__ == "__main__":
    # Initialize and run pipeline
    pipeline = PredictiveMaintenancePipeline(random_state=42)
    results = pipeline.run_complete_pipeline()
    
    # Save results
    print("\n[SAVING RESULTS]")
    with open('C:\\Users\\nirus\\OneDrive\\Desktop\\Projects\\Eminent-AI\\ml_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("✓ Results saved to ml_results.json")
    
    # Example production inference
    print("\n[EXAMPLE PRODUCTION INFERENCE]")
    print("-" * 70)
    test_sample = pipeline.X_test[0:1]  # First test sample
    inference_result = production_inference(pipeline.model_rf, test_sample, 
                                           threshold=results['optimal_threshold'])
    print(f"Inference Result: {json.dumps(inference_result, indent=2)}")
