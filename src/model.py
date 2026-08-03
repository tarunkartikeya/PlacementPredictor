import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

def train_and_evaluate_model(X, y, model_dir='models'):
    """
    Splits data, trains a Random Forest Classifier, evaluates its performance,
    and saves the model to disk.
    """
    os.makedirs(model_dir, exist_ok=True)
    
    # Split data into train and test sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")
    
    # Initialize Random Forest Classifier
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=12, n_jobs=-1)
    
    print("Training Random Forest Classifier...")
    model.fit(X_train, y_train)
    
    # Predict on test set
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate performance metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print("\n" + "="*40)
    print("MODEL EVALUATION RESULTS")
    print("="*40)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("="*40)
    
    # Save the trained model
    model_path = os.path.join(model_dir, 'placement_model.joblib')
    joblib.dump(model, model_path)
    print(f"Trained model saved successfully to: {model_path}")
    
    return model
