from src.data_loader import read_csv
from src.preprocessing import features_X_targets, ending_null, encode_categorical_features
from src.models import train_logistic_regression, train_random_forest, train_gradient_boosting, train_xgboost,tune_xgboost_hyperparameters
from sklearn.metrics import classification_report
from src.evaluation import plot_model_evaluation
import joblib



if __name__ == "__main__":
    raw_data = read_csv('csv/credit_risk_dataset.csv')
    X_train, X_test, y_train, y_test = features_X_targets(raw_data)
    X_train_clean, X_test_clean = ending_null(X_train, X_test)
    X_train_final, X_test_final = encode_categorical_features(X_train_clean, X_test_clean)
    champion_model = tune_xgboost_hyperparameters(X_train_final, y_train)
    y_pred = champion_model.predict(X_test_final)
    print(classification_report(y_test, y_pred))
    plot_model_evaluation(champion_model, X_test_final, y_test, y_pred)
    joblib.dump(champion_model, 'credit_risk_model.joblib')
    print("\n[SUCCESS] Model saved successfully as 'credit_risk_model.joblib'")
    print(classification_report(y_test, y_pred, target_names=['Sane (0)', 'Default (1)']))
    dummy_client = X_test_final.iloc[[0]] 
    dummy_prediction = champion_model.predict(dummy_client)
    dummy_probability = champion_model.predict_proba(dummy_client)[:, 1]
    print(f"Decision: {'Reject - Default (1)' if dummy_prediction[0] == 1 else 'Approve - Sane (0)'}")
    print(f"Risk Probability: {dummy_probability[0]:.2%}")