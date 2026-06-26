from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV


def train_logistic_regression(X_train, y_train):
    model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)
    return model

def train_gradient_boosting(X_train, y_train):
    model = GradientBoostingClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model

def train_xgboost(X_train, y_train):
    model = XGBClassifier(scale_pos_weight=3, random_state=42, eval_metric='logloss')
    model.fit(X_train, y_train)
    return model

def tune_xgboost_hyperparameters(X_train, y_train):
    base_model = XGBClassifier(scale_pos_weight=3, random_state=42, eval_metric='logloss')
    param_grid = {
        'max_depth': [3, 4, 5],
        'learning_rate': [0.05, 0.1, 0.2],
        'n_estimators': [100, 150, 200]
    }
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=5,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)
    print(f"Optimal Parameters Found : {grid_search.best_params_}")
    print(f"Peak Validation F1-Score : {grid_search.best_score_:.4f}")
    return grid_search.best_estimator_