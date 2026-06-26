import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import StandardScaler

def features_X_targets(df):
    Features=df.drop('loan_status',axis=1)
    Target=df['loan_status']
    x_train,x_test,y_train,y_test=train_test_split(Features,Target,test_size=0.2,random_state=42,stratify=Target)
    return x_train,x_test,y_train,y_test

def ending_null(training,testing):
    median_values = training.median(numeric_only=True)
    training_clean=training.fillna(median_values)
    testing_clean=testing.fillna(median_values)
    return training_clean,testing_clean

def encode_categorical_features(X_train, X_test):
    scaler = StandardScaler()
    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    nominal_cols = ['person_home_ownership', 'loan_intent', 'cb_person_default_on_file']
    train_nominal_encoded = ohe.fit_transform(X_train[nominal_cols])
    test_nominal_encoded = ohe.transform(X_test[nominal_cols])
    train_nominal_df = pd.DataFrame(train_nominal_encoded, columns=ohe.get_feature_names_out(), index=X_train.index)
    test_nominal_df = pd.DataFrame(test_nominal_encoded, columns=ohe.get_feature_names_out(), index=X_test.index)
    oe = OrdinalEncoder(categories=[['A', 'B', 'C', 'D', 'E', 'F', 'G']], handle_unknown='use_encoded_value', unknown_value=-1)
    train_ordinal_encoded = oe.fit_transform(X_train[['loan_grade']])
    test_ordinal_encoded = oe.transform(X_test[['loan_grade']])
    train_ordinal_df = pd.DataFrame(train_ordinal_encoded, columns=['loan_grade'], index=X_train.index)
    test_ordinal_df = pd.DataFrame(test_ordinal_encoded, columns=['loan_grade'], index=X_test.index)
    numeric_columns = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt',
                        'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length']
    X_train_numeric = X_train[numeric_columns]
    X_test_numeric = X_test[numeric_columns]
    train_numeric_scaled = pd.DataFrame(scaler.fit_transform(X_train_numeric), columns=numeric_columns, index=X_train.index)
    test_numeric_scaled = pd.DataFrame(scaler.transform(X_test_numeric), columns=numeric_columns, index=X_test.index)
    X_train_final = pd.concat([train_numeric_scaled, train_nominal_df, train_ordinal_df], axis=1)
    X_test_final = pd.concat([test_numeric_scaled, test_nominal_df, test_ordinal_df], axis=1)
    return X_train_final, X_test_final
