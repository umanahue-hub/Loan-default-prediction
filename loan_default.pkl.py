import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import pickle


#  Load dataset

df = pd.read_csv("C:/Users/user/Desktop/Project/loan_default.csv")


#  Define features and target

numeric_features = [
    'longitude_gps', 'latitude_gps', 'delay_days',
    'loan_duration_days', 'firstduedate', 'firstrepaiddate',
    'approveddate', 'creationdate', 'closeddate',
    'loanamount', 'totaldue', 'termdays', 'due_month'  # added due_month
]

categorical_features = [
    'employment_status_clients', 'level_of_education_clients',
    'bank_name_clients', 'bank_account_type'
]

target = 'good_bad_flag'

X = df[numeric_features + categorical_features]
y = df[target]


#  Split data (3% test set)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.03, random_state=42, stratify=y
)


#  Preprocessing pipelines

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)


#  Create pipeline with Logistic Regression

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression())
])


#  Train model

pipeline.fit(X_train, y_train)

#  Save trained model

with open("loan_default.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("✅ Model trained and saved as loan_default.pkl")




