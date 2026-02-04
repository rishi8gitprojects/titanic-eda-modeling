import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV


MODEL_PATH = "titanic_rf_model.pkl"
SUBMISSION_PATH = "submission.csv"


def build_pipeline():
    categorical_cols = ['Sex', 'Embarked', 'Family_type']
    numerical_cols = [
        'Age', 'Fare', 'Sib&Spouse',
        'Parent&child', 'Family_members', 'Pclass'
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OrdinalEncoder(
                handle_unknown='use_encoded_value',
                unknown_value=-1
            ), categorical_cols),
            ('num', SimpleImputer(strategy='median'), numerical_cols)
        ]
    )

    model = RandomForestClassifier(random_state=42)

    pipeline = Pipeline(
        steps=[
            ('preprocess', preprocessor),
            ('model', model)
        ]
    )

    return pipeline


def train_and_deploy(train_path):
    train_df = pd.read_csv(train_path)

    X = train_df.drop(columns='Survived')
    y = train_df['Survived']

    pipe = build_pipeline()

    param_grid = {
        'model__n_estimators': [200, 300],
        'model__max_depth': [4, 6, 8],
        'model__min_samples_leaf': [3, 5, 10],
        'model__min_samples_split': [5, 10],
        'model__max_features': ['sqrt', 'log2']
    }

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=2
    )

    grid.fit(X, y)

    final_model = grid.best_estimator_
    final_model.fit(X, y)

    joblib.dump(final_model, MODEL_PATH)

    print("Model trained and saved successfully.")
    print("Best parameters:", grid.best_params_)
    print("Best CV score:", grid.best_score_)

    return final_model


def generate_submission(model, test_path):
    test_df = pd.read_csv(test_path)
    passengerid = pd.read_csv(r'C:\Users\Rishi Roychowdhury\Documents\Python Course\Datasets_practice\Titanic dataset\Dataset\test.csv')
    preds = model.predict(test_df)

    submission = pd.DataFrame({
        'PassengerId': passengerid['PassengerId'],
        'Survived': preds
    })

    submission.to_csv(SUBMISSION_PATH, index=False)
    print("submission.csv generated successfully.")


def main():
    train_path = r"C:\Users\Rishi Roychowdhury\Documents\Python Course\Datasets_practice\Titanic dataset\Dataset\processed.csv"
    test_path = r"C:\Users\Rishi Roychowdhury\Documents\Python Course\Datasets_practice\Titanic dataset\Dataset\test_processed.csv"

    model = train_and_deploy(train_path)
    generate_submission(model, test_path)


if __name__ == "__main__":
    main()
