import pandas as pd
import os

def load_data(path):
    return pd.read_csv(path)

def handle_missing_values(df):
    df = df.dropna(subset=['Embarked'])
    df['Age'] = df.groupby('Pclass')['Age'].transform(lambda x: x.fillna(x.median()))
    df['Has_Cabin'] = df['Cabin'].notnull().astype(int)
    df = df.drop(columns=['Cabin'])
    return df

def iqr_bounds(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    return Q1 - 1.5 * IQR, Q3 + 1.5 * IQR

def handle_outliers(df, columns):
    for col in columns:
        lower, upper = iqr_bounds(df[col])
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df

def engineer_features(df):
    df['Family_Size'] = df['SibSp'] + df['Parch'] + 1
    df['Title'] = df['Name'].str.extract(r',\s*([^\.]+)\.')
    df['Title'] = df['Title'].replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})
    common_titles = ['Mr', 'Miss', 'Mrs', 'Master']
    df['Title'] = df['Title'].apply(lambda x: x if x in common_titles else 'Other')
    return df

def encode_and_finalize(df):
    df_encoded = pd.get_dummies(df, columns=['Sex', 'Embarked', 'Title'], drop_first=True)
    df_final = df_encoded.drop(columns=['SibSp', 'Parch', 'Name', 'Ticket', 'PassengerId'])
    return df_final

def run_pipeline(input_path, output_path):
    df = load_data(input_path)
    df = handle_missing_values(df)
    df = handle_outliers(df, ['Age', 'Fare'])
    df = engineer_features(df)
    df = encode_and_finalize(df)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved cleaned dataset: {df.shape} -> {output_path}")
    return df

if __name__ == "__main__":
    run_pipeline('data/raw/titanic.csv', 'output/titanic_cleaned.csv')