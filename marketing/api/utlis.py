import pandas as pd

def clean_dataset(file):
    # Read the CSV
    df = pd.read_csv(file)

    # Standardize column names
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

    # Drop duplicates
    df = df.drop_duplicates()

    # Fill missing values
    for col in df.columns:
        if df[col].dtype == 'object':
            # Clean string columns
            df[col] = df[col].astype(str).str.strip().str.lower()
            df[col] = df[col].replace({'nan': 'unknown', '': 'unknown'})
        else:
            # Convert to numeric and fill missing with mean
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].mean())

    # Remove columns that are entirely NaN (after coercion)
    df = df.dropna(axis=1, how='all')

    # Return the cleaned dataset as CSV
    return df.to_csv(index=False)
