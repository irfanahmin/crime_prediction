import pandas as pd
from sklearn.preprocessing import LabelEncoder
from .utils import load_data

def preprocess(data) -> pd.DataFrame:
    """
    Accepts either a file path (str) or a DataFrame. Returns preprocessed DataFrame.
    """
    if isinstance(data, str):
        df = load_data(data)
    else:
        df = data.copy()
    df = df.dropna(subset=['X','Y','Category','PdDistrict','Datetime'])
    le = LabelEncoder()
    df['CategoryId'] = le.fit_transform(df['Category'])
    df['Hour'] = df['Datetime'].dt.hour
    df['Month'] = df['Datetime'].dt.month
    df['Location'] = df.get('Address', pd.Series(['Unknown']*len(df)))
    return df