# modules/preprocess.py
import pandas as pd
import os

def load_data(path):
    df = pd.read_csv(path)
    return df



def clean_and_prepare(df, date_col='Date Purchase', customer_col='Customer Reference ID', item_col='Item Purchased'):
    """
    1) Parse dates
    2) Drop rows with missing item
    3) Create TransactionID
    4) Return dataframe, transactions list, and grouped dataframe
    """
    df = df.copy()

    # Parse date column
    try:
        df[date_col] = pd.to_datetime(df[date_col])
    except:
        df[date_col] = df[date_col].astype(str)

    # Drop rows with missing item
    df = df[df[item_col].notna()]

    # Create TransactionID (customer + date)
    df['TransactionID'] = (
        df[customer_col].astype(str) + "_" +
        df[date_col].dt.strftime('%Y-%m-%d')
    )

    # Group into transactions (list of list)
    grouped = df.groupby('TransactionID')[item_col].apply(list).reset_index()
    transactions = grouped[item_col].tolist()

    return df, transactions, grouped
