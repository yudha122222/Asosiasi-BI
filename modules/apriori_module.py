# modules/apriori_module.py
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

def transactions_to_onehot(transactions):
    te = TransactionEncoder()
    te_ary = te.fit_transform(transactions)
    df_onehot = pd.DataFrame(te_ary, columns=te.columns_)
    return df_onehot

def apriori_mine(transactions, min_support=0.01, use_colnames=True):
    df_onehot = transactions_to_onehot(transactions)
    freq_itemsets = apriori(df_onehot, min_support=min_support, use_colnames=use_colnames)
    return freq_itemsets, df_onehot

def generate_rules(freq_itemsets, metric="confidence", min_threshold=0.5):
    rules = association_rules(freq_itemsets, metric=metric, min_threshold=min_threshold)
    # Sort rules for convenience
    rules = rules.sort_values(by=['lift','confidence'], ascending=False).reset_index(drop=True)
    return rules
