# modules/recommender.py
import pandas as pd

def top_n_pairs(rules_df, n=10):
    """
    Ambil top-n rules berdasarkan lift then confidence
    Kembalikan pasangan (antecedents -> consequents) dan metrik
    """
    if rules_df.empty:
        return pd.DataFrame()
    # create readable strings
    rules_df = rules_df.copy()
    rules_df['antecedents_str'] = rules_df['antecedents'].apply(lambda x: ', '.join(list(x)))
    rules_df['consequents_str'] = rules_df['consequents'].apply(lambda x: ', '.join(list(x)))
    return rules_df[['antecedents_str','consequents_str','support','confidence','lift']].head(n)

def suggest_bundle_for(item, rules_df, top_k=5):
    """
    Given an item, find rules where item in antecedents and return top_k consequents
    """
    matches = rules_df[rules_df['antecedents'].apply(lambda s: item in s)]
    if matches.empty:
        return []
    matches = matches.sort_values(['lift','confidence'], ascending=False)
    suggestions = []
    for _, row in matches.iterrows():
        suggestions.append({
            'antecedents': set(row['antecedents']),
            'consequents': set(row['consequents']),
            'support': row['support'],
            'confidence': row['confidence'],
            'lift': row['lift']
        })
        if len(suggestions) >= top_k:
            break
    return suggestions
