import pandas as pd

feature_importance = model.feature_importances_
features = pd.read_csv("data/PCOS_data.csv").drop(
    columns=['Sl. No', 'Patient File No.', 'Unnamed: 44', 'PCOS (Y/N)'],
    errors='ignore'
).columns

importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': feature_importance
}).sort_values(by='Importance', ascending=False)

print("\nTop Features:\n", importance_df.head(10))