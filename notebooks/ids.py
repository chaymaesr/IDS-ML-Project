import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Charger le fichier
df = pd.read_csv("data//Wednesday-WorkingHours.pcap_ISCX.csv")
# 2. Vue générale
print(df.shape)          # combien de lignes/colonnes ?
print(df.columns.tolist())  # quelles features ?
print(df[' Label'].value_counts())  # distribution des attaques

# 3. Vérifier les valeurs problématiques
print(df.isnull().sum().sum())   # valeurs nulles
print((df == float('inf')).sum().sum())  # valeurs infinies

# 4. Visualiser la distribution des classes
df[' Label'].value_counts().plot(kind='bar', color='steelblue')
plt.title("Distribution des types de trafic")
plt.tight_layout()
plt.show()

