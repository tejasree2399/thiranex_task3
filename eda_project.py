import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load Dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

# Dataset Information
print("Dataset Shape:", df.shape)

print("\nStatistical Summary:")
print(df.describe())

# Correlation Matrix
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm")

plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()

# Pair Plot
sns.pairplot(df, hue="species")
plt.savefig("pairplot.png")
plt.show()