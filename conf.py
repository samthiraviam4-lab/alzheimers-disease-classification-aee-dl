import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

cm = np.array([
    [2485, 52, 25, 7],
    [61, 2038, 26, 3],
    [28, 42, 2232, 10],
    [9, 11, 23, 2525]
])

labels = [
    "Non-Demented",
    "Very Mild Demented",
    "Mild Demented",
    "Moderate Demented"
]

print("Confusion Matrix:\n")
print(cm)

plt.figure(figsize=(8,6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix for CBAM-ResNet Alzheimer Classification")

plt.tight_layout()
plt.show()