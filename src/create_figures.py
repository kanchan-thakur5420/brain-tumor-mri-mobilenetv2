import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

class_names = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

frozen_train_accuracy = [
    0.7565, 0.8435, 0.8621, 0.8728, 0.8719,
    0.8777, 0.8828, 0.8938, 0.8839, 0.8942,
    0.8960
]

frozen_val_accuracy = [
    0.8277, 0.8527, 0.8321, 0.8661, 0.8884,
    0.8804, 0.8696, 0.8991, 0.8911, 0.8938,
    0.8902
]

frozen_train_loss = [
    0.6187, 0.4153, 0.3704, 0.3442, 0.3430,
    0.3171, 0.3185, 0.2851, 0.2978, 0.2802,
    0.2807
]

frozen_val_loss = [
    0.4640, 0.4037, 0.4557, 0.3566, 0.3119,
    0.3204, 0.3564, 0.2949, 0.3133, 0.2969,
    0.3151
]

finetuned_train_accuracy = [
    0.8038, 0.8917, 0.9212, 0.9413, 0.9556,
    0.9612, 0.9629, 0.9824, 0.9848, 0.9853,
    0.9902
]

finetuned_val_accuracy = [
    0.9000, 0.9134, 0.9134, 0.9339, 0.9446,
    0.9134, 0.9393, 0.9527, 0.9393, 0.9286,
    0.9420
]

finetuned_train_loss = [
    0.5027, 0.2945, 0.2167, 0.1551, 0.1224,
    0.1091, 0.0991, 0.0481, 0.0422, 0.0384,
    0.0287
]

finetuned_val_loss = [
    0.2867, 0.2410, 0.2421, 0.1854, 0.1593,
    0.2741, 0.1763, 0.1171, 0.1868, 0.2188,
    0.1651
]

frozen_confusion_matrix = np.array([
    [259, 86, 26, 29],
    [16, 262, 34, 88],
    [1, 10, 388, 1],
    [2, 1, 0, 397]
])

finetuned_confusion_matrix = np.array([
    [322, 57, 20, 1],
    [18, 366, 6, 10],
    [1, 1, 398, 0],
    [1, 3, 0, 396]
])

epochs_frozen = range(1, len(frozen_train_accuracy) + 1)
epochs_finetuned = range(1, len(finetuned_train_accuracy) + 1)

plt.figure(figsize=(8, 5))
plt.plot(
    epochs_frozen,
    frozen_train_accuracy,
    marker="o",
    label="Training Accuracy"
)
plt.plot(
    epochs_frozen,
    frozen_val_accuracy,
    marker="o",
    label="Validation Accuracy"
)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Frozen MobileNetV2 Training and Validation Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    "figures/frozen_accuracy.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(
    epochs_frozen,
    frozen_train_loss,
    marker="o",
    label="Training Loss"
)
plt.plot(
    epochs_frozen,
    frozen_val_loss,
    marker="o",
    label="Validation Loss"
)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Frozen MobileNetV2 Training and Validation Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    "figures/frozen_loss.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(
    epochs_finetuned,
    finetuned_train_accuracy,
    marker="o",
    label="Training Accuracy"
)
plt.plot(
    epochs_finetuned,
    finetuned_val_accuracy,
    marker="o",
    label="Validation Accuracy"
)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Fine-Tuned MobileNetV2 Training and Validation Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    "figures/finetuned_accuracy.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(
    epochs_finetuned,
    finetuned_train_loss,
    marker="o",
    label="Training Loss"
)
plt.plot(
    epochs_finetuned,
    finetuned_val_loss,
    marker="o",
    label="Validation Loss"
)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Fine-Tuned MobileNetV2 Training and Validation Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    "figures/finetuned_loss.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(7, 6))
plt.imshow(
    frozen_confusion_matrix,
    interpolation="nearest",
    cmap="Blues"
)
plt.title("Frozen MobileNetV2 Confusion Matrix")
plt.colorbar()

tick_marks = np.arange(len(class_names))

plt.xticks(
    tick_marks,
    class_names,
    rotation=45,
    ha="right"
)

plt.yticks(
    tick_marks,
    class_names
)

threshold = frozen_confusion_matrix.max() / 2

for i in range(frozen_confusion_matrix.shape[0]):
    for j in range(frozen_confusion_matrix.shape[1]):
        plt.text(
            j,
            i,
            str(frozen_confusion_matrix[i, j]),
            horizontalalignment="center",
            color="white"
            if frozen_confusion_matrix[i, j] > threshold
            else "black"
        )

plt.ylabel("Actual Class")
plt.xlabel("Predicted Class")
plt.tight_layout()
plt.savefig(
    "figures/frozen_confusion_matrix.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(7, 6))
plt.imshow(
    finetuned_confusion_matrix,
    interpolation="nearest",
    cmap="Blues"
)
plt.title("Fine-Tuned MobileNetV2 Confusion Matrix")
plt.colorbar()

plt.xticks(
    tick_marks,
    class_names,
    rotation=45,
    ha="right"
)

plt.yticks(
    tick_marks,
    class_names
)

threshold = finetuned_confusion_matrix.max() / 2

for i in range(finetuned_confusion_matrix.shape[0]):
    for j in range(finetuned_confusion_matrix.shape[1]):
        plt.text(
            j,
            i,
            str(finetuned_confusion_matrix[i, j]),
            horizontalalignment="center",
            color="white"
            if finetuned_confusion_matrix[i, j] > threshold
            else "black"
        )

plt.ylabel("Actual Class")
plt.xlabel("Predicted Class")
plt.tight_layout()
plt.savefig(
    "figures/finetuned_confusion_matrix.png",
    dpi=300
)
plt.close()

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]

frozen_scores = [
    0.81625,
    0.8246012262914412,
    0.81625,
    0.8093119458901576
]

finetuned_scores = [
    0.92625,
    0.9275788858087766,
    0.92625,
    0.9251208875290785
]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(11, 5))

bars1 = plt.bar(
    x - width / 2,
    frozen_scores,
    width,
    label="Frozen MobileNetV2"
)

bars2 = plt.bar(
    x + width / 2,
    finetuned_scores,
    width,
    label="Fine-Tuned MobileNetV2"
)

plt.ylabel("Score")
plt.xlabel("Evaluation Metric")
plt.title("Frozen vs Fine-Tuned MobileNetV2")
plt.xticks(x, metrics)
plt.ylim(0, 1.0)

plt.legend(
    loc="upper left",
    bbox_to_anchor=(1.01, 1)
)

for bar in bars1:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.01,
        f"{height * 100:.2f}%",
        ha="center",
        va="bottom",
        fontsize=9
    )

for bar in bars2:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.01,
        f"{height * 100:.2f}%",
        ha="center",
        va="bottom",
        fontsize=9
    )

plt.tight_layout(rect=[0, 0, 0.82, 1])

plt.savefig(
    "figures/model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

results = pd.DataFrame({
    "Metric": metrics,
    "Frozen MobileNetV2": frozen_scores,
    "Fine-Tuned MobileNetV2": finetuned_scores
})

results["Improvement"] = (
    results["Fine-Tuned MobileNetV2"]
    - results["Frozen MobileNetV2"]
)

results.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("Figures created successfully.")
print("figures/frozen_accuracy.png")
print("figures/frozen_loss.png")
print("figures/finetuned_accuracy.png")
print("figures/finetuned_loss.png")
print("figures/frozen_confusion_matrix.png")
print("figures/finetuned_confusion_matrix.png")
print("figures/model_comparison.png")
print("results/model_comparison.csv")