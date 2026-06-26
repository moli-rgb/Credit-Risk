import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

def plot_model_evaluation(model, X_test, y_test, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
        xticklabels=['Sane (0)', 'Default (1)'],
        yticklabels=['Sane (0)', 'Default (1)'],
        annot_kws={"size": 14, "weight": "bold"}
    )
    axes[0].set_title('Confusion Matrix Analysis', fontsize=14, fontweight='bold', pad=10)
    axes[0].set_xlabel('Predicted Classes', fontsize=12, labelpad=10)
    axes[0].set_ylabel('Actual Classes', fontsize=12, labelpad=10)
    y_probabilities = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_probabilities)
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, color='darkorange', lw=3, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[1].set_xlim([0.0, 1.0])
    axes[1].set_ylim([0.0, 1.05])
    axes[1].set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12, labelpad=10)
    axes[1].set_ylabel('True Positive Rate (Recall / Sensitivity)', fontsize=12, labelpad=10)
    axes[1].set_title('Receiver Operating Characteristic (ROC)', fontsize=14, fontweight='bold', pad=10)
    axes[1].legend(loc="lower right", fontsize=11)
    axes[1].grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    print("[SUCCESS] Plotting Complete. Displaying Dashboard...")
    plt.show()