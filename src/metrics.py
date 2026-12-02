"""Evaluation metrics: RUL regression (C-MAPSS), failure classification (Azure), privacy attack."""
import numpy as np


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2)))


def nasa_score(y, p):
    """Saxena et al. 2008 asymmetric score (sum over engines; lower is better).
    d = predicted - true; late predictions (d > 0, the dangerous case) are penalised harder."""
    d = np.asarray(p, float) - np.asarray(y, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def classification(y, prob, thr):
    """F1, precision, recall at threshold thr, plus threshold-free PR-AUC (average precision)."""
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
    yhat = (np.asarray(prob) >= thr).astype(int)
    return dict(f1=f1_score(y, yhat, zero_division=0), precision=precision_score(y, yhat, zero_division=0),
                recall=recall_score(y, yhat, zero_division=0), pr_auc=average_precision_score(y, prob),
                prevalence=float(np.mean(y)))


def best_f1_threshold(y, prob):
    """Threshold maximising F1 -- chosen on VALIDATION data only, then frozen for test."""
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, prob)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[np.argmax(f1[:-1])]) if len(t) else 0.5


def mia_auc(loss_members, loss_nonmembers):
    """Loss-threshold membership inference (Yeom et al. 2018): attacker guesses 'member' when the
    loss is low. Returns ROC-AUC of that attack; 0.5 = no leakage."""
    from sklearn.metrics import roc_auc_score
    s = -np.concatenate([loss_members, loss_nonmembers])
    lab = np.concatenate([np.ones(len(loss_members)), np.zeros(len(loss_nonmembers))])
    return float(roc_auc_score(lab, s))
