from sklearn.metrics import roc_auc_score, confusion_matrix


def roc_auc(model, X, y):
    return roc_auc_score(y, model.predict_proba(X)[:, 1])


def confusion(model, X, y, threshold=0.55):
    probs = model.predict_proba(X)[:, 1]
    preds = (probs > threshold).astype(int)
    return confusion_matrix(y, preds)
