import torch
import numpy as np

from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def evaluate_model(model, test_loader, threshold=30):

    model.eval()

    preds=[]
    targets=[]

    with torch.no_grad():

        for xb,yb in test_loader:

            out = model(xb).squeeze()

            preds.extend(
                out.cpu().numpy()
            )

            targets.extend(
                yb.cpu().numpy()
            )


    preds = np.array(preds).flatten()
    targets = np.array(targets).flatten()


    # ------------------------
    # regression metrics
    # ------------------------

    rmse = root_mean_squared_error(
        targets,
        preds
    )

    mae = mean_absolute_error(
        targets,
        preds
    )

    r2 = r2_score(
        targets,
        preds
    )


    # ------------------------
    # convert to classification
    # ------------------------

    y_true_class = (
        targets <= threshold
    ).astype(int)

    y_pred_class = (
        preds <= threshold
    ).astype(int)


    accuracy = accuracy_score(
        y_true_class,
        y_pred_class
    )

    precision = precision_score(
        y_true_class,
        y_pred_class,
        zero_division=0
    )

    recall = recall_score(
        y_true_class,
        y_pred_class,
        zero_division=0
    )

    f1 = f1_score(
        y_true_class,
        y_pred_class,
        zero_division=0
    )


    metrics = {

        "RMSE": rmse,

        "MAE": mae,

        "R2": r2,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1": f1
    }


    return metrics, preds, targets