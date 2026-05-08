import shap
import torch
import numpy as np
import matplotlib.pyplot as plt


def compute_shap(model, X_sample):

    model.eval()

    # -----------------------
    # background samples
    # -----------------------

    background = torch.tensor(

        X_sample[:100]

    ).float()


    # -----------------------
    # explainer
    # -----------------------

    explainer = shap.GradientExplainer(

        model,

        background

    )


    # -----------------------
    # compute shap values
    # -----------------------

    shap_values = explainer.shap_values(

        torch.tensor(

            X_sample[:200]

        ).float()

    )


    # GradientExplainer may return list
    if isinstance(shap_values, list):

        shap_values = shap_values[0]


    shap_values = np.array(shap_values)


    # -----------------------
    # reshape sequence data
    # -----------------------

    # handle potential trailing dimension from GradientExplainer
    shape = shap_values.shape
    if len(shape) == 4 and shape[3] == 1:
        shap_values = np.squeeze(shap_values, axis=3)
        n_samples, seq_len, n_features = shap_values.shape
    else:
        n_samples, seq_len, n_features = shape

    shap_values_flat = shap_values.reshape(

        n_samples * seq_len,

        n_features

    )


    X_flat = X_sample[:200].reshape(

        n_samples * seq_len,

        n_features

    )


    # -----------------------
    # SHAP plot
    # -----------------------

    print("\nGenerating SHAP summary plot...")


    shap.summary_plot(
        shap_values_flat,
        X_flat,
        show=False
    )
    plt.savefig('results/shap_summary.png', bbox_inches='tight')
    plt.close()


    return shap_values