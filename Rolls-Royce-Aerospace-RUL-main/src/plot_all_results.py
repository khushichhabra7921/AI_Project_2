import numpy as np
import matplotlib.pyplot as plt
import os

# -----------------------
# LOSS DATA (copy pasted)
# -----------------------

losses = {

"bilstm":[5431,2594,1292,671,383,251,187,153,137,122,110,102,92,86,79,74,67,61,58,51,50,44,39,35,33,31,29,27,24,21],

"cnn_bilstm":[5424,2878,2020,1792,1630,652,407,311,253,207,167,143,126,117,105,100,92,84,84,78,74,74,69,64,64,59,57,57,50,47],

"bilstm_attention":[5054,1993,874,478,337,257,193,170,143,132,123,114,104,99,88,83,78,75,68,65,59,53,50,45,39,38,35,33,32,29],

"gru":[6267,4191,2820,1886,1257,839,568,396,283,214,165,130,105,89,75,63,53,49,41,38,32,29,25,22,20,18,15,14,12,11],

"bigru":[5064,2154,976,480,277,194,157,138,126,113,101,90,82,72,63,54,48,41,37,33,28,24,22,18,17,14,14,13,12,10],

"tcn":[1522,533,469,438,408,391,371,358,349,340,329,317,316,306,300,295,292,285,279,272,270,268,260,259,253,247,246,241,239,233]
}

# -----------------------
# FINAL METRICS
# -----------------------

metrics = {

"BiGRU":{"RMSE":16.86,"R2":0.679,"F1":0.794},

"GRU":{"RMSE":16.99,"R2":0.675,"F1":0.755},

"LSTM":{"RMSE":17.35,"R2":0.660,"F1":0.775},

"BiLSTM":{"RMSE":17.90,"R2":0.639,"F1":0.758},

"CNN-BiLSTM":{"RMSE":18.51,"R2":0.613,"F1":0.599},

"TCN":{"RMSE":19.62,"R2":0.566,"F1":0.735},

"BiLSTM+Attention":{"RMSE":20.12,"R2":0.544,"F1":0.770}

}

os.makedirs("results/plots", exist_ok=True)

# -----------------------
# 1️⃣ individual loss plots
# -----------------------

for name, loss in losses.items():

    plt.figure()

    plt.plot(loss)

    plt.title(f"{name} Training Loss")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.grid()

    plt.savefig(f"results/plots/{name}_loss.png")

    plt.close()

print("Individual loss plots saved")


# -----------------------
# 2️⃣ combined loss plot
# -----------------------

plt.figure()

for name, loss in losses.items():

    plt.plot(loss,label=name)

plt.legend()

plt.title("Model Loss Comparison")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid()

plt.savefig("results/plots/all_models_loss.png")

plt.close()

print("Combined loss plot saved")


# -----------------------
# 3️⃣ RMSE bar graph
# -----------------------

model_names = list(metrics.keys())

rmse_values = [

    metrics[m]["RMSE"]

    for m in model_names

]

plt.figure()

plt.bar(

    model_names,

    rmse_values

)

plt.xticks(rotation=45)

plt.title("RMSE Comparison")

plt.ylabel("RMSE")

plt.grid()

plt.savefig("results/plots/rmse_comparison.png")

plt.close()

print("RMSE bar graph saved")


# -----------------------
# 4️⃣ multi-metric comparison
# -----------------------

r2_values = [

    metrics[m]["R2"]

    for m in model_names

]

f1_values = [

    metrics[m]["F1"]

    for m in model_names

]


x = np.arange(len(model_names))


width = 0.25


plt.figure()

plt.bar(

    x-width,

    rmse_values,

    width,

    label="RMSE"

)

plt.bar(

    x,

    r2_values,

    width,

    label="R2"

)

plt.bar(

    x+width,

    f1_values,

    width,

    label="F1"

)


plt.xticks(

    x,

    model_names,

    rotation=45

)

plt.legend()

plt.title("Model Performance Comparison")

plt.grid()

plt.savefig(

    "results/plots/all_metrics_comparison.png"

)

plt.close()

print("All metric comparison plot saved")