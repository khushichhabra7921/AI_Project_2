import numpy as np

def create_sequences(df, features, window=30):

    X=[]
    y=[]

    for engine in df.engine_id.unique():

        data = df[df.engine_id==engine]

        for i in range(len(data)-window):

            X.append(
                data.iloc[i:i+window][features].values
            )

            y.append(
                data.iloc[i+window]["RUL"]
            )

    return np.array(X), np.array(y)