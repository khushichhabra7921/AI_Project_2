from sklearn.preprocessing import StandardScaler

def preprocess_data(train_df, test_df):

    drop_cols = [
        "sensor1","sensor5","sensor6",
        "sensor10","sensor16","sensor18","sensor19"
    ]

    train_df = train_df.drop(columns=drop_cols)
    test_df = test_df.drop(columns=drop_cols)

    features = train_df.columns.drop(
        ["engine_id","cycle","RUL"]
    )

    scaler = StandardScaler()

    train_df[features] = scaler.fit_transform(
        train_df[features]
    )

    test_df[features] = scaler.transform(
        test_df[features]
    )

    train_df["RUL"] = train_df["RUL"].clip(upper=125)
    test_df["RUL"] = test_df["RUL"].clip(upper=125)

    return train_df, test_df, features