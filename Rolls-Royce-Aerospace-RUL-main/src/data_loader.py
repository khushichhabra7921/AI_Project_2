import os
import pandas as pd

def load_dataset(dataset = "FD001"):

    cols = ['engine_id','cycle','setting1','setting2','setting3']

    for i in range(1,22):
        cols.append(f'sensor{i}')

    script_dir = os.path.dirname(os.path.abspath(__file__))

    train_df = pd.read_csv(
        os.path.join(script_dir, "../Dataset/train_FD001.txt"),
        sep=r"\s+",
        header=None,
        names=cols
    )

    test_df = pd.read_csv(
        os.path.join(script_dir, "../Dataset/test_FD001.txt"),
        sep=r"\s+",
        header=None,
        names=cols
    )

    truth_df = pd.read_csv(
        os.path.join(script_dir, "../Dataset/RUL_FD001.txt"),
        sep=r"\s+",
        header=None,
        names=["RUL"]
    )

    max_cycle_train = train_df.groupby("engine_id")["cycle"].max()

    train_df["RUL"] = (
        train_df["engine_id"].map(max_cycle_train)
        - train_df["cycle"]
    )

    max_cycle_test = test_df.groupby("engine_id")["cycle"].max()

    truth_df["engine_id"] = truth_df.index + 1

    truth_map = truth_df.set_index("engine_id")["RUL"]

    test_df["RUL"] = (
        test_df["engine_id"].map(max_cycle_test)
        - test_df["cycle"]
        + test_df["engine_id"].map(truth_map)
    )

    return train_df, test_df