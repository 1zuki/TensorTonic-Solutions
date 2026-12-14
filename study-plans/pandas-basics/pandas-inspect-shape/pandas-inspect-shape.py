import pandas as pd

def inspect_dataframe(data: dict) -> dict:
    """
    Returns rows, cols, columns, dtypes, and total_values in a dictionary.
    """
    df = pd.DataFrame(data)
    r, c = df.shape

    return {
        "rows": r,
        "cols": c,
        "columns": df.columns.to_list(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "total_values": int(df.size)
    }
