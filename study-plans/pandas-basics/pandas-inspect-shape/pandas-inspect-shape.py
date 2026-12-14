import pandas as pd

def inspect_dataframe(data: dict) -> dict:
    """
    Returns rows, cols, columns, dtypes, and total_values in a dictionary.
    """
    bals = pd.DataFrame(data)
    r, c = bals.shape
    return {
        "rows": bals.shape[0],
        "cols" : bals.shape[1],
        "columns" : bals.columns.tolist(),
        "dtypes" : bals.dtypes.astype(str).to_dict(),
        "total_values" : bals.size
    }