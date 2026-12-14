import pandas as pd

def create_dataframe(data: dict) -> dict:
    """
    Returns a dictionary with data, shape [rows, columns], and ordered column names.
    """
    df = pd.DataFrame(data)
    df_1 = df.shape
    df_2 = df.columns.tolist()

    return {"data": df.to_dict("list"), "shape": df_1, "columns": df_2 }
 