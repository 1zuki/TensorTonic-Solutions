import pandas as pd

def data_types_overview(data: dict) -> dict:
    """
    Returns a dictionary with dtypes, type_counts, and num_columns.
    """
    df = pd.DataFrame(data)
    dtps = df.dtypes.astype(str)
    
    return {
        "dtypes": dtps.to_dict(),
        "type_counts": dtps.value_counts().to_dict(),
        "num_columns": df.shape[1]
    }