from pathlib import Path
import pandas as pd


def parse_excel(path: str | Path) -> dict:
    xls = pd.ExcelFile(path)
    sheets = {}
    for name in xls.sheet_names:
        df = pd.read_excel(path, sheet_name=name)
        sheets[name] = df.head(100).to_dict(orient="records")
    return {"path": str(path), "sheets": sheets}
