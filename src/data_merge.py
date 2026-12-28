from pathlib import Path
import numpy as np
import pandas as pd

# 1. הגדרת נתיב התיקייה שבה נמצאים הקבצים
# שינוי הנתיב במידת הצורך (למשל Path("./data") או התיקייה הנוכחית ".")
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUTPUT_FILE = Path(__file__).resolve().parent.parent / "data" / "processed" / "data_clean.parquet"

# רשימת 8 השמות המדויקים מתוך התמונה שלך
EXPECTED_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX",
    "Friday-WorkingHours-Morning.pcap_ISCX",
    "Monday-WorkingHours.pcap_ISCX",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX",
    "Tuesday-WorkingHours.pcap_ISCX",
    "Wednesday-workingHours.pcap_ISCX",
]


def find_file_path(base_name: str, search_dir: Path) -> Path:
    """מוצא את הקובץ גם אם יש או אין לו סיומת csv במערכת הקבצים."""
    direct_path = search_dir / base_name
    if direct_path.exists():
        return direct_path

    csv_path = search_dir / f"{base_name}.csv"
    if csv_path.exists():
        return csv_path

    # חיפוש חלקי אם השם שונה מעט
    matched = list(search_dir.glob(f"*{base_name}*"))
    if matched:
        return matched[0]

    raise FileNotFoundError(f"לא נמצע הקובץ עבור: {base_name}")


def process_and_combine():
    dfs = []
    print("=== שלב 1: טעינה ועיבוד ראשוני של הקבצים ===")

    for file_name in EXPECTED_FILES:
        try:
            file_path = find_file_path(file_name, DATA_DIR)
            print(f"טוען קובץ: {file_path.name}...")

            # טעינת הקובץ (encoding_errors='ignore' למניעת תווים בלתי חוקיים)
            df = pd.read_csv(file_path, low_memory=False, encoding_errors="ignore")

            # ניקוי רווחים בשמות העמודות
            df.columns = df.columns.str.strip()

            # זיהוי עמודת ה-Label
            label_cols = [c for c in df.columns if c.lower() == "label"]
            if not label_cols:
                print(f"אזהרה: לא נמצאה עמודת Label בקובץ {file_path.name}")
                continue
            label_col = label_cols[0]

            # ניקוי רווחים מיותרים בערכי עמודת ה-Label
            df[label_col] = df[label_col].astype(str).str.strip()

            # עמודות זהות שנשארות טקסט. המרה שלהן למספר יוצרת NaN בכל שורה.
            text_cols = {"Flow ID", "Source IP", "Destination IP", "Timestamp", label_col}
            feature_cols = [c for c in df.columns if c not in text_cols]
            for col in feature_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            dfs.append(df)
            print(f"   שורות שטופלו: {len(df):,}")

        except Exception as e:
            print(f"שגיאה בעיבוד הקובץ {file_name}: {e}")

    if not dfs:
        print("לא נטענו קבצים. בדוק את נתיב התיקייה.")
        return

    print("\n=== שלב 2: איחוד וניקוי גלובלי ===")
    combined_df = pd.concat(dfs, ignore_index=True)
    initial_rows = len(combined_df)
    print(f"סה\"כ שורות ראשוני מאוחד: {initial_rows:,}")

    # לא מוחקים שורות: עמודות הטקסט והערכים החסרים נשארים, כדי שכל הרשומות יישמרו.
    numeric_df = combined_df.select_dtypes(include="number")
    nan_cells = int(numeric_df.isna().sum().sum())
    inf_cells = int(np.isinf(numeric_df.to_numpy(dtype=float, na_value=np.nan)).sum()) if len(numeric_df.columns) else 0
    print(f"שורות שנשמרו: {len(combined_df):,} מתוך {initial_rows:,}")
    print(f"תאי NaN בעמודות מספריות: {nan_cells:,}")
    print(f"תאי Infinity בעמודות מספריות: {inf_cells:,}")

    # 3. הצגת התפלגות לייבלים סופית
    print("\n=== התפלגות המחלקות (Labels) בדאטה-סט הנקי ===")
    label_col = [c for c in combined_df.columns if c.lower() == "label"][0]
    print(combined_df[label_col].value_counts().to_string())

    # 4. שמירה לקובץ Parquet
    print(f"\n=== שלב 3: שמירה לקובץ Parquet ===")
    combined_df.to_parquet(OUTPUT_FILE, index=False)
    print(f"הקובץ הנקי נשמר בהצלחה בנתיב: {OUTPUT_FILE.resolve()}")
    print(f"מימדי הטבלה הסופית: {combined_df.shape[0]:,} שורות על {combined_df.shape[1]} עמודות.")


if __name__ == "__main__":
    process_and_combine()