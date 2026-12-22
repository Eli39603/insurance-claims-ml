<div dir="rtl">

# חיזוי עלות תביעות בביטוח רכב

[English version](README.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eli39603/insurance-claims-ml/blob/eliran-model/notebook_he.ipynb)

פרויקט סיום בלמידת מכונה.

המודל חוזה את `annual_claim_cost`: סך עלות התביעות (בשקלים) שנהג צפוי לגרום לחברת הביטוח בשנת הפוליסה הקרובה. החברה יכולה להיעזר בתחזית כשהיא מחליטה אם לבטח נהג.

המודל משתמש **רק בשדות שידועים לפני חתימת הפוליסה**. שדות שידועים רק אחרי תביעה (data leakage) הוסרו.

## המודל

- **קלט:** שורה אחת לכל נהג בשנת פוליסה, במבנה הגולמי של `dataset_class.csv`.
- **משתנה המטרה:** `annual_claim_cost` (0 אם לא הייתה תביעה).
- **עיבוד מקדים:** `prepare_data(df)` מנקה את הנתונים ובונה את הפיצ'רים. השלמת חסרים, סקיילינג וקידוד נמצאים בתוך Pipeline של scikit-learn, ולכן בכל חלוקה הם נלמדים רק על חלק האימון.
- **מודלים:** Elastic Net (ליניארי, נשמר ב-`model.pkl`), עם כיוונון של `alpha` ו-`l1_ratio`, ו-Random Forest.
- **הערכה:** 10-fold cross validation, עם RMSE, MAE ו-R².

## תוצאות

RMSE ו-MAE בשקלים. "RMSE כולל" מחושב על כל 45,000 התחזיות יחד. שאר העמודות הן ממוצע ± סטיית תקן על פני 10 החלוקות.

| מודל | RMSE כולל | RMSE | MAE | R² |
|---|---|---|---|---|
| תחזית קבועה (הממוצע) | 7,552 | 7,538 ± 479 | 4,196 ± 95 | 0.000 |
| **Elastic Net** (`model.pkl`) | **6,480** | 6,471 ± 359 | 3,433 ± 76 | 0.262 ± 0.020 |
| Random Forest | 6,489 | 6,478 ± 402 | 3,433 ± 86 | 0.261 ± 0.014 |

התוצאות של שני המודלים כמעט זהות. בחרנו ב-Elastic Net כי ה-RMSE שלו נמוך יותר.

## הקבצים

| קובץ | תוכן |
|---|---|
| `notebook_he.ipynb` | הקוד המלא עם הסברים בעברית: `prepare_data`, אימון, הערכה, ניתוח שגיאות והוגנות |
| `notebook.ipynb` | אותה מחברת באנגלית |
| `model.pkl` | מודל ה-Elastic Net המאומן (נפתח עם `pickle.load` או `joblib.load`) |
| `report.pdf` | דוח הפרויקט (מוגש בנפרד, לא נמצא במאגר) |
| `src/prepare.py` | אותה פונקציית `prepare_data` שבמחברת, מוכנה לייבוא |
| `requirements.txt` | הספריות והגרסאות |
| `data/dataset_class.csv` | הנתונים |

## הוראות הרצה

1. להתקין Python 3.11 ומעלה (נבדק עם 3.11.4).
2. להתקין את הספריות:

</div>

```bash
pip install -r requirements.txt
```

<div dir="rtl">

3. לפתוח את `notebook_he.ipynb` ולהריץ את כל התאים מלמעלה למטה. הנתונים נקראים מ-`data/dataset_class.csv`, או מ-GitHub אם מריצים ב-Colab. הקוד משתמש ב-`random_state=42`.

## תחזית על נתונים חדשים

</div>

```python
import pandas as pd
import joblib
from src.prepare import prepare_data

model = joblib.load("model.pkl")
df_test = pd.read_csv("test.csv")   # same structure as dataset_class.csv, without the target column
X = prepare_data(df_test)
y_pred = model.predict(X)
```

<div dir="rtl">

## מגישים

- אלירן לוי
- מלי ביגל

</div>
