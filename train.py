import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

dataset = fetch_ucirepo(id={int(275)})
X = dataset.data.features.copy()
y = dataset.data.targets.squeeze()

print("Брой редове и колони в X:", X.shape)
print("Колони:", list(X.columns))

# 2. Ако има колони с текст/дата, ги преобразуваме в числови признаци
for col in X.select_dtypes(include=["object", "string"]).columns:
  if "date" in col.lower() or "dteday" in col.lower():
    dt = pd.to_datetime(X[col], errors="coerce")
    X[f"{col}_year"] = dt.dt.year
    X[f"{col}_month"] = dt.dt.month
    X[f"{col}_day"] = dt.dt.day
    X = X.drop(columns=[col])
  else:
    X = pd.get_dummies(X, columns=[col], drop_first=True)

X = pd.get_dummies(X, drop_first=True)
X = X.dropna()
y = y.loc[X.index]

# 3. Делим на 80% обучение (train) и 20% тест (test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Обучаваме два модела за сравнение
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=150, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

