import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
target = 'yield_t_ha'

X = train.drop(columns=[target]).copy()
X_test = test[X.columns].copy()
y = np.log1p(train[target])

num_cols = X.select_dtypes(include='number').columns.tolist()
cat_cols = [col for col in X.columns if col not in num_cols]

for df in [X, X_test]:
    df[cat_cols] = df[cat_cols].astype('string').fillna('missing').astype(str)
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)


def base_predict(X_tr, y_tr, X_pred):
    cat = CatBoostRegressor(
        iterations=2000,
        depth=8,
        learning_rate=0.07,
        random_seed=43,
        verbose=False
    )
    cat.fit(X_tr, y_tr, cat_features=cat_cols)
    preprocessing = ColumnTransformer([
        ('num', make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler()
        ), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ])
    ridge = make_pipeline(
        preprocessing,
        Ridge(alpha=1.0, solver='lsqr')
    )
    ridge.fit(X_tr, y_tr)
    return np.column_stack([
        cat.predict(X_pred),
        ridge.predict(X_pred)
    ])


def stack_predict(X_tr, y_tr, X_pred):
    oof = np.zeros((len(X_tr), 2))
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr, val) in enumerate(kfold.split(X_tr), start=1):
        oof[val] = base_predict(
            X_tr.iloc[tr],
            y_tr.iloc[tr],
            X_tr.iloc[val]
        )
        print(f'OOF fold {fold}/5 completed')

    meta = Ridge(alpha=1.0)
    meta.fit(oof, y_tr)
    print('CatBoost weight:', meta.coef_[0])
    print('Ridge weight:', meta.coef_[1])
    base = base_predict(X_tr, y_tr, X_pred)
    return meta.predict(base), base[:, 0], base[:, 1]


def score(y_true, pred):
    rmsle = np.sqrt(
        mean_squared_error(y_true, pred.clip(min=0))
    )
    return 100 * (1 - np.log1p(rmsle))


X_tr, X_val, y_tr, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


stack_pred, cat_pred, ridge_pred = stack_predict(X_tr, y_tr, X_val)

print('\nValidation results:')
print('CatBoost:', score(y_val, cat_pred))
print('Ridge:   ', score(y_val, ridge_pred))
print('Stacking:', score(y_val, stack_pred))


predictions, _, _ = stack_predict(X, y, X_test)
predictions = np.expm1(predictions).clip(min=0)

submission = pd.DataFrame({target: predictions})
submission.to_csv('final_sub.csv', index=False)

submission.head()
