import os
import warnings

import joblib
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

MODEL_DIR = "model"
DATASET_PATH = "dataset.csv"
TARGET_COL = "math_score"
GOOD_TARGET = "math_score_level_Tot"
BAD_TARGET = "math_score_level_KhongTot"
TOP_RULES_PER_GROUP = 3

os.makedirs(MODEL_DIR, exist_ok=True)


def normalize_columns(df):
    df = df.copy()
    df.columns = [
        c.strip().replace(" ", "_").replace("/", "_").lower()
        for c in df.columns
    ]
    return df.loc[:, ~df.columns.str.contains("^unnamed|^id")]


def get_grade(score):
    if score >= 80:
        return "Gioi"
    if score >= 65:
        return "Kha"
    if score >= 50:
        return "TrungBinh"
    return "Yeu"


def get_math_level(score):
    return "Tot" if score >= 65 else "KhongTot"


def build_profile(row, score_feature_cols):
    profile = []

    for col, value in row.items():
        if col == TARGET_COL:
            continue

        if col in score_feature_cols:
            profile.append(f"{col}_grade_{get_grade(value)}")
        else:
            profile.append(f"{col}_{value}")

    return set(profile)


def filter_target_rules(rules, target_item):
    return rules[
        rules["consequents"].apply(lambda items: set(items) == {target_item})
        & rules["antecedents"].apply(
            lambda items: not any(str(item).startswith("math_score") for item in items)
        )
    ].sort_values(
        by=["confidence", "lift", "support"],
        ascending=False,
    )


def add_rule_features(df_target, selected_rules, score_feature_cols):
    df_out = df_target.copy()

    for rule_no, rule in selected_rules.iterrows():
        antecedents = set(rule["antecedents"])
        rule_name = f"knowledge_rule_{rule_no}"

        df_out[rule_name] = df_out.apply(
            lambda row: int(antecedents.issubset(build_profile(row, score_feature_cols))),
            axis=1,
        )

    return df_out


df_raw = normalize_columns(pd.read_csv(DATASET_PATH))

if TARGET_COL not in df_raw.columns:
    raise ValueError(f"Dataset phai co cot {TARGET_COL}")

score_feature_cols = [
    col
    for col in df_raw.columns
    if "score" in col and col != TARGET_COL
]

df_train, df_test = train_test_split(
    df_raw,
    test_size=0.2,
    random_state=42,
)

# =========================
# Apriori: chi dung dac diem dau vao lam ve trai,
# ve phai la nhom diem toan Tot/KhongTot.
# =========================
df_mining = df_train.copy()

for col in score_feature_cols:
    df_mining[f"{col}_grade"] = df_mining[col].apply(get_grade)

df_mining["math_score_level"] = df_mining[TARGET_COL].apply(get_math_level)

categorical_cols = df_raw.select_dtypes(include=["object"]).columns.tolist()
mining_cols = categorical_cols + [
    f"{col}_grade" for col in score_feature_cols
] + [
    "math_score_level"
]

df_binary = pd.get_dummies(df_mining[mining_cols]).astype(bool)
frequent_sets = apriori(df_binary, min_support=0.05, use_colnames=True)

rules = association_rules(
    frequent_sets,
    metric="confidence",
    min_threshold=0.45,
)

all_rules = rules.sort_values(
    by=["confidence", "lift", "support"],
    ascending=False,
)

good_rules = filter_target_rules(all_rules, GOOD_TARGET).head(TOP_RULES_PER_GROUP)
bad_rules = filter_target_rules(all_rules, BAD_TARGET).head(TOP_RULES_PER_GROUP)

selected_rules = pd.concat([good_rules, bad_rules], ignore_index=True)

if len(good_rules) < TOP_RULES_PER_GROUP or len(bad_rules) < TOP_RULES_PER_GROUP:
    print("Canh bao: so luat tim duoc chua du 3 luat tot va 3 luat khong tot.")

print("\n====================")
print("THONG KE LUAT APRIORI")
print("====================")
print("Tong so luat:", len(all_rules))
print("Luat diem toan tot:", len(good_rules))
print("Luat diem toan khong tot:", len(bad_rules))
print("Tong luat su dung:", len(selected_rules))

df_ml_train = add_rule_features(df_train, selected_rules, score_feature_cols)
df_ml_test = add_rule_features(df_test, selected_rules, score_feature_cols)

label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df_ml_train[col] = le.fit_transform(df_ml_train[col])
    known_values = dict(zip(le.classes_, le.transform(le.classes_)))
    df_ml_test[col] = df_ml_test[col].map(lambda value: known_values.get(value, 0))
    label_encoders[col] = le

feature_cols = [col for col in df_ml_train.columns if col != TARGET_COL]

X_train = df_ml_train[feature_cols].copy()
y_train = df_ml_train[TARGET_COL]
X_test = df_ml_test[feature_cols].copy()
y_test = df_ml_test[TARGET_COL]

scaler = StandardScaler()
X_train[feature_cols] = scaler.fit_transform(X_train[feature_cols])
X_test[feature_cols] = scaler.transform(X_test[feature_cols])

# =====================================================================
# THAY ĐỔI CẤU HÌNH: ĐIỀU CHỈNH THAM SỐ CHỐNG OVERFITTING
# =====================================================================
model = RandomForestRegressor(
    n_estimators=100,       # Giảm xuống 100 cây (do đồ thị bão hòa sớm, tiết kiệm tài nguyên)
    max_depth=8,            # Khống chế độ sâu tối đa nhằm giảm bớt tính "học vẹt" dữ liệu huấn luyện
    min_samples_leaf=3,     # Yêu cầu tối thiểu 3 mẫu ở mỗi nút lá để triệt tiêu các nhiễu cục bộ
    random_state=42,
)

model.fit(X_train, y_train)

print("\nDANH GIA RANDOM FOREST (SAU KHI TOI UU)")
train_r2 = model.score(X_train, y_train)
test_r2 = model.score(X_test, y_test)
print("Train R2:", round(train_r2, 4))
print("Test R2:", round(test_r2, 4))


# =====================================================================
# PHẦN ĐỒ THỊ ĐÁNH GIÁ 3 THÀNH PHẦN
# =====================================================================
print("\n==================================================")
print("DANG SINH BIEU DO DANH GIA CHI TIET CHO MODEL...")
print("==================================================")

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 6))

# --- ĐỒ THỊ A: QUÁ TRÌNH HỌC TỪNG BƯỚC (LEARNING CURVE) ---
preds_train = np.zeros((len(X_train), len(model.estimators_)))
preds_test = np.zeros((len(X_test), len(model.estimators_)))

for i, estimator in enumerate(model.estimators_):
    preds_train[:, i] = estimator.predict(X_train)
    preds_test[:, i] = estimator.predict(X_test)

cum_preds_train = np.cumsum(preds_train, axis=1) / np.arange(1, len(model.estimators_) + 1)
cum_preds_test = np.cumsum(preds_test, axis=1) / np.arange(1, len(model.estimators_) + 1)

mse_train = [mean_squared_error(y_train, cum_preds_train[:, i]) for i in range(len(model.estimators_))]
mse_test = [mean_squared_error(y_test, cum_preds_test[:, i]) for i in range(len(model.estimators_))]

ax1.plot(range(1, len(model.estimators_) + 1), mse_train, label=f'Train MSE ({mse_train[-1]:.2f})', color='#1f77b4', linewidth=2.5)
ax1.plot(range(1, len(model.estimators_) + 1), mse_test, label=f'Test MSE ({mse_test[-1]:.2f})', color='#ff7f0e', linewidth=2.5)
ax1.set_xlabel('So luong cay trong rung (Number of Trees)', fontsize=11)
ax1.set_ylabel('Sai so binh phuong trung binh (MSE)', fontsize=11)
ax1.set_title('A. Qua trinh hoi tu cua mo hinh', fontsize=13, fontweight='bold')
ax1.legend(fontsize=10, loc='upper right')
ax1.grid(True, linestyle='--', alpha=0.6)

# --- ĐỒ THỊ B: ĐỐI CHIẾU THỰC TẾ VS DỰ ĐOÁN (ACTUAL VS PREDICTED) ---
y_pred_test = model.predict(X_test)
ax2.scatter(y_test, y_pred_test, alpha=0.6, color='#2ca02c', edgecolors='k', s=45, label='Du lieu kiem thu (Test data)')

min_val = min(min(y_test), min(y_pred_test))
max_val = max(max(y_test), max(y_pred_test))
ax2.plot([min_val, max_val], [min_val, max_val], '--', color='#d62728', linewidth=2, label='Duong du doan ly tuong')

ax2.set_xlabel('Diem Toan Thuc Te (Actual Score)', fontsize=11)
ax2.set_ylabel('Diem Toan Du Doan (Predicted Score)', fontsize=11)
ax2.set_title(f'B. Do phan tan (Test R2 = {test_r2:.4f})', fontsize=13, fontweight='bold')
ax2.legend(fontsize=10, loc='upper left')
ax2.grid(True, linestyle='--', alpha=0.6)

# --- ĐỒ THỊ C: TẦM QUAN TRỌNG CỦA ĐẶC TRƯNG & LUẬT (FEATURE IMPORTANCE) ---
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]
top_k = min(10, len(feature_cols))
top_indices = indices[:top_k]

ax3.barh(range(top_k), importances[top_indices], color='#8c564b', align='center', alpha=0.8, edgecolor='k')
ax3.set_yticks(range(top_k))
ax3.set_yticklabels([feature_cols[j] for j in top_indices], fontsize=10)
ax3.invert_yaxis()
ax3.set_xlabel('Muc do dong gop (Relative Importance)', fontsize=11)
ax3.set_title('C. Do quan trong cua Dac trung & Luat', fontsize=13, fontweight='bold')
ax3.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
detailed_plot_path = f"{MODEL_DIR}/model_evaluation_detailed.png"
plt.savefig(detailed_plot_path, dpi=150)
plt.close()

print(f"-> Da update va luu Dashboard danh gia tai: {detailed_plot_path}")


# =========================
# Lưu trữ các file mô hình ban đầu
# =========================
joblib.dump(model, f"{MODEL_DIR}/hybrid_model.pkl")
joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
joblib.dump(label_encoders, f"{MODEL_DIR}/encoders.pkl")
joblib.dump(selected_rules, f"{MODEL_DIR}/rules.pkl")
joblib.dump(feature_cols, f"{MODEL_DIR}/feature_cols.pkl")
joblib.dump(all_rules, f"{MODEL_DIR}/all_rules.pkl")
joblib.dump(good_rules, f"{MODEL_DIR}/excellent_rules.pkl")
joblib.dump(bad_rules, f"{MODEL_DIR}/risk_rules.pkl")
joblib.dump(score_feature_cols, f"{MODEL_DIR}/score_feature_cols.pkl")

print("\nDa luu mo hinh thanh cong.")