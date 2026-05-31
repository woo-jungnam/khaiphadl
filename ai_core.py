import pandas as pd

TARGET_COL = "math_score"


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


def classify_student(predicted_score):
    if predicted_score < 50:
        return "Nguy co rot"
    if predicted_score < 65:
        return "Can cai thien"
    if predicted_score < 80:
        return "Kha"
    return "Gioi"


def build_characteristics(student):
    result = []

    if student.get("reading_score", 100) < 50:
        result.append("Diem doc hieu thap")
    elif student.get("reading_score", 0) >= 80:
        result.append("Kha nang doc hieu tot")

    if student.get("writing_score", 100) < 50:
        result.append("Diem viet thap")
    elif student.get("writing_score", 0) >= 80:
        result.append("Kha nang viet tot")

    if student.get("lunch") == "free/reduced":
        result.append("Thuoc nhom ho tro an trua")

    if student.get("test_preparation_course") == "completed":
        result.append("Da tham gia khoa luyen thi")
    elif "test_preparation_course" in student:
        result.append("Chua tham gia khoa luyen thi")

    return result or ["Khong phat hien dac diem noi bat"]


def build_profile(student, score_feature_cols):
    profile = []

    for col, value in student.items():
        if col == TARGET_COL:
            continue

        if col in score_feature_cols:
            profile.append(f"{col}_grade_{get_grade(value)}")
        else:
            profile.append(f"{col}_{value}")

    return set(profile)


def format_rule_items(items):
    return " & ".join(sorted(str(item) for item in items))


def get_rule_type(rule):
    consequent = format_rule_items(rule["consequents"])
    if "math_score_level_Tot" in consequent:
        return "Diem toan tot"
    if "math_score_level_KhongTot" in consequent:
        return "Diem toan khong tot"
    return "Khac"


def validate_input_columns(df_students, feature_cols):
    required_cols = [
        col
        for col in feature_cols
        if not col.startswith("knowledge_rule_")
    ]
    missing_cols = [col for col in required_cols if col not in df_students.columns]

    if TARGET_COL in df_students.columns:
        df_students = df_students.drop(columns=[TARGET_COL])

    if missing_cols:
        raise ValueError(
            "File upload thieu cac cot dau vao: " + ", ".join(missing_cols)
        )

    return df_students


def predict_batch_student(
    df_students,
    model,
    scaler,
    selected_rules,
    label_encoders,
    feature_cols,
    score_feature_cols,
):
    df_students = normalize_columns(df_students)
    df_students = validate_input_columns(df_students, feature_cols)

    result_rows = []
    grouped_rules = {}
    no_rule_students = []
    risk_students = []

    for idx, row in df_students.iterrows():
        student_data = row.to_dict()
        input_df = pd.DataFrame([student_data])
        profile = build_profile(student_data, score_feature_cols)
        matched_rule_keys = []

        for rule_no, rule in selected_rules.iterrows():
            antecedents = set(rule["antecedents"])
            consequents = set(rule["consequents"])
            is_match = antecedents.issubset(profile)
            rule_feature = f"knowledge_rule_{rule_no}"

            input_df[rule_feature] = int(is_match)

            if not is_match:
                continue

            rule_key = f"rule_{rule_no + 1}"
            matched_rule_keys.append(rule_key)

            if rule_key not in grouped_rules:
                grouped_rules[rule_key] = {
                    "rule_info": {
                        "rule_no": rule_no + 1,
                        "rule_type": get_rule_type(rule),
                        "antecedents": format_rule_items(antecedents),
                        "consequents": format_rule_items(consequents),
                        "confidence": round(rule["confidence"] * 100, 2),
                        "support": round(rule["support"] * 100, 2),
                        "lift": round(rule["lift"], 3),
                        "leverage": round(float(rule.get("leverage", 0)), 5),
                        "conviction": round(float(rule.get("conviction", 0)), 3),
                    },
                    "students": [],
                }

        for col, le in label_encoders.items():
            if col in input_df.columns:
                known_values = dict(zip(le.classes_, le.transform(le.classes_)))
                input_df[col] = input_df[col].map(lambda value: known_values.get(value, 0))

        for col in feature_cols:
            if col not in input_df.columns:
                input_df[col] = 0

        final_input = input_df[feature_cols].copy()
        final_input[feature_cols] = scaler.transform(final_input[feature_cols])
        tree_predictions = [
            tree.predict(final_input.to_numpy())[0]
            for tree in getattr(model, "estimators_", [])
        ]

        predicted_score = round(float(model.predict(final_input)[0]), 2)
        prediction_std = pd.Series(tree_predictions).std() if tree_predictions else 0
        prediction_confidence = round(max(0, min(100, 100 - prediction_std)), 2)
        student_group = classify_student(predicted_score)

        result_data = student_data.copy()
        result_data["student_index"] = idx + 1
        result_data["predicted_math_score"] = predicted_score
        result_data["prediction_confidence"] = prediction_confidence
        result_data["student_group"] = student_group
        result_data["characteristics"] = ", ".join(build_characteristics(student_data))
        result_data["matched_rules"] = ", ".join(matched_rule_keys) or "Khong co"

        result_rows.append(result_data)

        if student_group == "Nguy co rot":
            risk_students.append(result_data)

        if matched_rule_keys:
            for rule_key in matched_rule_keys:
                grouped_rules[rule_key]["students"].append(result_data)
        else:
            no_rule_students.append(result_data)

    result_df = pd.DataFrame(result_rows)
    risk_df = pd.DataFrame(risk_students)
    group_statistics = result_df["student_group"].value_counts().to_dict()

    return result_df, grouped_rules, no_rule_students, risk_df, group_statistics
