import joblib
import pandas as pd
import streamlit as st

from ai_core import predict_batch_student

st.set_page_config(
    page_title="Phan tich diem toan hoc sinh",
    layout="wide",
)


@st.cache_resource
def load_assets():
    model = joblib.load("model/hybrid_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    encoders = joblib.load("model/encoders.pkl")
    rules = joblib.load("model/rules.pkl")
    feature_cols = joblib.load("model/feature_cols.pkl")

    try:
        score_feature_cols = joblib.load("model/score_feature_cols.pkl")
    except FileNotFoundError:
        score_feature_cols = ["reading_score", "writing_score"]

    return model, scaler, encoders, rules, feature_cols, score_feature_cols


model, scaler, encoders, rules, feature_cols, score_feature_cols = load_assets()

st.title("Phan tich va du doan diem toan hoc sinh")
st.write(
    "He thong train tu dataset.csv, dung Apriori de lay 3 luat diem toan tot "
    "va 3 luat diem toan khong tot, sau do dung Random Forest de du doan diem toan."
)

uploaded_file = st.file_uploader(
    "Tai len file CSV khong co cot math score",
    type=["csv"],
)

if uploaded_file is not None:
    df_students = pd.read_csv(uploaded_file)

    st.subheader("Du lieu da tai len")
    st.dataframe(df_students, use_container_width=True)

    if st.button("Thuc hien phan tich", type="primary"):
        try:
            with st.spinner("Dang phan tich du lieu..."):
                (
                    result_df,
                    grouped_rules,
                    no_rule_students,
                    risk_df,
                    group_statistics,
                ) = predict_batch_student(
                    df_students,
                    model,
                    scaler,
                    rules,
                    encoders,
                    feature_cols,
                    score_feature_cols,
                )

            st.success("Phan tich hoan tat")

            st.header("Danh sach hoc sinh va ket qua du doan")
            st.dataframe(result_df, use_container_width=True)

            st.header("Thong ke nhom hoc sinh")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Gioi", group_statistics.get("Gioi", 0))
            col2.metric("Kha", group_statistics.get("Kha", 0))
            col3.metric("Can cai thien", group_statistics.get("Can cai thien", 0))
            col4.metric("Nguy co rot", group_statistics.get("Nguy co rot", 0))
            st.bar_chart(pd.Series(group_statistics))

            st.header("Hoc sinh theo 3 luat diem toan tot va 3 luat khong tot")

            if grouped_rules:
                for rule_key, data in grouped_rules.items():
                    rule_info = data["rule_info"]
                    rule_df = pd.DataFrame(data["students"])

                    with st.expander(
                        f"{rule_key}: {rule_info['rule_type']} - {len(rule_df)} hoc sinh",
                        expanded=True,
                    ):
                        st.markdown(f"**Neu:** `{rule_info['antecedents']}`")
                        st.markdown(f"**Thi:** `{rule_info['consequents']}`")

                        c1, c2, c3, c4, c5 = st.columns(5)
                        c1.metric("Confidence", f"{rule_info['confidence']}%")
                        c2.metric("Support", f"{rule_info['support']}%")
                        c3.metric("Lift", rule_info["lift"])
                        c4.metric("Conviction", rule_info["conviction"])
                        c5.metric("Leverage", rule_info["leverage"])

                        st.dataframe(rule_df, use_container_width=True)
            else:
                st.info("Khong co hoc sinh nao khop voi 6 luat Apriori da chon.")

            st.header("Hoc sinh khong khop luat nao")
            if no_rule_students:
                st.dataframe(pd.DataFrame(no_rule_students), use_container_width=True)
            else:
                st.write("Tat ca hoc sinh deu khop it nhat mot luat.")

            st.header("Hoc sinh co nguy co rot theo Random Forest")
            if not risk_df.empty:
                st.dataframe(
                    risk_df.sort_values("predicted_math_score"),
                    use_container_width=True,
                )
            else:
                st.write("Khong phat hien hoc sinh co nguy co rot.")

            csv = result_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Tai xuong ket qua",
                data=csv,
                file_name="ket_qua_phan_tich.csv",
                mime="text/csv",
            )

        except Exception as ex:
            st.error(f"Loi xu ly du lieu: {ex}")
