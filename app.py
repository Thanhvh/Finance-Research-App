import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Cấu hình giao diện
st.set_page_config(page_title="Phân tích Rủi ro Tài chính - TS. Vũ Hữu Thành", layout="wide")
st.title("📊 Công cụ Phân tích Kinh tế lượng (Dữ liệu Bảng)")

# 1. Tải dữ liệu
# Use absolute path/default if not uploaded, but UI requires upload.
uploaded_file = st.sidebar.file_uploader("Tải file data_final.csv lên đây", type=["csv"])

# Add a demo load button or default load for convenience if the file exists locally
import os
default_file_path = "data_final.csv"
if uploaded_file is None and os.path.exists(default_file_path):
    st.sidebar.info(f"Đã tìm thấy file mặc định: {default_file_path}")
    if st.sidebar.button("Sử dụng file mặc định"):
        uploaded_file = default_file_path

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("Đã tải dữ liệu thành công!")

    # Tab phân chia các công đoạn
    tab1, tab2, tab3 = st.tabs(["Thống kê mô tả", "Ma trận tương quan", "Mô hình hồi quy"])

    with tab1:
        st.header(" (i) Thống kê mô tả")
        # Adapted defaults for available data
        default_cols = [c for c in ['GROWTH', 'RDIV', 'UDIV', 'SIZE', 'LEV'] if c in df.columns]
        if not default_cols:
            default_cols = df.columns[:5].tolist()
            
        selected_vars = st.multiselect("Chọn các biến để mô tả:", df.columns.tolist(), 
                                      default=default_cols)
        if selected_vars:
            desc = df[selected_vars].describe().T
            st.dataframe(desc.style.highlight_max(axis=0))

    with tab2:
        st.header(" (ii) Ma trận tương quan & Đa cộng tuyến")
        corr_vars = st.multiselect("Chọn biến tính tương quan:", df.columns.tolist(), default=selected_vars)
        if len(corr_vars) > 1:
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(df[corr_vars].corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
            st.pyplot(fig)
            
            # Tính VIF
            st.subheader("Hệ số VIF (Kiểm tra Đa cộng tuyến)")
            X_vif = df[corr_vars].dropna()
            # VIF requires numeric data only
            X_vif = X_vif.select_dtypes(include=['float64', 'int64'])
            
            if not X_vif.empty:
                vif_data = pd.DataFrame()
                vif_data["Variable"] = X_vif.columns
                vif_data["VIF"] = [variance_inflation_factor(X_vif.values, i) for i in range(len(X_vif.columns))]
                st.table(vif_data)
            else:
                st.warning("Không đủ dữ liệu số để tính VIF.")

    with tab3:
        st.header(" (iii) Phân tích Hồi quy OLS/Fixed Effects")
        
        # Default Y index
        default_y_index = 0
        if 'GROWTH' in df.columns:
            default_y_index = df.columns.get_loc('GROWTH')
            
        y_var = st.selectbox("Chọn biến phụ thuộc (y):", df.columns.tolist(), index=default_y_index)
        
        # Default X
        default_x = [c for c in ['RDIV', 'UDIV', 'SIZE', 'LEV'] if c in df.columns]
        
        x_vars = st.multiselect("Chọn các biến độc lập (x):", df.columns.tolist(), default=default_x)
        
        if y_var and x_vars:
            # Chuẩn bị dữ liệu hồi quy OLS minh họa
            reg_data = df[[y_var] + x_vars].dropna()
            X = sm.add_constant(reg_data[x_vars])
            y = reg_data[y_var]
            
            model = sm.OLS(y, X).fit()
            
            st.subheader("Kết quả hồi quy OLS")
            st.text(model.summary())
            
            # Biểu đồ minh họa quan hệ giữa x chính và y
            st.subheader(f"Mối quan hệ giữa {x_vars[0]} và {y_var}")
            fig2, ax2 = plt.subplots()
            sns.regplot(x=x_vars[0], y=y_var, data=reg_data, ax=ax2, line_kws={"color": "red"})
            st.pyplot(fig2)
else:
    st.info("Vui lòng tải file dữ liệu lên để bắt đầu.")
