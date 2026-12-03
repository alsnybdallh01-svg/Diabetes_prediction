
# ======================================================
# University: Al-Saeeda University
# Major: Information Technology
# Student: Bayan Al-Sanai
# Project: Diabetes Prediction System
# Supervisor: Dr. 
# ======================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ============ 1. اعداد الصفحة ============
st.set_page_config(page_title="Diabetes Prediction System", page_icon="🩺", layout="wide")

# ============ 2. القائمة الجانبية ============
st.sidebar.title("🩺 نظام التنبؤ بالسكر")
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2966/2966482.png", width=100)
menu = st.sidebar.radio("اختر الصفحة:", ["🏠 الرئيسية", "📊 تحليل البيانات", "🤖 التنبؤ", "ℹ️ عن المشروع"])
st.sidebar.write("---")
st.sidebar.write("**الطالبة:** Bayan Al-Sanai")
st.sidebar.write("**الجامعة:** Al-Saeeda University")
st.sidebar.write("**التخصص:** Information Technology")

# ============ 3. تحميل البيانات وتدريب الموديل ============
@st.cache_data
def load_data():
    data = pd.read_csv("diabetes.csv")
    return data

data = load_data()
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

# ============ 4. الصفحة الرئيسية ============
if menu == "🏠 الرئيسية":
    st.title("🩺 نظام التنبؤ بمرض السكر")
    st.write("### مرحباً بك في نظام التنبؤ المبكر بمرض السكر باستخدام الذكاء الاصطناعي")
    st.write("هذا النظام يساعد الأطباء في التنبؤ المبكر باحتمالية إصابة المريض بمرض السكر بناءً على بياناته الصحية.")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("عدد المرضى", len(data))
    col2.metric("عدد المصابين", int(data["Outcome"].sum()))
    col3.metric("عدد السليمين", int((data["Outcome"]==0).sum()))
    col4.metric("دقة النظام", f"{acc*100:.1f}%")

    st.write("---")
    st.subheader("💡 كيف يعمل النظام؟")
    st.write("1. يدخل الطبيب بيانات المريض (السكر، الضغط، العمر، الوزن...)")
    st.write("2. يقوم النظام بتحليل البيانات باستخدام خوارزمية Random Forest")
    st.write("3. تظهر النتيجة فوراً: مصاب أو غير مصاب مع نصائح طبية")
    
    st.write("---")
    st.subheader("📋 عينة من البيانات")
    st.dataframe(data.head(10), use_container_width=True)

# ============ 5. صفحة تحليل البيانات ============
elif menu == "📊 تحليل البيانات":
    st.title("📊 تحليل البيانات")
    st.write("تحليل شامل لبيانات 768 مريض")

    st.subheader("عدد المصابين مقابل السليمين")
    fig, ax = plt.subplots()
    sns.countplot(x="Outcome", data=data, ax=ax, palette="Set2")
    ax.set_xticklabels(["سليم", "مصاب"])
    st.pyplot(fig)

    st.subheader("توزيع السكر عند المرضى")
    fig2, ax2 = plt.subplots()
    sns.histplot(data=data, x="Glucose", hue="Outcome", kde=True, ax=ax2)
    st.pyplot(fig2)

    st.subheader("أهم العوامل المؤثرة")
    importance = pd.DataFrame({"العامل": X.columns, "الأهمية": model.feature_importances_}).sort_values("الأهمية", ascending=False)
    st.bar_chart(importance.set_index("العامل"))

    st.subheader("إحصائيات البيانات")
    st.write(data.describe())

# ============ 6. صفحة التنبؤ ============
elif menu == "🤖 التنبؤ":
    st.title("🤖 التنبؤ لمريض جديد")
    st.write("ادخل بيانات المريض بدقة ثم اضغط زر التنبؤ")

    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.slider("عدد مرات الحمل", 0, 20, 1)
        glucose = st.slider("السكر Glucose", 0, 300, 120)
        blood_pressure = st.slider("ضغط الدم Blood Pressure", 0, 200, 70)
        skin = st.slider("سماكة الجلد Skin Thickness", 0, 100, 20)
    with col2:
        insulin = st.slider("الانسولين Insulin", 0, 900, 80)
        bmi = st.slider("مؤشر كتلة الجسم BMI", 0.0, 70.0, 25.0)
        dpf = st.slider("تاريخ العائلة DPF", 0.0, 3.0, 0.5)
        age = st.slider("العمر Age", 1, 120, 30)

    st.write("---")
    if st.button("🔍 توقع النتيجة الآن", use_container_width=True):
        patient = np.array([[pregnancies, glucose, blood_pressure, skin, insulin, bmi, dpf, age]])
        result = model.predict(patient)[0]
        proba = model.predict_proba(patient)[0]

        if result == 1:
            st.error(f"### ⚠️ النتيجة: مصاب بالسكر Diabetic")
            st.write(f"**نسبة الاحتمال:** {proba[1]*100:.1f}%")
            st.write("**النصائح:**")
            st.write("- مراجعة الطبيب فوراً")
            st.write("- عمل فحص سكر تراكمي")
            st.write("- تقليل السكريات والنشويات")
            st.write("- ممارسة الرياضة يومياً")
        else:
            st.success(f"### ✅ النتيجة: غير مصاب Non-Diabetic")
            st.write(f"**نسبة الاحتمال:** {proba[0]*100:.1f}%")
            st.write("**النصائح:**")
            st.write("- حافظ على وزنك الصحي")
            st.write("- مارس الرياضة بانتظام")
            st.write("- اعمل فحص دوري كل 6 شهور")

    st.write("---")
    st.subheader("📈 أداء الموديل")
    st.write(f"**الدقة Accuracy:** {acc*100:.1f}%")
    st.write("**تقرير التصنيف:**")
    st.text(classification_report(y_test, y_pred))

# ============ 7. صفحة عن المشروع ============
else:
    st.title("ℹ️ عن المشروع")
    st.write(""**"
