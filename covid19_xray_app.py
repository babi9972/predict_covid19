import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

# -------------------------------
# تنظیمات Streamlit
# -------------------------------
st.set_page_config(page_title="COVID-19 X-ray Classifier", layout="wide")
st.title("🩺 COVID-19 X-ray Classification")
st.markdown("تشخیص کرونا")

# -------------------------------
# بارگذاری مدل
# -------------------------------
@st.cache_resource(show_spinner=True)
def load_covid_model(model_path='covid198.keras'):
    model = load_model(model_path)
    return model

model = load_covid_model()

# -------------------------------
# استخراج کلاس‌ها از خود مدل (ترتیب درست)
# -------------------------------
# اگر هنگام آموزش از generator استفاده شده:
try:
    import pickle
    with open('class_indices.pkl', 'rb') as f:  # فایل ذخیره شده کلاس‌ها هنگام آموزش
        class_indices = pickle.load(f)
    class_labels = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]
except:
    # اگر فایل موجود نبود، دستی تعریف می‌کنیم
    class_labels = ['Normal', 'Covid-19']

# -------------------------------
# آپلود تصویر
# -------------------------------
uploaded_file = st.file_uploader("تصویر خود را آپلود کنید", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='تصویر آپلود شده', use_column_width=True)

    # پیش‌پردازش تصویر
    IMG_HEIGHT, IMG_WIDTH = 224, 224
    img_resized = img.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    # -------------------------------
    # پیش‌بینی
    # -------------------------------
    with st.spinner('در حال پیش‌بینی...'):
        pred_probs = model.predict(img_array)[0]

        # اطمینان از همخوانی طول
        if len(pred_probs) != len(class_labels):
            st.error(f"خطا: تعداد احتمالات ({len(pred_probs)}) با تعداد کلاس‌ها ({len(class_labels)}) مطابقت ندارد.")
        else:
            # کلاس با بیشترین احتمال
            pred_class = class_labels[np.argmax(pred_probs)]
            st.subheader("📊 نتیجه پیش‌بینی")
            st.write(f"**کلاس پیش‌بینی شده:** {pred_class}")

            # رسم نمودار احتمال با Matplotlib
            fig, ax = plt.subplots()
            ax.bar(class_labels, pred_probs, color='skyblue')
            ax.set_ylabel("Probability")
            ax.set_ylim(0, 1)
            st.pyplot(fig)

# -------------------------------
# نمایش گزارش آماری و ماتریس درهم‌ریختگی
# -------------------------------
if st.checkbox("📋 نمایش گزارش آماری و ماتریس درهم‌ریختگی"):
    DATA_DIR = r'xray_dataset_covid19'
    IMG_HEIGHT, IMG_WIDTH = 224, 224
    test_images, test_labels = [], []

    for idx, class_name in enumerate(class_labels):
        class_dir = os.path.join(DATA_DIR, class_name)
        for img_file in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_file)
            img_obj = Image.open(img_path).convert('RGB').resize((IMG_WIDTH, IMG_HEIGHT))
            img_array = image.img_to_array(img_obj)/255.0
            test_images.append(img_array)
            test_labels.append(idx)

    X_test = np.array(test_images)
    y_true = np.array(test_labels)

    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # گزارش آماری
    from sklearn.metrics import classification_report, confusion_matrix
    st.text("📄 گزارش آماری مدل:")
    report = classification_report(y_true, y_pred, target_names=class_labels)
    st.text(report)

    # ماتریس درهم‌ریختگی
    cm = confusion_matrix(y_true, y_pred)
    fig2, ax2 = plt.subplots()
    im = ax2.imshow(cm, cmap='Blues')

    ax2.set_xticks(np.arange(len(class_labels)))
    ax2.set_yticks(np.arange(len(class_labels)))
    ax2.set_xticklabels(class_labels)
    ax2.set_yticklabels(class_labels)

    # اضافه کردن مقادیر داخل خانه‌ها
    for i in range(len(class_labels)):
        for j in range(len(class_labels)):
            text = ax2.text(j, i, cm[i, j], ha="center", va="center", color="black")

    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('True')
    ax2.set_title('Confusion Matrix')
    st.pyplot(fig2)
    
    

