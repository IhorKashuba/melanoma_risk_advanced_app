import streamlit as st
import numpy as np
import cv2
from image_analysis.image_processing import (
    analyze_asymmetry,
    analyze_borders,
    analyze_colors,
    analyze_dimension,
    compare_evolution
)


def abcde_form():
    st.header("🔍 ABCDE-оцінювання родимки")
    st.write("📸 Завантажте зображення родимки для автоматичного аналізу.")

    col1, col2 = st.columns(2)
    with col1:
        uploaded_now = st.file_uploader("Останнє зображення", type=["jpg", "jpeg", "png"], key="now")
    with col2:
        uploaded_before = st.file_uploader("Зображення раніше (необов’язково)", type=["jpg", "jpeg", "png"], key="before")

    answers = {}
    submitted = False

    if uploaded_now is not None:
        file_bytes_now = np.asarray(bytearray(uploaded_now.read()), dtype=np.uint8)
        image_now = cv2.imdecode(file_bytes_now, cv2.IMREAD_COLOR)

        st.image(cv2.cvtColor(image_now, cv2.COLOR_BGR2RGB), caption="Останнє зображення", use_container_width=True)

        st.subheader("🧪 Результати автоматичного аналізу:")
        results = {
            "A – Симетрія": bool(analyze_asymmetry(image_now)),
            "B – Краї": bool(analyze_borders(image_now)),
            "C – Колір": bool(analyze_colors(image_now)),
            "D – Розмір": bool(analyze_dimension(image_now)),
        }

        # Аналіз Evolution, якщо завантажено попереднє зображення
        if uploaded_before is not None:
            file_bytes_before = np.asarray(bytearray(uploaded_before.read()), dtype=np.uint8)
            image_before = cv2.imdecode(file_bytes_before, cv2.IMREAD_COLOR)

            # Масштабування до однакового розміру
            if image_before.shape != image_now.shape:
                image_before = cv2.resize(image_before, (image_now.shape[1], image_now.shape[0]))

            results["E – Зміни з часом"] = bool(compare_evolution(image_before, image_now))

        for label, result in results.items():
            emoji = "✅" if result else "⚠️"
            status = "норма" if result else "підозріло"
            st.write(f"{emoji} **{label}** — {status}")

        return results, None

    # Анкета ручного введення (альтернатива)
    with st.expander("📝 Або заповніть анкету вручну"):
        with st.form("abcde_form_manual"):
            questions = [
                "A – Asymmetry: Чи має родимка асиметричну форму?",
                "B – Border: Чи нерівні або розмиті краї родимки?",
                "C – Color: Чи має родимка декілька кольорів або нерівномірне забарвлення?",
                "D – Diameter: Чи перевищує родимка 6 мм у діаметрі?",
                "E – Evolution: Чи зазнає родимка змін (розмір, форма, колір, відчуття)?",
            ]
            for i, q in enumerate(questions, 1):
                answers[q] = st.radio(q, ["Так", "Ні"], key=f"abcde_q{i}", index=None)

            submitted = st.form_submit_button("Оцінити")

    if not answers:
        return None, None
    return answers, submitted
