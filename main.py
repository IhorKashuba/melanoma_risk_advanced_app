import streamlit as st
from forms.risk_factors import risk_factors_form
from forms.transformation_signs import transformation_signs_form
from forms.abcde_form import abcde_form
from utils.recommendations import (
    get_risk_recommendations,
    get_transformation_recommendations,
    get_abcde_recommendations,
)
from utils.interpretation import (
    interpret_risk_factors,
    interpret_transformation_score,
    interpret_abcde_score,
    interpret_hybrid_score,
)
from utils.hybrid_engine import create_hybrid_feature_vector
from utils.ml_model import predict_risk_ml

st.set_page_config(page_title="Оцінка ризику меланоми", page_icon="🔬")
st.title("🔬 Онлайн-оцінка ризику меланоми")

# Створення вкладок
tabs = st.tabs([
    "🔢 Оцінка факторів ризику",
    "🧬 Ознаки злоякісної трансформації ",
    "🔍 Оцінка за шкалою ABCDE",
    "🧠 Гібридний висновок"
])


def get_risk_level_color(score):
    return "success" if score <= 4 else "warning" if score <= 8 else "error"


def get_transformation_level_color(score):
    return "success" if score <= 2 else "warning" if score <= 4 else "error"


def get_abcde_level_color(score):
    return "success" if score <= 1 else "warning" if score <= 3 else "error"


def get_hybrid_level_color(pred_class):
    return "success" if pred_class == 0 else "warning" if pred_class == 1 else "error"


# Вкладка 1: Ризик-фактори
with tabs[0]:
    answers, submitted = risk_factors_form()
    if submitted:
        if None in answers.values():
            st.error("⚠️ Будь ласка, дайте відповідь на всі запитання перед оцінкою.")
        else:
            st.session_state['risk_answers'] = answers
            score = sum(1 for answer in answers.values() if answer == "Так")
            st.markdown(f"📊 **Ваш результат: {score} «Так»**")
            level = interpret_risk_factors(score)
            color = get_risk_level_color(score)
            getattr(st, color)(f"🔍 **Рівень ризику: {level}**")
            st.markdown("📌 **Рекомендації:**")
            st.markdown(get_risk_recommendations(score))
    elif answers and None not in answers.values():
        st.session_state['risk_answers'] = answers

# Вкладка 2: Ознаки трансформації
with tabs[1]:
    answers2, submitted2 = transformation_signs_form()
    if submitted2:
        if None in answers2.values():
            st.error("⚠️ Будь ласка, дайте відповідь на всі запитання перед оцінкою.")
        else:
            st.session_state['transformation_answers'] = answers2
            score2 = sum(1 for answer in answers2.values() if answer == "Так")
            st.markdown(f"📊 **Ваш результат: {score2} «Так»**")
            level2 = interpret_transformation_score(score2)
            color2 = get_transformation_level_color(score2)
            getattr(st, color2)(f"🔍 **Рівень ризику: {level2}**")
            st.markdown("📌 **Рекомендації:**")
            st.markdown(get_transformation_recommendations(score2))
    elif answers2 and None not in answers2.values():
        st.session_state['transformation_answers'] = answers2

# Вкладка 3: ABCDE (Автоматична або Ручна)
with tabs[2]:
    answers3, submitted3 = abcde_form()
    if answers3 is not None:
        # Визначаємо, чи це ручна анкета (містить "Так"/"Ні") чи фотоаналіз (містить True/False)
        is_manual_form = any(v in ["Так", "Ні", None] for v in answers3.values())

        if is_manual_form:
            if submitted3:
                if None in answers3.values():
                    st.error("⚠️ Будь ласка, дайте відповідь на всі запитання перед оцінкою.")
                else:
                    st.session_state['abcde_answers'] = answers3
                    score3 = sum(1 for answer in answers3.values() if answer == "Так")
                    st.markdown(f"📊 **Позитивних критеріїв ABCDE:** {score3}")
                    level3 = interpret_abcde_score(score3)
                    color3 = get_abcde_level_color(score3)
                    getattr(st, color3)(f"🔍 **Рівень за шкалою ABCDE: {level3}**")
            if None not in answers3.values():
                st.session_state['abcde_answers'] = answers3
        else:
            # Якщо завантажено фото — результати готові миттєво, фіксуємо їх без кнопки сабміту
            st.session_state['abcde_answers'] = answers3
            score3 = sum(1 for result in answers3.values() if result is False)
            st.markdown(f"📊 **Автоматично виявлено підозрілих ознак ABCDE:** {score3}")
            level3 = interpret_abcde_score(score3)
            color3 = get_abcde_level_color(score3)
            getattr(st, color3)(f"🔍 **Рівень за шкалою ABCDE: {level3}**")

# Вкладка 4: Гібридний висновок
with tabs[3]:
    st.header("🧠 Підсумковий гібридний висновок (ML Аналіз)")
    st.write(
        "Система інтегрує результати комп'ютерного зору та обох клінічних опитувальників для фінальної класифікації.")

    if st.button("Згенерувати гібридний висновок", type="primary"):
        # Перевірка наявності збережених даних у сесії (ABCDE тепер суворо обов'язкове)
        if 'risk_answers' not in st.session_state:
            st.error(
                "⚠️ Відсутні дані: Будь ласка, повністю заповніть та оцініть анкету 'Оцінка факторів ризику' (вкладка 1).")
        elif 'transformation_answers' not in st.session_state:
            st.error(
                "⚠️ Відсутні дані: Будь ласка, повністю заповніть та оцініть анкету 'Ознаки злоякісної трансформації' (вкладка 2).")
        elif 'abcde_answers' not in st.session_state:
            st.error(
                "⚠️ Відсутні дані: Будь ласка, виконайте оцінювання родимки за шкалою ABCDE (вкладка 3: завантажте фото або заповніть анкету вручну).")
        else:
            # Витягуємо перевірені дані з глобальної сесії
            saved_risk = st.session_state['risk_answers']
            saved_trans = st.session_state['transformation_answers']
            saved_abcde = st.session_state['abcde_answers']

            # Робастна конвертація даних ABCDE (уніфікація фото + анкети)
            abcde_vals = []
            for val in saved_abcde.values():
                if isinstance(val, bool):
                    abcde_vals.append(val)  # Якщо фото, там уже лежить True/False
                elif val == "Так":
                    abcde_vals.append(False)  # "Так" в анкеті означає наявність аномалії (підозріло)
                elif val == "Ні":
                    abcde_vals.append(True)  # "Ні" означає норму

            # Захисна падінгація вектора до 5 елементів (на випадок відсутності критерію E)
            while len(abcde_vals) < 5:
                abcde_vals.append(True)

            # Формування єдиного 30-вимірного вектора ознак
            feature_vector = create_hybrid_feature_vector(
                abcde_results=abcde_vals,
                risk_answers=saved_risk,
                transformation_answers=saved_trans
            )

            # Класифікація ансамблем моделей Random Forest
            pred_class, probabilities = predict_risk_ml(feature_vector)

            st.subheader("📊 Результати машинного навчання:")
            col1, col2, col3 = st.columns(3)
            col1.metric("Низький ризик", f"{probabilities[0] * 100:.1f}%")
            col2.metric("Помірний ризик", f"{probabilities[1] * 100:.1f}%")
            col3.metric("Високий ризик", f"{probabilities[2] * 100:.1f}%")

            st.divider()

            # Динамічне виведення результату
            level_hybrid = interpret_hybrid_score(pred_class)
            color_hybrid = get_hybrid_level_color(pred_class)
            getattr(st, color_hybrid)(f"🔍 **Гібридний висновок:** {level_hybrid}")