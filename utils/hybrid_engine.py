import numpy as np


def create_hybrid_feature_vector(abcde_results=None, risk_answers=None, transformation_answers=None):
    """
    Збирає результати аналізу зображень та клінічних опитувальників
    у єдиний числовий вектор ознак (Feature Vector) розмірністю 30.

    :param abcde_results: list – список із 5 булевих значень (True=норма, False=підозріло)
    :param risk_answers: dict – відповіді на анкету факторів ризику ("Так"/"Ні")
    :param transformation_answers: dict – відповіді на анкету ознак трансформації ("Так"/"Ні")
    :return: numpy.ndarray – 30-вимірний вектор ознак типу float32
    """

    # 1. Обробка візуальних ознак ABCDE (5 ознак)
    # Оскільки у вихідному коді False = підозріло, ми інвертуємо логіку:
    # 1 — ознака присутня (небезпека), 0 — норма.
    if abcde_results is not None:
        abcde_vector = [1 if res is False else 0 for res in abcde_results]
    else:
        abcde_vector = [0] * 5

    # 2. Обробка факторів ризику (15 запитань)
    if risk_answers is not None:
        risk_vector = [1 if val == "Так" else 0 for val in risk_answers.values()]
    else:
        risk_vector = [0] * 15

    # 3. Обробка ознак трансформації (10 запитань)
    if transformation_answers is not None:
        trans_vector = [1 if val == "Так" else 0 for val in transformation_answers.values()]
    else:
        trans_vector = [0] * 10

    # Конкатенація у єдиний вектор
    hybrid_vector = abcde_vector + risk_vector + trans_vector

    return np.array(hybrid_vector, dtype=np.float32)


def calculate_preliminary_hybrid_score(feature_vector):
    """
    Емпірична зважена система оцінювання ризику (Клінічний алгоритм)
    діє як бекап та інтерпретатор до інтеграції повноцінної ML-моделі.

    Ваги:
    - Ознаки трансформації (динаміка) мають найвищий пріоритет (вага 3.0)
    - Візуальні критерії ABCDE мають високий пріоритет (вага 2.0)
    - Фактори ризику є базовим фоном (вага 0.5)
    """
    abcde_part = feature_vector[0:5]
    risk_part = feature_vector[5:20]
    trans_part = feature_vector[20:30]

    # Обчислення зваженого показника
    weighted_score = (np.sum(abcde_part) * 2.0) + (np.sum(risk_part) * 0.5) + (np.sum(trans_part) * 3.0)

    # Визначення інтегрованого рівня ризику
    # Максимальний можливий бал: (5*2) + (15*0.5) + (10*3) = 10 + 7.5 + 30 = 47.5
    if weighted_score <= 6.0:
        level = "🟢 Низький (Гібридний аналіз: рекомендовано плановий огляд)"
    elif 6.5 <= weighted_score <= 15.0:
        level = "🟠 Помірний (Гібридний аналіз: рекомендована консультація дерматолога)"
    else:
        level = "🔴 Високий (Гібридний аналіз: ТЕРМІНОВА консультація лікаря-онколога!)"

    return weighted_score, level