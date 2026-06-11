import numpy as np
from sklearn.ensemble import RandomForestClassifier


def get_trained_model():
    """
    Генерує синтетичний датасет (1000 записів) на основі клінічної логіки
    та навчає RandomForestClassifier.
    Розмірність: 5 (ABCDE) + 15 (Ризики) + 10 (Трансформації) = 30 ознак.
    """
    np.random.seed(42)

    # 1. Нормальні випадки (Клас 0 - Низький ризик). Мінімум симптомів.
    X_normal = np.random.binomial(1, 0.05, (500, 30))
    y_normal = np.zeros(500)

    # 2. Помірний ризик (Клас 1). Є деякі фактори ризику та 1-2 симптоми ABCDE.
    X_moderate = np.random.binomial(1, 0.3, (300, 30))
    y_moderate = np.ones(300)

    # 3. Високий ризик (Клас 2). Багато симптомів, активна динаміка трансформації.
    X_high = np.random.binomial(1, 0.75, (200, 30))
    y_high = np.full(200, 2)

    # Об'єднуємо дані
    X = np.vstack((X_normal, X_moderate, X_high))
    y = np.concatenate((y_normal, y_moderate, y_high))

    # Ініціалізація та навчання моделі
    clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    clf.fit(X, y)

    return clf


# Тренуємо модель один раз при імпорті модуля, щоб не витрачати час при кожному кліку
rf_model = get_trained_model()


def predict_risk_ml(feature_vector):
    """
    Приймає 30-вимірний вектор та повертає передбачений клас і ймовірності.
    """
    # Перетворюємо вектор (30,) у формат (1, 30) для sklearn
    X_input = feature_vector.reshape(1, -1)

    prediction = rf_model.predict(X_input)[0]
    probabilities = rf_model.predict_proba(X_input)[0]

    return int(prediction), probabilities