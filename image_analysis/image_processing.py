import cv2
import numpy as np


def analyze_asymmetry(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Знаходимо найбільший контур (ймовірно родимка)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return True  # немає контуру — вважаємо симетричним
    max_contour = max(contours, key=cv2.contourArea)
    if len(max_contour) < 5:
        return True

    ellipse = cv2.fitEllipse(max_contour)
    axis_ratio = ellipse[1][0] / ellipse[1][1] if ellipse[1][1] != 0 else 1.0
    return 0.75 <= axis_ratio <= 1.25  # в межах відносної симетрії


def analyze_borders(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 100:
            continue
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue
        solidity = area / hull_area
        if solidity < 0.9:
            return False  # нерівні краї
    return True


def analyze_colors(image):
    # Перетворення у колірний простір Lab (краще передає відмінності відтінків)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
    data = lab.reshape((-1, 3))
    data = np.float32(data)

    # Кластеризація кольорів (k=5 — краще розділяє складні кольори)
    _, labels, _ = cv2.kmeans(data, 5, None,
                              (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0),
                              10, cv2.KMEANS_RANDOM_CENTERS)
    unique_colors = len(set(labels.flatten()))

    return unique_colors <= 3  # більше кольорів — вищий ризик


def analyze_dimension(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return True

    max_contour = max(contours, key=cv2.contourArea)
    if len(max_contour) < 5:
        return True

    # Оцінка діаметра по еліпсу
    ellipse = cv2.fitEllipse(max_contour)
    max_diameter = max(ellipse[1])
    return max_diameter < 6.0 * 20  # умовно 6 мм, якщо 1 піксель ≈ 0.05 мм


def compare_evolution(image1, image2):
    # Переведення до Lab та усереднення абсолютних змін
    lab1 = cv2.cvtColor(image1, cv2.COLOR_BGR2Lab)
    lab2 = cv2.cvtColor(image2, cv2.COLOR_BGR2Lab)
    diff = cv2.absdiff(lab1, lab2)
    mean_diff = np.mean(diff)

    return mean_diff < 15  # нижчий поріг для кольорової еволюції
