from image_processing import *


def analyze_uploaded_images(image_files):
    results = []
    images = [cv2.imdecode(np.frombuffer(img.read(), np.uint8), 1) for img in image_files]

    if not images:
        return None

    if len(images) == 1:
        img = images[0]
        results.append(analyze_asymmetry(img))
        results.append(analyze_borders(img))
        results.append(analyze_colors(img))
        results.append(analyze_dimension(img))
        results.append(True)  # немає другого фото — не можна оцінити "E"
    else:
        results.append(analyze_asymmetry(images[0]))
        results.append(analyze_borders(images[0]))
        results.append(analyze_colors(images[0]))
        results.append(analyze_dimension(images[0]))
        results.append(compare_evolution(images[0], images[1]))

    return results
