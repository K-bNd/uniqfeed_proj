import numpy as np

from datamodules.soccerpitch import IGNORED_CLASSES, SYMETRIC_CLASSES


def distance(point1: dict[str, float], point2: dict[str, float]) -> float:
    """Compute Euclidean distance between two 2D points.

    Args:
        point1 (dict[str, float]): First 2D point dict (``x``, ``y``).
        point2 (dict[str, float]): Second 2D point dict (``x``, ``y``).

    Returns:
        float: Euclidean distance between ``point1`` and ``point2``.
    """
    diff = np.array([point1["x"], point1["y"]]) - np.array(
        [point2["x"], point2["y"]]
    )
    sq_dist = np.square(diff)
    return float(np.sqrt(sq_dist.sum()))


def mirror_labels(lines_dict: dict) -> dict:
    """Replace each line class key with its centrally symmetric opposite.

    Args:
        lines_dict (dict): Dictionary whose line-class keys will be mirrored.

    Returns:
        dict: Dictionary with mirrored keys and unchanged values.
    """
    mirrored_dict = {}
    for line_class, value in lines_dict.items():
        mirrored_dict[SYMETRIC_CLASSES[line_class]] = value
    return mirrored_dict


def evaluate_detection_prediction(
    detected_lines: dict,
    groundtruth_lines: dict,
    threshold: float = 2.0,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, list[float]]]:
    """Evaluate predicted line extremities (unordered per class).

    "Circle central" has no well-defined extremities and is ignored. A GT
    extremity is correct if within ``threshold`` pixels of the matching
    predicted extremity. Also computes Euclidean distances when both GT and
    prediction contain the class.

    Args:
        detected_lines (dict): Line classes mapped to predicted extremities.
        groundtruth_lines (dict): Line classes mapped to annotated points.
        threshold (float): Pixel distance threshold for good matches.

    Returns:
        tuple[np.ndarray, dict[str, np.ndarray], dict[str, list[float]]]:
            ``(confusion_mat, per_class_confusion, errors_dict)``.
    """
    confusion_mat = np.zeros((2, 2), dtype=np.float32)
    per_class_confusion = {}
    errors_dict = {}
    detected_classes = set(detected_lines.keys())
    groundtruth_classes = set(groundtruth_lines.keys())

    groundtruth_classes.discard("Circle central")
    detected_classes.discard("Circle central")
    groundtruth_classes -= IGNORED_CLASSES
    detected_classes -= IGNORED_CLASSES

    false_positives_classes = detected_classes - groundtruth_classes
    for false_positive_class in false_positives_classes:
        false_positives = len(detected_lines[false_positive_class])
        confusion_mat[0, 1] += false_positives
        per_class_confusion[false_positive_class] = np.array(
            [[0.0, false_positives], [0.0, 0.0]]
        )

    false_negatives_classes = groundtruth_classes - detected_classes
    for false_negatives_class in false_negatives_classes:
        false_negatives = len(groundtruth_lines[false_negatives_class])
        confusion_mat[1, 0] += false_negatives
        per_class_confusion[false_negatives_class] = np.array(
            [[0.0, 0.0], [false_negatives, 0.0]]
        )

    common_classes = detected_classes - false_positives_classes

    for detected_class in common_classes:
        detected_points = detected_lines[detected_class]

        groundtruth_points = groundtruth_lines[detected_class]

        groundtruth_extremities = [
            groundtruth_points[0],
            groundtruth_points[-1],
        ]
        predicted_extremities = [detected_points[0], detected_points[-1]]
        per_class_confusion[detected_class] = np.zeros((2, 2))

        dist1 = distance(groundtruth_extremities[0], predicted_extremities[0])
        dist1rev = distance(
            groundtruth_extremities[1], predicted_extremities[0]
        )

        dist2 = distance(groundtruth_extremities[1], predicted_extremities[1])
        dist2rev = distance(
            groundtruth_extremities[0], predicted_extremities[1]
        )
        if dist1rev <= dist1 and dist2rev <= dist2:
            # reverse order
            dist1 = dist1rev
            dist2 = dist2rev

        errors_dict[detected_class] = [dist1, dist2]

        if dist1 < threshold:
            confusion_mat[0, 0] += 1
            per_class_confusion[detected_class][0, 0] += 1
        else:
            # treat too far detections as false positives
            confusion_mat[0, 1] += 1
            per_class_confusion[detected_class][0, 1] += 1

        if dist2 < threshold:
            confusion_mat[0, 0] += 1
            per_class_confusion[detected_class][0, 0] += 1

        else:
            # treat too far detections as false positives
            confusion_mat[0, 1] += 1
            per_class_confusion[detected_class][0, 1] += 1

    return confusion_mat, per_class_confusion, errors_dict


def scale_points(points_dict: dict, s_width: int, s_height: int) -> dict:
    """Scale normalized point dictionaries to pixel coordinates.

    Args:
        points_dict (dict): Annotations/predictions with normalized coords.
        s_width (int): Target image width.
        s_height (int): Target image height.

    Returns:
        dict: Dictionary with pixel-scaled points.
    """
    line_dict = {}
    for line_class, points in points_dict.items():
        scaled_points = []
        for point in points:
            new_point = {
                "x": point["x"] * (s_width - 1),
                "y": point["y"] * (s_height - 1),
            }
            scaled_points.append(new_point)
        if len(scaled_points):
            line_dict[line_class] = scaled_points
    return line_dict
