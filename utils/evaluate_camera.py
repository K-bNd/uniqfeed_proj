import numpy as np

from datamodules.soccerpitch import SoccerPitch
from utils.camera import Camera
from utils.evaluate_extremities import distance


def get_polylines(
    camera_annotation: dict, width: int, height: int, sampling_factor=0.2
) -> dict:
    """
    Given a set of camera parameters, this function adapts the camera to the
    desired image resolution and then projects the 3D points belonging to the
    terrain model in order to give a dictionary associating the classes
    observed and the points projected in the image.
    Args:
        camera_annotation (dict): camera parameters in JSON/dict format
        width (int): image width for evaluation
        height (int): image height for evaluation
    Returns:
        A dictionary with keys corresponding to a class observed in the image
        (a line of the 3D model whose projection falls in the image) and values
        are then the list of 2D projected points.
    """

    cam = Camera(width, height)
    cam.from_json_parameters(camera_annotation)
    field = SoccerPitch()
    projections = {}
    sides = [
        np.array([1, 0, 0]),
        np.array([1, 0, -width + 1]),
        np.array([0, 1, 0]),
        np.array([0, 1, -height + 1]),
    ]
    for key, points in field.sample_field_points(sampling_factor).items():
        projections_list = []
        in_img = False
        prev_proj = np.zeros(3)
        for i, point in enumerate(points):
            ext = cam.project_point(point)
            if ext[2] < 1e-5:
                # point at infinity or behind camera
                continue
            if 0 <= ext[0] < width and 0 <= ext[1] < height:
                if not in_img and i > 0:
                    line = np.cross(ext, prev_proj)
                    in_img_intersections = []
                    dist_to_ext = []
                    for side in sides:
                        intersection = np.cross(line, side)
                        intersection /= intersection[2]
                        if (
                            0 <= intersection[0] < width
                            and 0 <= intersection[1] < height
                        ):
                            in_img_intersections.append(intersection)
                            dist_to_ext.append(
                                np.sqrt(np.sum(np.square(intersection - ext)))
                            )
                    if in_img_intersections:
                        intersection = in_img_intersections[
                            np.argmin(dist_to_ext)
                        ]

                        projections_list.append(
                            {"x": intersection[0], "y": intersection[1]}
                        )

                projections_list.append({"x": ext[0], "y": ext[1]})
                in_img = True
            elif in_img:
                # first point out
                line = np.cross(ext, prev_proj)

                in_img_intersections = []
                dist_to_ext = []
                for side in sides:
                    intersection = np.cross(line, side)
                    intersection /= intersection[2]
                    if (
                        0 <= intersection[0] < width
                        and 0 <= intersection[1] < height
                    ):
                        in_img_intersections.append(intersection)
                        dist_to_ext.append(
                            np.sqrt(np.sum(np.square(intersection - ext)))
                        )
                if in_img_intersections:
                    intersection = in_img_intersections[np.argmin(dist_to_ext)]

                    projections_list.append(
                        {"x": intersection[0], "y": intersection[1]}
                    )
                in_img = False
            prev_proj = ext
        if len(projections_list):
            projections[key] = projections_list
    return projections


def distance_to_polyline(point, polyline):
    """
    Computes euclidian distance between a point and a polyline.
    Args:
        point: 2D point
        polyline: a list of 2D point
    Returns:
        the distance value
    """
    if 0 < len(polyline) < 2:
        dist = distance(point, polyline[0])
        return dist
    else:
        dist_to_segments = []
        point_np = np.array([point["x"], point["y"], 1])

        for i in range(len(polyline) - 1):
            origin_segment = np.array([polyline[i]["x"], polyline[i]["y"], 1])
            end_segment = np.array(
                [polyline[i + 1]["x"], polyline[i + 1]["y"], 1]
            )
            line = np.cross(origin_segment, end_segment)
            line /= np.sqrt(np.square(line[0]) + np.square(line[1]))

            # project point on line l
            projected = np.cross(
                (np.cross(np.array([line[0], line[1], 0]), point_np)), line
            )
            projected = projected / projected[2]

            v1 = projected - origin_segment
            v2 = end_segment - origin_segment
            k = np.dot(v1, v2) / np.dot(v2, v2)
            if 0 < k < 1:
                segment_distance = np.sqrt(
                    np.sum(np.square(projected - point_np))
                )
            else:
                d1 = distance(point, polyline[i])
                d2 = distance(point, polyline[i + 1])
                segment_distance = np.min([d1, d2])

            dist_to_segments.append(segment_distance)
        return np.min(dist_to_segments)


def evaluate_camera_prediction(projected_lines, groundtruth_lines, threshold):
    """
    Compute confusion matrices for a pixel precision threshold.

    A groundtruth line is correctly classified if it lies within `threshold`
    pixels of a predicted line of the same class. Also computes per-class
    reprojection errors (L2 distance from each GT point to the projected line).

    Args:
        projected_lines: dict mapping line class to projected points.
        groundtruth_lines: dict mapping line class to annotated points.
        threshold: pixel distance distinguishing good matches from bad ones.
    Returns:
        confusion matrix, per-class confusion matrix, per-class reproj errors.
    """
    global_confusion_mat = np.zeros((2, 2), dtype=np.float32)
    per_class_confusion = {}
    dict_errors = {}
    detected_classes = set(projected_lines.keys())
    groundtruth_classes = set(groundtruth_lines.keys())

    false_positives_classes = detected_classes - groundtruth_classes
    for false_positive_class in false_positives_classes:
        if "Circle" not in false_positive_class:
            # Count only extremities, independent of soccer pitch sampling.
            false_positives = 2.0
        else:
            false_positives = 9.0
        per_class_confusion[false_positive_class] = np.array(
            [[0.0, false_positives], [0.0, 0.0]]
        )
        global_confusion_mat[0, 1] += 1

    false_negatives_classes = groundtruth_classes - detected_classes
    for false_negatives_class in false_negatives_classes:
        false_negatives = len(groundtruth_lines[false_negatives_class])
        per_class_confusion[false_negatives_class] = np.array(
            [[0.0, 0.0], [false_negatives, 0.0]]
        )
        global_confusion_mat[1, 0] += 1

    common_classes = detected_classes - false_positives_classes

    for detected_class in common_classes:
        detected_points = projected_lines[detected_class]
        groundtruth_points = groundtruth_lines[detected_class]

        per_class_confusion[detected_class] = np.zeros((2, 2))

        all_below_dist = 1
        for point in groundtruth_points:
            dist_to_poly = distance_to_polyline(point, detected_points)
            if dist_to_poly < threshold:
                per_class_confusion[detected_class][0, 0] += 1
            else:
                per_class_confusion[detected_class][0, 1] += 1
                all_below_dist *= 0

            if detected_class in dict_errors:
                dict_errors[detected_class].append(dist_to_poly)
            else:
                dict_errors[detected_class] = [dist_to_poly]

        if all_below_dist:
            global_confusion_mat[0, 0] += 1
        else:
            global_confusion_mat[0, 1] += 1

    return global_confusion_mat, per_class_confusion, dict_errors
