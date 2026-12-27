"""Redresse une plaque claire et recherche ses deux séparateurs verticaux."""

import cv2
import numpy as np

from .preprocessing import validate_plate


def rectify_plate(plate: np.ndarray) -> np.ndarray:
    validate_plate(plate)
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, light = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        hull = cv2.convexHull(contour)
        corners = cv2.approxPolyDP(hull, .025 * cv2.arcLength(hull, True), True)
        if len(corners) != 4 or cv2.contourArea(corners) < .2 * width * height:
            continue
        points = corners.reshape(4, 2).astype(np.float32)
        sums = points.sum(axis=1)
        differences = points[:, 1] - points[:, 0]
        ordered = points[[np.argmin(sums), np.argmin(differences),
                          np.argmax(sums), np.argmax(differences)]]
        if len(np.unique(ordered, axis=0)) != 4:
            continue
        top_left, top_right, bottom_right, bottom_left = ordered
        crop_width = max(np.linalg.norm(top_right-top_left), np.linalg.norm(bottom_right-bottom_left))
        crop_height = max(np.linalg.norm(bottom_left-top_left), np.linalg.norm(bottom_right-top_right))
        if not 2.3 <= crop_width / max(1, crop_height) <= 12:
            continue
        target_width = round(96 * crop_width / crop_height)
        target = np.float32([[0, 0], [target_width-1, 0], [target_width-1, 95], [0, 95]])
        matrix = cv2.getPerspectiveTransform(ordered, target)
        return cv2.warpPerspective(gray, matrix, (target_width, 96), borderValue=255)
    return cv2.resize(gray, (round(width * 96 / height), 96), interpolation=cv2.INTER_CUBIC)


def split_plate_fields(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Renvoie les zones numéro, lettre, région si deux séparateurs sont repérés."""
    height, width = gray.shape
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                               np.ones((max(5, round(.45*height)), 1), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(vertical, 8)
    lines = []
    for x, y, w, h, area in stats[1:]:
        center = float(x + w/2)
        if .40*width < center < .92*width and w < .035*width and h >= .45*height:
            lines.append((int(x), int(x+w), float(h)/height, center/width))
    edges = cv2.Canny(gray, 50, 150)
    segments = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=max(12, round(.35*height)),
                               minLineLength=round(.55*height), maxLineGap=round(.10*height))
    if segments is not None:
        for x1, y1, x2, y2 in segments.reshape(-1, 4):
            dy = abs(int(y2)-int(y1))
            center = (int(x1)+int(x2))/2
            if dy >= .55*height and abs(int(x2)-int(x1)) <= .28*dy and .4*width < center < .92*width:
                lines.append((min(int(x1), int(x2)), max(int(x1), int(x2))+1,
                              dy/height, center/width))
    pairs = []
    for left in lines:
        for right in lines:
            gap = right[3] - left[3]
            if .42 < left[3] < .73 and .64 < right[3] < .91 and .10 < gap < .30:
                score = left[2]+right[2] - 3*abs(left[3]-.58) - 3*abs(right[3]-.79)
                pairs.append((score, left, right))
    if not pairs:
        return []
    _, left, right = max(pairs, key=lambda pair: pair[0])
    margin = max(2, round(.008*width))
    y1, y2 = round(.06*height), round(.94*height)
    return [(round(.02*width), y1, left[0]-margin, y2),
            (left[1]+margin, y1, right[0]-margin, y2),
            (right[1]+margin, y1, round(.98*width), y2)]
