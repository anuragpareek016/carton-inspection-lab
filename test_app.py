import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image

from app import annotate, palette, reading_order


def test_reading_order_groups_rows_and_sorts_left_to_right():
    boxes = [[110, 100, 190, 160], [10, 102, 90, 162], [15, 205, 95, 265], [115, 200, 195, 260]]
    assert reading_order(boxes) == [1, 0, 2, 3]


def test_reading_order_empty():
    assert reading_order([]) == []


def test_reading_order_single_box():
    assert reading_order([[10, 10, 50, 50]]) == [0]


def test_reading_order_vertical_stack_top_to_bottom():
    boxes = [[10, 300, 90, 360], [10, 10, 90, 70], [10, 150, 90, 210]]
    assert reading_order(boxes) == [1, 2, 0]


def test_palette_cycles_every_five():
    assert palette(1) == palette(6)
    assert palette(1) != palette(2)


def test_annotate_counts_and_numbers_in_reading_order():
    image = Image.new("RGB", (400, 400), (255, 255, 255))
    # Right box listed first; numbering must still start at the left box.
    boxes = [[220.04, 100.0, 320.0, 200.0], [20.0, 102.0, 120.0, 202.0], [20.0, 260.0, 120.0, 360.0]]
    polygons = [[], [], []]
    confidences = [0.91234, 0.5, 0.75]
    marked, detections = annotate(image, boxes, polygons, confidences)
    assert marked.size == (400, 400)
    assert len(detections) == 3
    assert [d["number"] for d in detections] == [1, 2, 3]
    # First numbered detection is the left box (input index 1).
    assert detections[0]["box"] == [20.0, 102.0, 120.0, 202.0]
    assert detections[0]["confidence"] == 0.5
    assert detections[1]["confidence"] == 0.9123


def test_annotate_no_detections():
    image = Image.new("RGB", (200, 200), (0, 0, 0))
    marked, detections = annotate(image, [], [], [])
    assert marked.size == (200, 200)
    assert detections == []
