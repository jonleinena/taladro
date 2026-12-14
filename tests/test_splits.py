from taladro.data import data_yaml, split_image_ids, subset_annotations


def test_split_is_deterministic_and_disjoint():
    ids = list(range(1000, 3000))
    dev, calib = split_image_ids(ids, 100, seed=7)
    dev2, calib2 = split_image_ids(list(reversed(ids)), 100, seed=7)
    assert dev == dev2 and calib == calib2
    assert len(dev) == 100 and len(calib) == 1900
    assert not set(dev) & set(calib)
    assert set(dev) | set(calib) == set(ids)


def test_subset_annotations_keeps_only_requested_images():
    full = {
        "categories": [{"id": 1, "name": "a"}],
        "images": [{"id": i} for i in range(5)],
        "annotations": [{"id": 10 + i, "image_id": i} for i in range(5)],
    }
    sub = subset_annotations(full, [3, 1])
    assert [img["id"] for img in sub["images"]] == [3, 1]
    assert {a["image_id"] for a in sub["annotations"]} == {1, 3}


def test_data_yaml_orders_names_by_category_id():
    text = data_yaml("dev", [{"id": 3, "name": "c"}, {"id": 1, "name": "a"}])
    assert "val: train2017" in text and "val: splits/dev.json" in text
    assert text.index('"a"') < text.index('"c"')
