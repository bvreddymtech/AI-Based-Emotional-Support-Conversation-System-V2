from src.data import official_split_ids


def test_official_sizes_and_disjoint():
    ids = official_split_ids(1300)
    assert len(ids["train"]) == 910 and len(ids["val"]) == 195 and len(ids["test"]) == 195
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
    assert ids["train"] | ids["val"] | ids["test"] == set(range(1300))


def test_official_split_is_deterministic():
    assert official_split_ids(1300) == official_split_ids(1300)
