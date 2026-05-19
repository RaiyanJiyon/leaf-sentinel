"""
tests/test_class_mapping.py
----------------------------
Unit tests for data/class_mapping.py (Phase 1).

Tests:
  - PLANTVILLAGE_CLASSES has exactly 36 entries
  - PLANTDOC_CLASSES has exactly 28 entries
  - All PLANTDOC_TO_PLANTVILLAGE values are valid label IDs (0–35)
  - No excluded class appears in PLANTVILLAGE_CLASSES
  - CLASS_TO_LABEL is the correct inverse of PLANTVILLAGE_CLASSES
  - LABEL_TO_CLASS is the correct inverse of CLASS_TO_LABEL
  - get_class_id returns correct ID for a known class name
  - get_class_id raises KeyError for an unknown class name
  - get_class_id raises KeyError for an excluded class
  - PLANTDOC_TO_PLANTVILLAGE covers all 28 PlantDoc classes
  - NUM_CLASSES constant equals len(PLANTVILLAGE_CLASSES)
"""

import pytest

from data.class_mapping import (
    CLASS_TO_LABEL,
    EXCLUDED_CLASSES,
    LABEL_TO_CLASS,
    LABEL_TO_CROP,
    NUM_CLASSES,
    PLANTDOC_CLASSES,
    PLANTDOC_TO_PLANTVILLAGE,
    PLANTVILLAGE_CLASSES,
    get_class_id,
)


class TestPlantVillageClasses:
    def test_count_is_36(self):
        assert len(PLANTVILLAGE_CLASSES) == 36

    def test_num_classes_constant_matches(self):
        assert NUM_CLASSES == len(PLANTVILLAGE_CLASSES)
        assert NUM_CLASSES == 36

    def test_no_duplicates(self):
        assert len(PLANTVILLAGE_CLASSES) == len(set(PLANTVILLAGE_CLASSES))

    def test_excluded_classes_not_present(self):
        for excluded in EXCLUDED_CLASSES:
            assert excluded not in PLANTVILLAGE_CLASSES, (
                f"Excluded class '{excluded}' should not be in PLANTVILLAGE_CLASSES"
            )

    def test_all_entries_are_strings(self):
        for cls in PLANTVILLAGE_CLASSES:
            assert isinstance(cls, str) and len(cls) > 0


class TestPlantDocClasses:
    def test_count_is_28(self):
        assert len(PLANTDOC_CLASSES) == 28

    def test_no_duplicates(self):
        assert len(PLANTDOC_CLASSES) == len(set(PLANTDOC_CLASSES))

    def test_all_entries_are_strings(self):
        for cls in PLANTDOC_CLASSES:
            assert isinstance(cls, str) and len(cls) > 0


class TestClassToLabel:
    def test_length_matches_plantvillage_classes(self):
        assert len(CLASS_TO_LABEL) == len(PLANTVILLAGE_CLASSES)

    def test_all_values_in_valid_range(self):
        for name, label_id in CLASS_TO_LABEL.items():
            assert 0 <= label_id < NUM_CLASSES, (
                f"Label ID {label_id} for '{name}' out of range [0, {NUM_CLASSES})"
            )

    def test_is_correct_inverse_of_list(self):
        for idx, cls in enumerate(PLANTVILLAGE_CLASSES):
            assert CLASS_TO_LABEL[cls] == idx

    def test_values_are_unique(self):
        values = list(CLASS_TO_LABEL.values())
        assert len(values) == len(set(values)), "Label IDs are not unique"


class TestLabelToClass:
    def test_length_matches(self):
        assert len(LABEL_TO_CLASS) == NUM_CLASSES

    def test_is_inverse_of_class_to_label(self):
        for cls, label_id in CLASS_TO_LABEL.items():
            assert LABEL_TO_CLASS[label_id] == cls

    def test_all_keys_in_valid_range(self):
        for label_id in LABEL_TO_CLASS:
            assert 0 <= label_id < NUM_CLASSES


class TestLabelToCrop:
    def test_length_matches(self):
        assert len(LABEL_TO_CROP) == NUM_CLASSES

    def test_all_values_are_non_empty_strings(self):
        for label_id, crop in LABEL_TO_CROP.items():
            assert isinstance(crop, str) and len(crop) > 0


class TestPlantDocToPlantVillage:
    def test_covers_all_28_plantdoc_classes(self):
        for cls in PLANTDOC_CLASSES:
            assert cls in PLANTDOC_TO_PLANTVILLAGE, (
                f"PlantDoc class '{cls}' missing from PLANTDOC_TO_PLANTVILLAGE"
            )

    def test_all_mapped_ids_are_valid(self):
        for pd_cls, pv_id in PLANTDOC_TO_PLANTVILLAGE.items():
            assert 0 <= pv_id < NUM_CLASSES, (
                f"Mapping '{pd_cls}' → {pv_id} out of range [0, {NUM_CLASSES})"
            )

    def test_all_mapped_ids_are_integers(self):
        for pd_cls, pv_id in PLANTDOC_TO_PLANTVILLAGE.items():
            assert isinstance(pv_id, int), (
                f"Mapped ID for '{pd_cls}' should be int, got {type(pv_id)}"
            )


class TestGetClassId:
    def test_known_class_returns_correct_id(self):
        assert get_class_id("Apple___Apple_scab") == 0
        assert get_class_id("Apple___Black_rot") == 1
        assert get_class_id("Apple___Cedar_apple_rust") == 2

    def test_last_class_returns_35(self):
        last_class = PLANTVILLAGE_CLASSES[-1]
        assert get_class_id(last_class) == 35

    def test_unknown_class_raises_key_error(self):
        with pytest.raises(KeyError):
            get_class_id("Unknown___Class")

    def test_excluded_class_raises_key_error(self):
        for excluded in EXCLUDED_CLASSES:
            with pytest.raises(KeyError):
                get_class_id(excluded)

    def test_roundtrip_with_label_to_class(self):
        for cls in PLANTVILLAGE_CLASSES[:5]:
            label_id = get_class_id(cls)
            assert LABEL_TO_CLASS[label_id] == cls
