"""
data/class_mapping.py
---------------------
Canonical class definitions — single source of truth for label IDs.
Never auto-discover classes at runtime; use these hard-coded lists everywhere.

PlantVillage: 36 classes (38 folders minus 2 excluded — see EXCLUDED_CLASSES).
PlantDoc:     28 classes.
"""

from __future__ import annotations

# ── Excluded PlantVillage classes (no PlantDoc equivalent) ───────────────────
EXCLUDED_CLASSES: set[str] = {
    "Orange___Haunglongbing_(Citrus_greening)",
    "Tomato___Target_Spot",
}

# ── 36 PlantVillage classes (alphabetically sorted → label IDs 0-35) ────────
PLANTVILLAGE_CLASSES: list[str] = [
    "Apple___Apple_scab",                              # 0
    "Apple___Black_rot",                               # 1
    "Apple___Cedar_apple_rust",                        # 2
    "Apple___healthy",                                 # 3
    "Blueberry___healthy",                             # 4
    "Cherry_(including_sour)___Powdery_mildew",        # 5
    "Cherry_(including_sour)___healthy",               # 6
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",  # 7
    "Corn_(maize)___Common_rust_",                     # 8
    "Corn_(maize)___Northern_Leaf_Blight",             # 9
    "Corn_(maize)___healthy",                          # 10
    "Grape___Black_rot",                               # 11
    "Grape___Esca_(Black_Measles)",                    # 12
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",      # 13
    "Grape___healthy",                                 # 14
    "Peach___Bacterial_spot",                          # 15
    "Peach___healthy",                                 # 16
    "Pepper,_bell___Bacterial_spot",                   # 17
    "Pepper,_bell___healthy",                          # 18
    "Potato___Early_blight",                           # 19
    "Potato___Late_blight",                            # 20
    "Potato___healthy",                                # 21
    "Raspberry___healthy",                             # 22
    "Soybean___healthy",                               # 23
    "Squash___Powdery_mildew",                         # 24
    "Strawberry___Leaf_scorch",                        # 25
    "Strawberry___healthy",                            # 26
    "Tomato___Bacterial_spot",                         # 27
    "Tomato___Early_blight",                           # 28
    "Tomato___Late_blight",                            # 29
    "Tomato___Leaf_Mold",                              # 30
    "Tomato___Septoria_leaf_spot",                     # 31
    "Tomato___Spider_mites Two-spotted_spider_mite",   # 32
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",          # 33
    "Tomato___Tomato_mosaic_virus",                    # 34
    "Tomato___healthy",                                # 35
]

NUM_CLASSES: int = len(PLANTVILLAGE_CLASSES)  # 36

# Derived lookup: class name → label ID
CLASS_TO_LABEL: dict[str, int] = {
    cls: idx for idx, cls in enumerate(PLANTVILLAGE_CLASSES)
}

# ── 28 PlantDoc classes (as they appear in the dataset folder names) ─────────
PLANTDOC_CLASSES: list[str] = [
    "Apple_leaf",
    "Apple_rust_leaf",
    "Apple_Scab_Leaf",
    "Bell_pepper_leaf",
    "Bell_pepper_leaf_spot",
    "Blueberry_leaf",
    "Cherry_leaf",
    "Corn_Gray_leaf_spot",
    "Corn_leaf_blight",
    "Corn_rust_leaf",
    "grape_leaf",
    "grape_leaf_black_rot",
    "Peach_leaf",
    "Potato_leaf_early_blight",
    "Potato_leaf_late_blight",
    "Raspberry_leaf",
    "Soyabean_leaf",
    "Squash_Powdery_mildew_leaf",
    "Strawberry_leaf",
    "Tomato_Early_blight_leaf",
    "Tomato_leaf",
    "Tomato_leaf_bacterial_spot",
    "Tomato_leaf_late_blight",
    "Tomato_leaf_mosaic_virus",
    "Tomato_leaf_yellow_virus",
    "Tomato_mold_leaf",
    "Tomato_Septoria_leaf_spot",
    "Tomato_two_spotted_spider_mites_leaf",
]

# ── PlantDoc → PlantVillage label ID mapping ─────────────────────────────────
# Manual mapping based on botanical overlap (see PLANNING.md).
PLANTDOC_TO_PLANTVILLAGE: dict[str, int] = {
    "Apple_leaf":                            CLASS_TO_LABEL["Apple___healthy"],
    "Apple_rust_leaf":                       CLASS_TO_LABEL["Apple___Cedar_apple_rust"],
    "Apple_Scab_Leaf":                       CLASS_TO_LABEL["Apple___Apple_scab"],
    "Bell_pepper_leaf":                      CLASS_TO_LABEL["Pepper,_bell___healthy"],
    "Bell_pepper_leaf_spot":                 CLASS_TO_LABEL["Pepper,_bell___Bacterial_spot"],
    "Blueberry_leaf":                        CLASS_TO_LABEL["Blueberry___healthy"],
    "Cherry_leaf":                           CLASS_TO_LABEL["Cherry_(including_sour)___healthy"],
    "Corn_Gray_leaf_spot":                   CLASS_TO_LABEL["Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"],
    "Corn_leaf_blight":                      CLASS_TO_LABEL["Corn_(maize)___Northern_Leaf_Blight"],
    "Corn_rust_leaf":                        CLASS_TO_LABEL["Corn_(maize)___Common_rust_"],
    "grape_leaf":                            CLASS_TO_LABEL["Grape___healthy"],
    "grape_leaf_black_rot":                  CLASS_TO_LABEL["Grape___Black_rot"],
    "Peach_leaf":                            CLASS_TO_LABEL["Peach___healthy"],
    "Potato_leaf_early_blight":              CLASS_TO_LABEL["Potato___Early_blight"],
    "Potato_leaf_late_blight":              CLASS_TO_LABEL["Potato___Late_blight"],
    "Raspberry_leaf":                        CLASS_TO_LABEL["Raspberry___healthy"],
    "Soyabean_leaf":                         CLASS_TO_LABEL["Soybean___healthy"],
    "Squash_Powdery_mildew_leaf":            CLASS_TO_LABEL["Squash___Powdery_mildew"],
    "Strawberry_leaf":                       CLASS_TO_LABEL["Strawberry___healthy"],
    "Tomato_Early_blight_leaf":              CLASS_TO_LABEL["Tomato___Early_blight"],
    "Tomato_leaf":                           CLASS_TO_LABEL["Tomato___healthy"],
    "Tomato_leaf_bacterial_spot":            CLASS_TO_LABEL["Tomato___Bacterial_spot"],
    "Tomato_leaf_late_blight":               CLASS_TO_LABEL["Tomato___Late_blight"],
    "Tomato_leaf_mosaic_virus":              CLASS_TO_LABEL["Tomato___Tomato_mosaic_virus"],
    "Tomato_leaf_yellow_virus":              CLASS_TO_LABEL["Tomato___Tomato_Yellow_Leaf_Curl_Virus"],
    "Tomato_mold_leaf":                      CLASS_TO_LABEL["Tomato___Leaf_Mold"],
    "Tomato_Septoria_leaf_spot":             CLASS_TO_LABEL["Tomato___Septoria_leaf_spot"],
    "Tomato_two_spotted_spider_mites_leaf":  CLASS_TO_LABEL["Tomato___Spider_mites Two-spotted_spider_mite"],
}

# ── Reverse lookups ──────────────────────────────────────────────────────────
LABEL_TO_CLASS: dict[int, str] = {v: k for k, v in CLASS_TO_LABEL.items()}
LABEL_TO_CROP: dict[int, str] = {
    idx: cls.split("___")[0].replace("_", " ").replace(",", "").strip()
    for idx, cls in enumerate(PLANTVILLAGE_CLASSES)
}


# ── Convenience functions ─────────────────────────────────────────────────────
def get_class_id(class_name: str) -> int:
    """
    Return label ID for a PlantVillage class name.

    Raises:
        KeyError: If class_name is not in PLANTVILLAGE_CLASSES.
    """
    if class_name not in CLASS_TO_LABEL:
        raise KeyError(
            f"'{class_name}' is not a recognised PlantVillage class. "
            f"Is it in EXCLUDED_CLASSES? {EXCLUDED_CLASSES}"
        )
    return CLASS_TO_LABEL[class_name]


def get_class_name(class_id: int) -> str:
    """
    Return PlantVillage class name for a label ID.

    Raises:
        KeyError: If class_id is out of range.
    """
    if class_id not in LABEL_TO_CLASS:
        raise KeyError(
            f"Label ID {class_id} is out of range [0, {NUM_CLASSES - 1}]."
        )
    return LABEL_TO_CLASS[class_id]
