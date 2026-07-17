from __future__ import annotations


COCO_PANOPTIC_ID_TO_LABEL: dict[int, str] = {
    92: "banner",
    93: "blanket",
    95: "bridge",
    100: "cardboard",
    107: "counter",
    109: "curtain",
    112: "door-stuff",
    118: "floor-wood",
    119: "flower",
    122: "fruit",
    125: "gravel",
    128: "house",
    130: "light",
    133: "mirror-stuff",
    138: "net",
    141: "pillow",
    144: "platform",
    145: "playingfield",
    147: "railroad",
    148: "river",
    149: "road",
    151: "roof",
    154: "sand",
    155: "sea",
    156: "shelf",
    159: "snow",
    161: "stairs",
    166: "tent",
    168: "towel",
    171: "wall-brick",
    175: "wall-stone",
    176: "wall-tile",
    177: "wall-wood",
    178: "water-other",
    180: "window-blind",
    181: "window-other",
    184: "tree-merged",
    185: "fence-merged",
    186: "ceiling-merged",
    187: "sky-other-merged",
    188: "cabinet-merged",
    189: "table-merged",
    190: "floor-other-merged",
    191: "pavement-merged",
    192: "mountain-merged",
    193: "grass-merged",
    194: "dirt-merged",
    195: "paper-merged",
    196: "food-other-merged",
    197: "building-other-merged",
    198: "rock-merged",
    199: "wall-other-merged",
    200: "rug-merged",
}


def is_generic_label(label: str | None, class_id: int) -> bool:
    """Return whether a label is a generic placeholder for the class id."""
    return str(label or "").strip() == f"LABEL_{int(class_id)}"


def resolve_coco_panoptic_label(class_id: int, label: str | None = None) -> str:
    """Replace generic COCO panoptic placeholders with category names."""
    label_str = str(label or "").strip()
    if label_str and not is_generic_label(label_str, class_id):
        return label_str
    return COCO_PANOPTIC_ID_TO_LABEL.get(int(class_id), label_str or f"class_{int(class_id)}")
