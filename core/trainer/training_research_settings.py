"""Versioned scientific settings supported by the pinned YOLO research recipes."""


IMAGE_SIZES_V2 = (96, 128, 160, 320, 640, 720, 960, 1080, 1280)
_BASE_FIELDS = ("schema_version", "image_size", "optimizer", "learning_rate_ppm", "horizontal_flip_ppm")
_EXTRA = {
    "vertical_flip_ppm": ("flipud", 1000000),
    "degrees_ppm": ("degrees", 180000000),
    "translate_ppm": ("translate", 1000000),
    "scale_ppm": ("scale", 1000000),
    "mosaic_ppm": ("mosaic", 1000000),
    "mixup_ppm": ("mixup", 1000000),
    "hsv_h_ppm": ("hsv_h", 1000000),
    "hsv_s_ppm": ("hsv_s", 1000000),
    "hsv_v_ppm": ("hsv_v", 1000000),
    "momentum_ppm": ("momentum", 999000),
    "weight_decay_ppm": ("weight_decay", 100000),
}


def validate(value):
    from . import training_run as domain

    version = value.get("schema_version") if type(value) is dict else None
    domain._integer(version, 1, 3)
    domain._fields(value, _BASE_FIELDS if version == 1 else (*_BASE_FIELDS, *_EXTRA, *(("amp",) if version == 3 else ())))
    if version == 3 and type(value["amp"]) is not bool:
        domain._fail("provider_preflight_failed")
    domain._integer(value["image_size"], 96, 160 if version == 1 else 1280)
    domain._integer(value["learning_rate_ppm"], 100, 20000)
    domain._integer(value["horizontal_flip_ppm"], 0, 1000000)
    if value["optimizer"] not in ("SGD", "AdamW"):
        domain._fail("provider_preflight_failed")
    if version == 1:
        if value["image_size"] % 32:
            domain._fail("provider_preflight_failed")
    else:
        if value["image_size"] not in IMAGE_SIZES_V2:
            domain._fail("provider_preflight_failed")
        for key, (_, high) in _EXTRA.items():
            domain._integer(value[key], 0, high)


def effective_image_size(value):
    if value is None:
        return 160
    validate(value)
    return ((value["image_size"] + 31) // 32) * 32


def framework_arguments(value):
    validate(value)
    result = {"imgsz": effective_image_size(value), "optimizer": value["optimizer"],
              "lr0": value["learning_rate_ppm"] / 1000000, "fliplr": value["horizontal_flip_ppm"] / 1000000}
    if value["schema_version"] >= 2:
        result.update({argument: value[key] / 1000000 for key, (argument, _) in _EXTRA.items()})
    if value["schema_version"] == 3:
        result["amp"] = value["amp"]
    return result


def validate_effective(value, requested=None):
    import re
    from . import training_run as domain

    expected = {"imgsz", "optimizer", "nbs", "warmup_epochs", "close_mosaic"}
    legacy = expected | {"lr0", "warmup_bias_lr"}
    allowed = (expected, legacy) if requested is None else (legacy | set(framework_arguments(requested)),)
    if type(value) is not dict or set(value) not in allowed:
        domain._fail("provider_output_invalid")
    for key, setting in value.items():
        if key == "amp":
            if type(setting) is not str or setting not in ("True","False"):
                domain._fail("provider_output_invalid")
            continue
        if type(setting) is not str or (setting not in ("SGD", "AdamW") if key == "optimizer" else
                                        not re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,10})?", setting)):
            domain._fail("provider_output_invalid")
    if requested is not None:
        for key, setting in framework_arguments(requested).items():
            if (value[key] if key == "optimizer" else value[key]=="True" if key=="amp" else float(value[key])) != setting:
                domain._fail("provider_output_invalid")
