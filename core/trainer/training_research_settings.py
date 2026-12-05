"""Versioned scientific settings supported by the pinned YOLO research recipes."""


def validate(value):
    from . import training_run as domain

    domain._fields(value, ("schema_version", "image_size", "optimizer", "learning_rate_ppm", "horizontal_flip_ppm"))
    domain._integer(value["schema_version"], 1, 1)
    domain._integer(value["image_size"], 96, 160)
    domain._integer(value["learning_rate_ppm"], 100, 20000)
    domain._integer(value["horizontal_flip_ppm"], 0, 1000000)
    if value["image_size"] % 32 or value["optimizer"] not in ("SGD", "AdamW"):
        domain._fail("provider_preflight_failed")


def framework_arguments(value):
    validate(value)
    return {"imgsz": value["image_size"], "optimizer": value["optimizer"],
            "lr0": value["learning_rate_ppm"] / 1000000, "fliplr": value["horizontal_flip_ppm"] / 1000000}


def validate_effective(value, requested=None):
    import re
    from . import training_run as domain

    expected = {"imgsz", "optimizer", "nbs", "warmup_epochs", "close_mosaic"}
    legacy = expected | {"lr0", "warmup_bias_lr"}
    allowed = (expected, legacy) if requested is None else (legacy | {"fliplr"},)
    if type(value) is not dict or set(value) not in allowed:
        domain._fail("provider_output_invalid")
    for key, setting in value.items():
        if type(setting) is not str or (setting not in ("SGD", "AdamW") if key == "optimizer" else
                                        not re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,10})?", setting)):
            domain._fail("provider_output_invalid")
    if requested is not None:
        for key, setting in framework_arguments(requested).items():
            if (value[key] if key == "optimizer" else float(value[key])) != setting:
                domain._fail("provider_output_invalid")
