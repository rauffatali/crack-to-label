"""Numerical relationships in the pinned Ultralytics AP output."""

from core.trainer import training_run as domain


def verify_ap_mean(ap50, ap_mean, *, tolerance):
    if ap50 is None or ap_mean is None:
        return
    # AP50 is one of ten AP values in [0, 1]. Matching is repeated per IoU threshold.
    if not ap50 / 10 - tolerance <= ap_mean <= (ap50 + 9) / 10 + tolerance:
        domain._fail("provider_output_invalid")
