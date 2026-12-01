"""Avoid frame-by-frame perception thresholds deleting a validated 3D track."""

def footprint_is_blocking(mode, has_3d, plan_ok, footprint_ok, reason):
    if footprint_ok:return False
    validated_manual=mode=='manual_world' and has_3d and plan_ok
    soft=reason=='too_small' or str(reason).startswith('off_road ')
    return not (validated_manual and soft)
