"""C01 one-to-one detection counts and map-plane localization errors."""

import json
import math
from collections import defaultdict
from dataclasses import asdict
from numbers import Integral, Real
from statistics import median

from .contracts import PatrolEvent, _epoch, _real


def _native(value):
    """Keep unmatched annotations and nested captures JSON-serializable too."""
    if isinstance(value, dict):
        return {k: _native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(map(_native, value))
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return _real(value)
    if hasattr(value, "tolist"):
        return _native(value.tolist())
    return value


def _with_context(row, context):
    """A nested annotation or event cannot change its frame's provenance."""
    for key in ("synthetic", "scene", "capture_id", "map_epoch", "calibrated"):
        if key in context:
            value = row.setdefault(key, context[key])
            if type(value) is not type(context[key]) or value != context[key]:
                raise ValueError(f"{key} disagrees with capture")
    if "image_ref" not in row:
        row["image_ref"] = context.get("image_ref", context.get("rgb_path"))
    return row


def _rows(records, predictions):
    for record in records:
        row = asdict(record) if isinstance(record, PatrolEvent) else dict(record)
        if predictions and "surface_xyz_map_m" in row:
            raise ValueError("prediction contains ground-truth field surface_xyz_map_m")
        row = _native(row)
        if type(row.get("synthetic")) is not bool:
            raise ValueError("C01 requires explicit boolean synthetic")
        if predictions and "original_capture" in row:
            row = _with_context(row, row["original_capture"])
        if not predictions and "gt_annotations" in row:
            for annotation in row["gt_annotations"]:
                yield _with_context(dict(annotation), row)
        else:
            yield row


def _point_xy(row, key, size):
    point = row.get(key)
    if point is None:
        return None
    if (not isinstance(point, (tuple, list)) or len(point) != size
            or any(isinstance(v, bool) or not isinstance(v, Real) for v in point)):
        raise ValueError(f"invalid {key}")
    return tuple(point[:2])


def _truth_xy(row):
    if row.get("surface_xyz_map_m") is not None:
        return _point_xy(row, "surface_xyz_map_m", 3)
    return _point_xy(row, "target_xy_m", 2)


def _prediction_xy(row):
    return _point_xy(row, "target_xy_m", 2)


def _group(records, predictions):
    groups = defaultdict(list)
    for row in _rows(records, predictions):
        if not predictions and row.get("state") in ("normal", "cleared"):
            continue
        if any(not isinstance(row.get(k), str) or not row[k].strip()
               for k in ("scene", "capture_id", "category")):
            raise ValueError("scene, capture_id and category required")
        if row["category"] in ("地面脏污", "地面积水"):
            row["sub_category"], row["category"] = row["category"], "地面脏污或积水"
        if "map_epoch" in row:
            row["map_epoch"] = _epoch(row["map_epoch"])
        if "confidence" in row:
            row["confidence"] = _real(row["confidence"], low=0)
        if row.get("confidence", 1) > 1:
            raise ValueError("invalid confidence")
        if predictions and row.get("loc_status", "pending_review") not in ("verified", "pending_review"):
            raise ValueError("invalid loc_status")
        (_prediction_xy if predictions else _truth_xy)(row)
        groups[row["synthetic"], row["scene"], row["capture_id"], row["category"]].append(row)
    # Give equal-cost assignments and unmatched records a canonical order.
    for rows in groups.values():
        rows.sort(key=lambda r: (-r.get("confidence", 1), json.dumps(r, sort_keys=True)))
    return groups


def _verified_xy(gt, pred):
    if (pred.get("loc_status") != "verified" or pred.get("calibrated", True) is not True
            or ("map_epoch" in gt and "map_epoch" in pred and gt["map_epoch"] != pred["map_epoch"])):
        return None
    return _prediction_xy(pred)


def _assignment(cost):
    """Minimum-cost rectangular assignment via Hungarian augmenting paths."""
    n, m = len(cost), len(cost[0])
    if n > m:
        return [(j, i) for i, j in _assignment(list(zip(*cost)))]
    # One-based row and column potentials. Column zero roots the search.
    u, v = [0.] * (n + 1), [0.] * (m + 1)
    owner, prev = [0] * (m + 1), [0] * (m + 1)
    for row in range(1, n + 1):
        owner[0] = row
        col = 0
        slack = [math.inf] * (m + 1)
        seen = [False] * (m + 1)
        while owner[col]:
            seen[col] = True
            i = owner[col]
            delta, next_col = math.inf, None
            for j in range(1, m + 1):
                if seen[j]:
                    continue
                reduced = cost[i - 1][j - 1] - u[i] - v[j]
                if reduced < slack[j]:
                    slack[j], prev[j] = reduced, col
                if slack[j] < delta:
                    delta, next_col = slack[j], j
            for j in range(m + 1):
                if seen[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            col = next_col
        while col:
            owner[col] = owner[prev[col]]
            col = prev[col]
    return [(owner[j] - 1, j - 1) for j in range(1, m + 1) if owner[j]]


def _match(truth, detections, max_match_dist_m):
    """Reserve exact IDs, then maximize anonymous TP and minimize total distance."""
    matched = {}
    used = set()
    # The highest-confidence duplicate of a named prediction retains the ID,
    # even when its error is large or the anonymous distance gate is enabled.
    for i, gt in enumerate(truth):
        if gt.get("object_id") is None:
            continue
        for j, pred in enumerate(detections):
            if j not in used and gt["object_id"] == pred.get("object_id"):
                matched[i] = j
                used.add(j)
                break

    rows = [i for i in range(len(truth)) if i not in matched]
    cols = [j for j in range(len(detections)) if j not in used]
    if not rows or not cols:
        return matched, used

    cost = []
    scale = 1.
    for i in rows:
        gt = truth[i]
        a = _truth_xy(gt)
        row = []
        for j in cols:
            pred = detections[j]
            b = _verified_xy(gt, pred)
            distance = math.dist(a, b) if a and b else math.inf
            if ((gt.get("object_id") is not None and pred.get("object_id") is not None)
                    or (max_match_dist_m is not None and distance > max_match_dist_m)):
                row.append(None)
            else:
                row.append(distance)
                if math.isfinite(distance):
                    scale = max(scale, distance)
        cost.append(row)

    # All metric costs lie in [0, 1]. Each penalty exceeds the total cost
    # of any assignment using only the cheaper kinds of edges.
    unlocalized = min(len(rows), len(cols)) + 1
    forbidden = unlocalized ** 2
    for row in cost:
        for j, distance in enumerate(row):
            row[j] = (forbidden if distance is None else
                      unlocalized if math.isinf(distance) else distance / scale)
    for i, j in _assignment(cost):
        if cost[i][j] != forbidden:
            matched[rows[i]] = cols[j]
            used.add(cols[j])
    return matched, used


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def evaluate_c01(ground_truth, predictions, *, max_match_dist_m=None, tol_m=.5):
    """Return separate synthetic and real C01 reports.

    Rows require synthetic (bool), scene, capture_id and category. object_id,
    image_ref, map_epoch and metric coordinates are optional. Also accepts
    §2.2 capture records with gt_annotations and PatrolEvent predictions.
    Use raw predictions before human review. For anonymous objects the score
    measures class counts per frame by default. With max_match_dist_m, an
    anonymous pair needs comparable coordinates within the requested radius.
    Exact ID matches always contribute their full localization error.

    Coverage = verified TP with map coordinates / all positive ground truths.
    RMSE uses only comparable XY pairs, with GT from the visible surface.
    Undefined ratios and empty RMSE are None, never a perfect score.
    """
    tol_m = _real(tol_m, low=0)
    if max_match_dist_m is not None:
        max_match_dist_m = _real(max_match_dist_m, low=0)
    truth = _group(ground_truth, False)
    detected = _group(predictions, True)
    reports = {
        key: {"synthetic": synthetic, "per_class": {}, "false_positives": [], "false_negatives": []}
        for key, synthetic in (("real", False), ("synthetic", True))
    }
    for key in sorted(truth.keys() | detected.keys()):
        synthetic, scene, capture_id, category = key
        gt, pred = truth[key], detected[key]
        table = reports["synthetic" if synthetic else "real"]
        metrics = table["per_class"].setdefault(category, {
            "tp": 0, "fp": 0, "fn": 0, "localized": 0, "errors": [],
        })
        matched, used = _match(gt, pred, max_match_dist_m)
        metrics["tp"] += len(matched)
        metrics["fp"] += len(pred) - len(used)
        metrics["fn"] += len(gt) - len(matched)
        table["false_positives"].extend(p for j, p in enumerate(pred) if j not in used)
        table["false_negatives"].extend(t for i, t in enumerate(gt) if i not in matched)
        for i, j in matched.items():
            xy = _verified_xy(gt[i], pred[j])
            if xy is None:
                continue
            metrics["localized"] += 1
            surface = _truth_xy(gt[i])
            if surface is not None:
                metrics["errors"].append(math.dist(surface, xy))
    for table in reports.values():
        for counts in table["per_class"].values():
            tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
            errors = sorted(counts.pop("errors"))
            n = len(errors)
            # Linear interpolation at rank (n - 1) * .95, including n == 1.
            rank = .95 * (n - 1)
            lo, hi = math.floor(rank), math.ceil(rank)
            counts.update(
                samples=tp + fn, predictions=tp + fp,
                precision=_ratio(tp, tp + fp), recall=_ratio(tp, tp + fn),
                localization_coverage=_ratio(counts["localized"], tp + fn),
                tp_localization_coverage=_ratio(counts["localized"], tp),
                rmse_samples=n,
                rmse_m=math.hypot(*errors) / math.sqrt(n) if n else None,
                localized_within_tol=sum(e <= tol_m for e in errors),
                median_error_m=median(errors) if n else None,
                p95_error_m=errors[lo] + (rank - lo)*(errors[hi]-errors[lo]) if n else None,
                max_error_m=errors[-1] if n else None,
            )
    return reports
