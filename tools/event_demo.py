"""Generate synthetic Omega patrol records. No hardware, images or network needed."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree


RIVER_STEPS = ["发现", "通知", "处置", "确认", "推送", "下一任务"]


def picture(out, key, label):
    """Write a labelled placeholder, never a camera frame."""
    ref = f"images/{key}.svg"
    svg = ElementTree.Element("svg", xmlns="http://www.w3.org/2000/svg",
                              width="640", height="320", viewBox="0 0 640 320")
    ElementTree.SubElement(svg, "rect", width="640", height="320", fill="#112F43")
    lines = [(72, "SYNTHETIC  /  合成占位图", "#7DE2CC"), (164, key, "#FFFFFF"),
             (230, label, "#FFFFFF")]
    for y, text, color in lines:
        ElementTree.SubElement(svg, "text", x="36", y=str(y), fill=color,
                              style="font: 28px sans-serif").text = text
    ElementTree.ElementTree(svg).write(out / ref, encoding="utf-8")
    return ref


def event(out, key, category, t):
    return {
        "id": key, "synthetic": True, "category": category,
        "location": {"scene": "mall" if key.startswith("M") else "river",
                     "waypoint": "P" + key[-1], "offset_xy_m": [0.2, 0.0]},
        "time_s": t, "image": picture(out, key, category),
    }


def mall_demo(out):
    # Review choices are scripted inputs, not classifier predictions.
    cases = [
        ("M01", "通道占用", "确认", "通道占用", "秩序组", ["销项"]),
        ("M02", "通道占用", "改判", "杂物堆放", "清运组", ["退回整改", "销项"]),
        ("M03", "地面脏污或积水", "误报", None, None, []),
        ("M04", "设施外观异常", "确认", "设施外观异常", "维修组", ["销项"]),
    ]
    records, orders = [], []
    for i, (key, raw, decision, final, team, results) in enumerate(cases):
        t = 100 * i
        row = event(out, key, raw, t)
        row["review"] = {"decision": decision, "category": final, "time_s": t + 5}
        records.append(row)
        if decision == "误报":
            continue
        order = {"id": f"WO-{key}", "event_id": key, "category": final,
                 "assigned_to": team, "assigned_s": t + 10, "checks": []}
        for j, result in enumerate(results, 1):
            check_time = t + 10 + 30 * j
            order["checks"].append({
                "rectified_s": check_time - 10, "revisited_s": check_time,
                "result": result, "image": picture(out, f"{key}-check-{j}", result),
            })
        order["status"] = results[-1]
        orders.append(order)
    count = len(orders)
    closed = sum(o["status"] == "销项" for o in orders)
    report = {
        "orders_created": count,
        "orders_rectified": sum(bool(o["checks"]) for o in orders),
        "orders_closed": closed,
        "returned_checks": sum(c["result"] == "退回整改" for o in orders for c in o["checks"]),
        "closure_rate": closed / count if count else None,
    }
    return {"events": records, "orders": orders, "report": report}


def river_demo(out):
    records = []
    for i, category in enumerate(["包裹占道", "滞留人员", "落水"], 1):
        t = 100 * i
        row = event(out, f"R{i:02d}", category, t)
        row["steps"] = [{"action": action, "time_s": t + j * 10}
                        for j, action in enumerate(RIVER_STEPS)]
        records.append(row)
    selected = records[0]["id"]
    return {"events": records, "designated_id": selected,
            "recheck": {"event_id": selected, "time_s": 400, "result": "销项",
                        "image": picture(out, f"{selected}-recheck", "指定复查销项")}}


def validate(out, data):
    mall, river = data["mall"], data["river"]
    events = mall["events"] + river["events"]
    if len({e["id"] for e in events}) != len(events):
        raise ValueError("Duplicate event ID")
    for e in events:
        if not e["category"] or not e["location"]["waypoint"] or e["time_s"] < 0:
            raise ValueError("Missing event metadata")
    expected = {e["id"]: e["review"]["category"] for e in mall["events"]
                if e["review"]["decision"] != "误报"}
    orders = mall["orders"]
    if len(orders) != len(expected) or {o["event_id"]: o["category"] for o in orders} != expected:
        raise ValueError("Orders do not match accepted reviews")
    if len(river["events"]) != 3 or len({e["category"] for e in river["events"]}) != 3:
        raise ValueError("Expected three distinct river cases")
    for e in river["events"]:
        if [s["action"] for s in e["steps"]] != RIVER_STEPS:
            raise ValueError("Incomplete river workflow")
    selected = river["designated_id"]
    if selected not in {e["id"] for e in river["events"]} or river["recheck"]["event_id"] != selected:
        raise ValueError("Invalid recheck reference")
    checks = [c for order in orders for c in order["checks"]]
    for item in events + checks + [river["recheck"]]:
        path = out / item["image"]
        if path.resolve().parent != (out / "images").resolve() or not path.is_file():
            raise ValueError("Invalid image reference")
        if "SYNTHETIC" not in path.read_text(encoding="utf-8"):
            raise ValueError("Unmarked image")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/events"))
    out = parser.parse_args().out
    (out / "images").mkdir(parents=True, exist_ok=True)
    data = {"synthetic": True, "clock": "simulated_seconds",
            "mall": mall_demo(out), "river": river_demo(out)}
    validate(out, data)
    target = out / "events.json"
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Synthetic records validated: {target}")


if __name__ == "__main__":
    main()
