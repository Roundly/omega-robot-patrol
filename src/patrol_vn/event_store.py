"""Thread-safe, single-process event ledger. One owner per JSON file.

Snapshots contain the original observation, immutable attempt history and the
request log in dispatch order. On restart only unfinished requests are replayed.
Serialize live sensor callbacks with store.mission_lock. Call ledger methods
outside that lock. Ledger transactions may briefly enter the mission lock, but
mission feedback and command delivery never wait for the ledger lock.
"""
from __future__ import annotations

import json
import os
import posixpath
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from urllib.parse import urlsplit

from .contracts import (CaptureBundle, Intrinsics, MALL_CATEGORIES, ObservationPose,
                        PatrolEvent, Pose2D, RecheckRequest, RecheckResult,
                        ReviewRecord, RIVER_CATEGORIES, RIVER_STEPS, RiverStep, WorkOrder,
                        _earliest_result_time_s, _epoch, _real)
from .evaluation import evaluate_c01
from .mission_fsm import MissionFSM

__all__ = ["EventStore", "event_from_dict", "event_to_dict", "request_from_dict", "evaluate_c01"]

_TEAMS = {"通道占用": "秩序组", "杂物堆放": "清运组", "地面脏污或积水": "保洁组",
          "设施外观异常": "维修组", "落水": "应急救援组"}
_STATUS = {"still_abnormal": "退回整改", "cleared": "销项", "unobservable": "待复查"}


class Conflict(ValueError):
    """The requested change would overwrite evidence or violate workflow order."""


def _canonical_image_ref(ref: str, image_root=None) -> str:
    """Use the same local identity for evidence lookup and deduplication."""
    if "://" in ref:
        url = urlsplit(ref)
        if url.scheme:
            path = posixpath.normpath("/" + url.path.lstrip("/"))
            return url._replace(path=path).geturl()
    local = ref.replace("\\", "/")
    norm = posixpath.normpath(local).replace("//", "/")
    # Check before joining to the root. A path can leave it and re-enter
    # via a sibling or the root's own name, even with no symlinks.
    if norm == ".." or norm.startswith("../") or (local.startswith("/") and ".." in local.split("/")):
        raise Conflict("image reference escapes evidence root")
    if image_root is None:
        return norm
    try:
        root = Path(image_root).resolve()
        path = (root / norm).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise Conflict("invalid image reference") from exc
    if root not in path.parents:
        raise Conflict("image reference escapes evidence root")
    return str(path)


def _category(scene, category):
    if category not in (MALL_CATEGORIES if scene == "mall" else RIVER_CATEGORIES):
        raise ValueError("invalid category for scene")
    return category


def event_to_dict(event):
    row = asdict(event)
    cap = event.original_capture
    row.update(id=row.pop("event_id"), time_s=cap.timestamp_s, image=cap.image_ref,
               map_epoch=cap.map_epoch,
               location=dict(scene=cap.scene, waypoint=cap.waypoint_id,
                             offset_xy_m=row.pop("offset_xy_m")))
    return row


def _observation(row, synthetic):
    return ObservationPose(**{"synthetic": synthetic, **row})


def request_from_dict(data):
    row = dict(data)
    row["recheck_pose"] = _observation(row["recheck_pose"], row["synthetic"])
    return RecheckRequest(**row)


def _bind_request(req, event):
    """Bind both new requests and pre-v10 ledger entries to the reviewed observation."""
    revised = event.review and event.review.decision == "改判"
    original = event.review.original_category if revised else event.category
    if req.original_category is not None and req.original_category != original:
        raise Conflict("original category does not match observation")
    if original == "落水":
        raise Conflict("water emergency requires remote escalation")
    if revised and req.original_category is None:
        req = replace(req, original_category=original)
    if req.map_epoch is None:
        req = replace(req, map_epoch=event.map_epoch)
    return req


def event_from_dict(data):
    """Read §2.3 events, checking denormalized fields against the frozen image."""
    row = dict(data)
    synthetic = row["synthetic"]
    if "id" in row:
        if row.get("event_id", row["id"]) != row["id"]:
            raise ValueError("conflicting event identifiers")
        row["event_id"] = row.pop("id")
    raw = dict(row["original_capture"])
    raw["base_pose"] = Pose2D(**raw["base_pose"])
    if raw.get("intrinsics") is not None:
        raw["intrinsics"] = Intrinsics(**raw["intrinsics"])
    cap = row["original_capture"] = CaptureBundle(**{"synthetic": synthetic, **raw})
    loc = row.pop("location", {})
    for key, value in (("scene", cap.scene), ("time_s", cap.timestamp_s),
                       ("image", cap.image_ref), ("map_epoch", cap.map_epoch)):
        if row.pop(key, value) != value:
            raise ValueError("conflicting " + key)
    if loc.get("scene", cap.scene) != cap.scene or loc.get("waypoint", cap.waypoint_id) != cap.waypoint_id:
        raise ValueError("conflicting event location")
    if "offset_xy_m" in loc:
        row["offset_xy_m"] = loc["offset_xy_m"]
    if row.get("recheck_pose") is not None:
        row["recheck_pose"] = _observation(row["recheck_pose"], synthetic)
    if row.get("review") is not None:
        row["review"] = ReviewRecord(**row["review"])
    if row.get("work_order") is not None:
        order = dict(row["work_order"])
        order["attempts"] = tuple(RecheckResult(**a) for a in order["attempts"])
        row["work_order"] = WorkOrder(**order)
    row["steps"] = tuple(RiverStep(**{"synthetic": synthetic, **s}) for s in row.get("steps", ()))
    return PatrolEvent(**row)


class EventStore:
    def __init__(self, path, *, mission=None, clock=None, image_root=None):
        if clock is not None and not callable(clock):
            raise ValueError("invalid dispatch clock")
        self._clock = clock
        self.image_root = Path(image_root).resolve() if image_root is not None else None
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.mission_lock = threading.RLock()
        self.lock = self.mission_lock  # Compatibility for existing callback loops.
        self._io_lock = threading.RLock()
        self._dirty = False
        self._publishing_result = False
        self._events = {}
        self._requests = {}
        self._dispatched_s = {}
        self._awaiting_activation = set()
        self._needs_recovery_tick = set()
        self._results = {}
        self._invalidated = set()
        self._epochs = {}
        self._external = mission is None
        self.mission = mission if mission is not None else MissionFSM(run_id="dispatch", clock=clock)
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["version"] != 1:
                raise ValueError("unsupported ledger version")
            self._invalidated = set(data["invalidated"])
            self._epochs = data["epochs"]
            self._dispatched_s = {key: _real(t, low=0)
                                  for key, t in data.get("dispatched_s", {}).items()}
            self._awaiting_activation = set(data.get("awaiting_activation", ()))
            self._needs_recovery_tick = self._awaiting_activation.copy()
            for row in data["events"]:
                event = event_from_dict(row)
                self._events[event.scene, event.event_id] = event
                if event.work_order:
                    for result in event.work_order.attempts:
                        self._results[result.request_id] = result
            for row in data["requests"]:
                req = request_from_dict(row)
                req = _bind_request(req, self.get(req.scene, req.event_id))
                self._requests[req.request_id] = req
                if self._pending(req):
                    with self.mission_lock:
                        self._dispatch(req, now_s=self._dispatched_s.get(req.request_id), replay=True)
            self._recover_activation()

    def _save(self):
        data = dict(version=1, epochs=self._epochs, invalidated=sorted(self._invalidated),
                    dispatched_s=self._dispatched_s, awaiting_activation=sorted(self._awaiting_activation),
                    events=[event_to_dict(e) for e in self._events.values()],
                    requests=[asdict(r) for r in self._requests.values()])
        tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                          prefix=".patrol-", delete=False)
        try:
            with tmp:
                json.dump(data, tmp, allow_nan=False, ensure_ascii=False)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, self.path)
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise

    def _sync_directory(self):
        if hasattr(os, "O_DIRECTORY"):
            fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def _persistence_fault(self, reason, *, clock=None):
        # Sample the ledger clock after acquiring mission_lock. The mission
        # need not have a clock of its own.
        self._validate_time(None, clock)
        with self.mission_lock:
            self.mission.inhibit(reason, source="PERSISTENCE_FAULT",
                                 now_s=self._commit_time(self.mission, None, clock))

    def _persist_committed(self, *, clock=None):
        """Flush authoritative state after an irreversible mission transition.

        The caller holds _io_lock. Neither saving nor syncing may hold
        mission_lock since a safety stop must still reach the controller.
        """
        self._validate_time(None, clock)
        self._dirty = True
        try:
            self._save()
            self._sync_directory()
        except BaseException:
            self._persistence_fault("ledger_save_failed", clock=clock)
            raise
        self._dirty = False

    @contextmanager
    def _transaction(self, on_commit=None, *, clock=None):
        self._validate_time(None, clock)
        # Only reversible edits and new dispatch requests use rollback.
        indexes = (self._events.copy(), self._requests.copy(), self._results.copy(),
                   self._invalidated.copy(), self._epochs.copy(), self._dispatched_s.copy(),
                   self._awaiting_activation.copy())
        saving = False
        try:
            yield
            saving = True
            self._save()
        except BaseException:
            (self._events, self._requests, self._results,
             self._invalidated, self._epochs, self._dispatched_s, self._awaiting_activation) = indexes
            if saving:
                self._persistence_fault("ledger_save_failed", clock=clock)
            raise
        # os.replace is the commit point. Reconcile the renamed indexes even
        # if directory sync fails, but inhibit onboard motion before releasing
        # the command lock. Never put fsync on the command delivery path.
        sync_error = None
        try:
            self._sync_directory()
        except BaseException as exc:
            sync_error = exc
        if on_commit is not None:
            saved_times = self._dispatched_s.copy(), self._awaiting_activation.copy()
        with self.mission_lock:
            try:
                accepted = on_commit is None or on_commit() is not False
            except BaseException:
                self._persistence_fault("ledger_commit_failed", clock=clock)
                raise
            if sync_error is not None and not self._external:
                self._persistence_fault("ledger_commit_failed", clock=clock)
        if not accepted:
            # The map changed before a new request could be dispatched.
            (self._events, self._requests, self._results,
             self._invalidated, self._epochs, self._dispatched_s, self._awaiting_activation) = indexes
            self._persist_committed(clock=clock)
        elif on_commit is not None and saved_times != (self._dispatched_s, self._awaiting_activation):
            # The actual dispatch tick is only known after the request was
            # durably committed. Never hold mission_lock for this second save.
            self._persist_committed(clock=clock)
        if sync_error is not None:
            raise sync_error
        if not accepted:
            raise Conflict("mission changed during recheck commit")

    def clear_persistence_fault(self, *, clock=None):
        """Verify durable writes and release only the persistence inhibit."""
        self._validate_time(None, clock)
        with self._io_lock:
            with self.mission_lock:
                if not self._dirty and "PERSISTENCE_FAULT" not in self.mission.active_inhibits:
                    return False
            self._persist_committed(clock=clock)
            with self.mission_lock:
                cleared = self.mission.clear_inhibit("PERSISTENCE_FAULT")
                if cleared and self._external:
                    self.mission.resume(now_s=self._commit_time(self.mission, None, clock))
                activated = self._record_activation()
            if activated:
                self._persist_committed(clock=clock)
            return cleared

    def get(self, scene, event_id):
        with self._io_lock:
            return self._events[scene, event_id]

    def events(self):
        with self._io_lock:
            return tuple(self._events.values())

    def feedback(self):
        with self.mission_lock:
            return self.mission.feedback()

    def drain_commands(self, *, now_s=None, clock=None):
        now_s = self._validate_time(now_s, clock)
        with self.mission_lock:
            now = self._commit_time(self.mission, now_s, clock)
            # Keep the next GOTO queued until the accepted evidence is durable.
            # A concurrent inhibit cancels it and must be delivered immediately.
            if self._publishing_result:
                self.mission._revalidate_commands(now_s=now)
                if self.mission.cancel_pending_goal_id is None:
                    return ()
            return self.mission.drain_commands(now_s=now)

    def _put(self, event):
        self._events[event.scene, event.event_id] = event
        return event

    def add(self, event: PatrolEvent, *, clock=None):
        self._validate_time(None, clock)
        with self._io_lock:
            _category(event.scene, event.category)
            current = self._events.get((event.scene, event.event_id))
            if current:
                raw = current.review.original_category if current.review else current.category
                if event.original_capture != current.original_capture or event.category not in (raw, current.category):
                    raise Conflict("event key already belongs to another observation")
                return current
            if event.review or event.work_order:
                raise ValueError("use review and result transitions")
            if event.scene == "river" and not event.steps:
                event = replace(event, steps=(RiverStep("发现", event.original_capture.timestamp_s,
                                                       event.synthetic),))
            if any(a.time_s > b.time_s for a, b in zip(event.steps, event.steps[1:])):
                raise ValueError("nonmonotonic river workflow")
            epoch = self._epochs.get(self._scope(event.scene, event.synthetic), event.map_epoch)
            if epoch != event.map_epoch:
                event = self._without_coordinates(event)
            with self._transaction(clock=clock):
                return self._put(event)

    def review(self, scene, event_id, decision, *, category=None, time_s=None,
               assigned_to=None, clock=None):
        self._validate_time(None, clock)
        if time_s is not None:
            time_s = _real(time_s, 0)
        with self._io_lock:
            event = self.get(scene, event_id)
            if time_s is None:
                time_s = event.original_capture.timestamp_s
            if time_s < event.original_capture.timestamp_s:
                raise ValueError("review predates capture")
            if event.review:
                if (event.review.decision == decision and
                        (category is None or category == event.review.category)):
                    return event
                raise Conflict("event already reviewed")
            final = None if decision == "误报" else _category(scene, category or event.category)
            review = ReviewRecord(decision, event.category, final, time_s, event.synthetic)
            order = None
            if final:
                order = WorkOrder(f"WO-{scene}-{event_id}", event_id, scene, final,
                                  assigned_to or _TEAMS.get(final, "滨江巡查组"),
                                  time_s, synthetic=event.synthetic)
            with self._transaction(clock=clock):
                return self._put(replace(event, review=review, category=final or event.category,
                                         work_order=order))

    def river_step(self, event_id, action, time_s, *, clock=None):
        self._validate_time(None, clock)
        time_s = _real(time_s, 0)
        with self._io_lock:
            event = self.get("river", event_id)
            if any(step.action == action for step in event.steps):
                return event
            if (len(event.steps) >= len(RIVER_STEPS) or action != RIVER_STEPS[len(event.steps)]
                    or time_s < event.steps[-1].time_s):
                raise Conflict("river step out of order")
            step = RiverStep(action, time_s, event.synthetic)
            with self._transaction(clock=clock):
                return self._put(replace(event, steps=event.steps + (step,)))

    def _pending(self, req):
        return req.request_id not in self._results and req.request_id not in self._invalidated

    def _dispatcher(self, req):
        if self._external and self.mission.synthetic != req.synthetic:
            if self.mission.active_recheck or self.mission.recheck_queue or self.mission.safety_latched:
                raise Conflict("another data source is active")
            return MissionFSM(run_id="dispatch", synthetic=req.synthetic, clock=self._clock)
        return self.mission

    @staticmethod
    def _validate_time(now_s, clock):
        if clock is not None and not callable(clock):
            raise ValueError("invalid dispatch clock")
        return _real(now_s, low=0) if now_s is not None else None

    def _commit_time(self, mission, now_s, clock):
        """Sample under mission_lock after any ledger contention or fsync."""
        active_clock = self._clock if clock is None else clock
        live_now = _real(active_clock(), low=0) if active_clock is not None else mission._live_now()
        if now_s is None:
            return live_now
        return max(now_s, live_now) if live_now is not None else now_s

    def _dispatch(self, req, now_s=None, *, clock=None, replay=False):
        mission = self._dispatcher(req)
        commit_now = self._commit_time(mission, now_s, clock)
        self.mission = mission
        key = req.request_id
        status = mission.request_recheck(req, now_s=commit_now,
                                         recovering=replay and key in self._needs_recovery_tick)
        if replay:
            if status == "queued":
                # This request will receive a real activation in this process.
                self._needs_recovery_tick.discard(key)
            # Evidence captured between the original activation and restart
            # remains admissible only if activation was durably recorded.
            if now_s is not None and key not in self._awaiting_activation:
                mission._recheck_since_s[key] = now_s
        else:
            if commit_now is not None or mission._recheck_since_s[key] > 0.:
                self._dispatched_s[key] = mission._recheck_since_s[key]
            if status == "queued":
                self._awaiting_activation.add(key)
            elif status == "active":
                self._awaiting_activation.discard(key)
        return status

    def _record_activation(self):
        """Persist the later bound when a queued request becomes active."""
        req = self.mission.active_recheck
        if req is None or req.request_id not in self._requests:
            return False
        key = req.request_id
        if key not in self.mission._recheck_activated:
            return False
        stamp = self.mission._recheck_since_s[key]
        if key not in self._awaiting_activation and stamp <= self._dispatched_s.get(key, 0.):
            return False
        self._awaiting_activation.discard(key)
        self._needs_recovery_tick.discard(key)
        self._dispatched_s[key] = stamp
        return True

    def _recover_activation(self, now_s=None, clock=None):
        """Only a crash can erase the actual activation time of an active request."""
        with self.mission_lock:
            req = self.mission.active_recheck
            if req is None or req.request_id not in self._awaiting_activation:
                return
            key = req.request_id
            if key in self._needs_recovery_tick:
                tick = self._commit_time(self.mission, now_s, clock)
                if tick is None:
                    return
                since = self.mission._recheck_since_s
                since[key] = max(since[key], tick)
                self.mission._recheck_activated.add(key)
            if not self._record_activation():
                return
        self._persist_committed(clock=clock)

    def recheck(self, request_id):
        with self._io_lock:
            req = self._requests[request_id]
            if request_id in self._results:
                status = "completed"
            elif request_id in self._invalidated:
                status = "invalidated"
            else:
                with self.mission_lock:
                    status = "active" if self.mission.active_recheck == req else "queued"
            return dict(status=status, request=req, result=self._results.get(request_id))

    def request_recheck(self, req: RecheckRequest, *, now_s=None, clock=None):
        """Dispatch at the later of the caller's tick and the live commit time."""
        now_s = self._validate_time(now_s, clock)
        with self._io_lock:
            e = self.get(req.scene, req.event_id)
            req = _bind_request(req, e)
            if req.request_id in self._requests:
                if self._requests[req.request_id] != req:
                    raise Conflict("request_id collision")
                self._recover_activation(now_s, clock)
                return self.recheck(req.request_id)["status"]
            if (req.synthetic != e.synthetic or req.map_epoch != e.map_epoch
                    or e.loc_status != "verified" or e.target_xy_m is None
                    or req.expected_category != e.category or req.recheck_pose != e.recheck_pose
                    or req.target_xy_m != e.target_xy_m or e.urgent or e.category == "落水"):
                raise Conflict("recheck does not match an eligible observation")
            if e.scene == "river" and len(e.steps) != len(RIVER_STEPS):
                raise Conflict("complete the river workflow before designated recheck")
            order = e.work_order
            if (not order or order.status in ("销项", "复查中")
                    or req.attempt_no != len(order.attempts) + 1):
                raise Conflict("order or attempt not available")
            with self.mission_lock:
                dispatcher = self._dispatcher(req)
                dispatcher.validate_recheck(req)
                epoch = self.mission.map_epoch
                # Include a lower bound even in the first durable request
                # snapshot, then advance it at actual post-sync dispatch.
                earliest = self._commit_time(dispatcher, now_s, clock)
                if earliest is None and dispatcher._clock_s > 0.:
                    earliest = dispatcher._clock_s

            def dispatch_if_current():
                if self.mission.map_epoch != epoch:
                    return False
                return self._dispatch(req, now_s=earliest, clock=clock)

            with self._transaction(on_commit=dispatch_if_current, clock=clock):
                self._requests[req.request_id] = req
                if earliest is not None:
                    self._dispatched_s[req.request_id] = earliest
                    # The first rename alone cannot prove activation. A
                    # crash during dispatch must not backdate new evidence.
                    self._awaiting_activation.add(req.request_id)
                self._put(replace(e, work_order=replace(order, status="复查中")))
            return self.recheck(req.request_id)["status"]

    def finish_recheck(self, result: RecheckResult, *, now_s=None, clock=None, image_root=None):
        now_s = self._validate_time(now_s, clock)
        with self._io_lock:
            req = self._requests[result.request_id]
            e = self.get(req.scene, req.event_id)
            existing = self._results.get(result.request_id)
            if existing:
                if existing != result:
                    raise Conflict("result evidence already recorded")
                return e
            if req.request_id in self._awaiting_activation:
                self._recover_activation(now_s, clock)
                if req.request_id in self._awaiting_activation:
                    raise Conflict("recheck is awaiting activation")
            order = e.work_order
            earliest = order.attempts[-1].time_s if order.attempts else order.assigned_s
            sample = _earliest_result_time_s(result)
            root = self.image_root if image_root is None else image_root
            image_ref = _canonical_image_ref(result.image_ref, root)
            if (sample < max(earliest, self._dispatched_s.get(req.request_id, 0.))
                    or (e.steps and sample < e.steps[-1].time_s)
                    or result.capture_id == e.original_capture.capture_id
                    or image_ref == _canonical_image_ref(e.original_capture.image_ref, root)
                    or any(r.capture_id == result.capture_id
                           or _canonical_image_ref(r.image_ref, root) == image_ref
                           for r in order.attempts)):
                raise Conflict("expected fresh recheck evidence")
            # Validate the immutable candidate before committing the mission.
            try:
                order = replace(order, status=_STATUS[result.outcome],
                                attempts=order.attempts + (result,))
                updated = replace(e, work_order=order)
            except ValueError as exc:
                raise Conflict("result does not match the work order") from exc
            with self.mission_lock:
                commit_now = self._commit_time(self.mission, now_s, clock)
                if not self._pending(req) or not self.mission.finish_recheck(result, now_s=commit_now):
                    raise Conflict("result does not match the active observation")
                self._record_activation()
                self._publishing_result = True
                self._results[result.request_id] = result
                self._put(updated)
            try:
                self._persist_committed(clock=clock)
            finally:
                with self.mission_lock:
                    self._publishing_result = False
                    self.mission._revalidate_commands(now_s=self._commit_time(self.mission, None, clock))
            return updated

    @staticmethod
    def _scope(scene, synthetic):
        return f"{scene}/{int(synthetic)}"

    @staticmethod
    def _without_coordinates(event):
        order = event.work_order
        if order and order.status == "复查中":
            order = replace(order, status="待复查")
        return replace(event, target_xy_m=None, offset_xy_m=None, recheck_pose=None,
                       loc_status="pending_review", review_reason="epoch_mismatch", work_order=order)

    def invalidate_map(self, scene, map_epoch, *, synthetic=True, now_s=None, clock=None):
        """Notify on map replacement. Keep the capture and every completed check."""
        now_s = self._validate_time(now_s, clock)
        map_epoch = _epoch(map_epoch)
        if scene not in ("river", "mall") or type(synthetic) is not bool:
            raise ValueError("invalid map scope")
        # A previous ledger transaction may be stuck on disk. Stop the live
        # controller first, then release the command lock before waiting on it.
        with self.mission_lock:
            if not self._external and self.mission.synthetic == synthetic and (
                    not self.mission.route or self.mission.route[0].scene == scene):
                commit_now = self._commit_time(self.mission, now_s, clock)
                self.mission.invalidate_map(map_epoch, now_s=commit_now)
        with self._io_lock:
            invalidated = {req.request_id for req in self._requests.values()
                           if self._pending(req) and req.scene == scene
                           and req.synthetic == synthetic and req.map_epoch != map_epoch}
            if self._external and invalidated:
                with self.mission_lock:
                    self.mission.discard_rechecks(
                        invalidated, now_s=self._commit_time(self.mission, now_s, clock))
                    self._record_activation()
            # The mission has discarded these requests. Its epoch and the
            # coordinate revocation must survive even a failed first save.
            self._epochs[self._scope(scene, synthetic)] = map_epoch
            for key, e in self._events.items():
                if e.scene == scene and e.synthetic == synthetic and e.map_epoch != map_epoch:
                    self._events[key] = self._without_coordinates(e)
            self._invalidated.update(invalidated)
            self._awaiting_activation.difference_update(invalidated)
            self._needs_recovery_tick.difference_update(invalidated)
            self._persist_committed(clock=clock)

    def stats(self, *, synthetic, scene=None):
        if type(synthetic) is not bool:
            raise ValueError("select synthetic or real data")
        orders = [e.work_order for e in self.events() if e.synthetic == synthetic
                  and (scene is None or e.scene == scene) and e.work_order]
        n = len(orders)
        closed = sum(o.status == "销项" for o in orders)
        checks = [r for o in orders for r in o.attempts]
        return dict(synthetic=synthetic, orders_created=n, orders_closed=closed,
                    orders_rectified=sum(bool(o.attempts) for o in orders),
                    returned_checks=sum(r.outcome == "still_abnormal" for r in checks),
                    unobservable_checks=sum(r.outcome == "unobservable" for r in checks),
                    closure_rate=closed/n if n else None)
