"""Omega vision and navigation for Python 3.9+.

Run the local console from the repository root with
`PYTHONPATH=src python3 -m patrol_vn.console --image-root build/patrol`.
The default ledger is build/patrol/events.json. Archive uniquely named images
under the image root before reporting their references. The HTTP process
records externally executed rechecks and issues no commands to hardware.

For an integrated controller, pass a MissionFSM to EventStore and serialize
sensor callbacks with store.mission_lock. Call ledger methods outside this lock
and use store.drain_commands() for delivery. Pass trusted local times to the
mission via now_s or received_at_s. Use mission_fsm.load_route with explicit observation
bearings and checkpoint insertions. Feed the original, uncropped metric stream
to DepthGuard. Keep RGB-aligned depth separate for the vision pipeline.

At verified standstill, pass **mission.capture_context(timestamp_s, poses) to
vision_pipeline.capture along with the image and calibration metadata. Submit
inference outside the motion loop and resolve with current epochs. Store new
events and any recheck result independently. Review records and historical
captures are excluded from inference inputs. See tests/test_adversarial_suite.py
for a complete simulated workflow and docs/interface_contract.md for the wire
format. Use one monotonic time base for each mission.
"""
