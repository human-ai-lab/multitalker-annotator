"""What the recorder's scheduler integration (multitalker-recorder PR #8) writes into session.json.

A scheduled recording has a top-level `schedule` block (sessionId, team, sessionNumber, startTime, durationMinutes,
participants = the scheduler's user ids, version, ...) and each speaker device's `speaker_id` is the participant's
scheduler user id. Names are deliberately not in session.json, so they come from the annotator's own directory
(tools.serve.Directory). Everything here is pure: no network, no files.
"""
from __future__ import annotations


def schedule_info(meta: dict) -> dict | None:
    """The part of the `schedule` block an annotator's page may show (no participant ids); None if not scheduled."""
    sch = meta.get("schedule")
    if not isinstance(sch, dict):
        return None
    return {"session_id": sch.get("sessionId"), "team": sch.get("team"), "session_number": sch.get("sessionNumber"),
            "start_time": sch.get("startTime"), "duration_minutes": sch.get("durationMinutes"),
            "participants": len(sch.get("participants") or [])}


def participants(meta: dict) -> set[str]:
    """Ids of the people who spoke in the recording: the schedule's participants plus every device's speaker_id
    (a manual recording has no schedule block, but its speaker ids may still be user ids)."""
    sch = meta.get("schedule")
    ids = {str(p) for p in (sch.get("participants") or [])} if isinstance(sch, dict) else set()
    ids |= {str(d["speaker_id"]) for d in meta.get("devices", {}).values() if isinstance(d, dict) and d.get("speaker_id")}
    return ids


def spoke_in(meta: dict, ids) -> bool:
    """Conflict of interest (HAI001 design: never assign an annotator to a recording they spoke in). `ids`: one id, or all
    the ids a person may be recorded under. Upper and lower case count as the same: refusing too much shows at once, and
    letting a speaker in does not."""
    mine = {str(i).casefold() for i in ([ids] if isinstance(ids, str) else ids) if i}
    return bool(mine & {p.casefold() for p in participants(meta)})
