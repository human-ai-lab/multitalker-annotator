# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A browser annotator (local by default; `--serve` makes it a shared server) for multi-speaker recordings made by the sibling recorder repo
(`../multitalker-recorder`, github.com/human-ai-lab/multitalker-recorder). FastAPI backend + a
single-page vanilla-JS frontend (no build step, no bundler, no npm). Two modes share one page and one backend:

- **Default mode**: per-segment four-line Japanese transcription (漢字 / よみ / 高低 pitch / romaji), one emotion,
  optional ratings. Writes `transcript.json` + `transcript.tsv`.
- **Pilot mode** (`--pilot DIR --pilot-id Pn --annotator rN [--second]`): the HAI001 pilot's three tasks
  (segmentation review, transcription, QA) on top of the HAI001-dataset `corpus` package's files.

`README.md` is detailed and accurate on user-facing behaviour (file formats, protections, pilot rules); read the
relevant section rather than re-deriving it.

## Commands

There is no `.venv` checked in; create one first.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt     # runtime deps + pytest + httpx
.venv/bin/python -m tools.annotate ../multitalker-recorder/recordings/<session>   # run (http://127.0.0.1:8765/annotate)
.venv/bin/python -m tools.annotate --recover <session>     # restore newest readable transcript.json backup
.venv/bin/python -m tools.reading "今日は東京へ行きます。"     # try the yomigana/romaji drafter
.venv/bin/python -m pytest                                  # all tests
.venv/bin/python -m pytest tests/test_transcript.py::test_missing_track_keeps_its_segments   # one test
```

No linter or formatter is configured. `requirements-ai.txt` (faster-whisper, sherpa-onnx, soxr) is only for
`tools.asr_draft`; `--engine haas` needs Haas-ASR's own environment (`../Haas-ASR/.venv`, see README), not this one.

Tests use only synthetic fixtures (`tests/conftest.py`: `make_session`, tiny WAVs, `FakeOverlap` standing in for
`corpus.overlap`). Tests against `../HAI001-dataset` and `../multitalker-recorder` (or `RECORDER_REPO=`)
are skipped when those checkouts are absent. There are no frontend/JS tests; UI changes are covered only through the
HTTP API tests.

## Architecture

**Backend (`tools/`)**
- `annotate.py`: the launcher (`main`) and `make_router`, the whole HTTP API under `/api/annotate/...`
  (sessions list, session info, audio/video with Range, waveform peaks, Auto-segment `draft`, `reading`, `PUT transcript`).
  Also holds session-layout helpers (`timeline` picks `aligned/` vs raw tracks; `track_files`, `emotion_ranges`) and
  `save_transcript`. When `pilot` is passed to `make_router`, the same routes switch to pilot behaviour
  (`pilot_mod.state` / `pilot_mod.save`) and `pilot.make_router` adds `/qa` and `/timelog`.
- `pilot.py`: pilot-mode logic. Key concept: **turns vs speech**. Turns (VAD segments merged across ≤1 s gaps) carry
  the text; the corrected speech intervals are stored separately per device in the work file and exported as a
  top-level `speech` array, and overlap flags derive from speech, not turn edges. `reconcile_speech` /
  `update_removed` keep speech consistent through split/delete/Undo. Work files record role/annotator and
  fingerprints of `vad.json`/`draft.json`/alignment, and refuse to resume if any changed.
- `serve.py` / `auth.py` / `schedule_meta.py`: the shared-server mode (`--serve`, see README "Shared server"). `Serve` decides
  per request who may open a recording (conflict of interest, assignments), which pilot workspace they use
  (`Serve.pilot_for` builds a `Pilot` per request; the closure-bound `pilot` of `make_router` is only the local mode) and
  which transcript file is theirs (`transcript_<code>`). `auth.install` is the login gate and cross-site check; its only
  backends: `dev:<id>` (loopback only) and `accounts` (`accounts.py` store + `login.py` routes + `mailer.py`; passwords only as scrypt hashes,
  reset tokens only as hashes, SMTP credentials only from env or a chmod-600 `.annotator/smtp.json`, never logged or shown). `Directory` (`--assignments FILE`) is the offline stand-in for the scheduler; `schedule_client.SchedulerDirectory` is the live one
  (background refresh, last answer cached). `--auth scheduler` = `login.SchedulerAuth` (token hand-off, `jwtlite`); `progress.Progress` records and reports
  per-assignment status. The scheduler side is only proposed (comment on recorder PR #8): develop against `tools/stub_scheduler.py`, and keep the two in step.
- `fsio.py`: every write of the annotator's own files goes through here (atomic temp+rename, `.bak1..3`, "missing =
  new but unreadable ≠ new" via `Unreadable`, `recover`). Don't write `transcript.json` / `work_*.json` any other way.
- `reading.py`: yomigana/romaji drafts via fugashi + unidic-lite (optional; the page degrades to manual typing).
- `asr_draft.py`: first-draft ASR (whisper / sherox / haas). Pilot mode writes `PILOT/<id>/draft.json` once and refuses
  to overwrite; default mode writes `asr_draft.json` for the segments Auto-segment *will* make. Haas runs per-speaker
  focus mode with voiceprints taken from solo regions of `vad.json` (pilot) or, in default mode with pause-based segments and several wearers,
  from `level_segments` (a copy of `draft_rttm`'s per-frame level rule; `tests/test_asr_default.py` checks the two agree).
- `draft_rttm.py`, `utterances.py`, `static/emotions.js`, `static/app.css`: **verbatim copies of the recorder's files**.
  `tests/test_recorder_compat.py` fails if they drift (emotion ids are shared data). Edit them in the recorder repo
  and copy over; don't diverge here.

**Frontend (`static/annotate.{html,js,css}`)**: one ~1700-line ES module. Canvas waveform lanes per device, segment
list with per-row editors, undo stack (`pushUndo`/`doUndo`/`changed`), debounced autosave (`save`). Pilot UI is the
same file gated on a `PILOT` object (`pilotInit`, timer, QA panel). Morae/pitch/devoicing logic (`morae`, `setKana`)
lives only in JS.

**Cross-layer invariants to keep in mind**
- Save protocol: the page sends `{rev, writer, segments}` (on a shared server also `as`, the annotator it was opened as; `Serve.bound` refuses a mismatch). The server writes `transcript.tsv` first, `transcript.json`
  last (its `rev` is the commit), and distinguishes its own lost-answer retry (matching `digest`/`writer`) from another
  window's write (409). Segments for a device with no audio are not sent by the page and are carried over server-side.
- Several rules exist twice, in Python and JS, and must change together: default-emotion choice (`_emotion_for` ↔
  `tappedEmotion`), the ratings schema (`RATINGS`/`FLAGS` ↔ `RATING_SCALES`), devoiced ＊ ↔ `D` ↔ capital-vowel romaji.
- Output column order (`transcript.tsv`) is `speaker, device, start_s, end_s, dur_s, emotion, text, kana, pitch, romaji`
  then the ratings; downstream tools read it.
- Shared server: **never read or write another annotator's file** (`transcript_<code>`, `work_<code>`, `final*.json`), and every
  route that touches a recording goes through `find(request, sid)` (login, conflict of interest, assignment). Files keep
  speaker **ids**, never real names. The dev login must stay loopback-only.
- Pilot mode refuses unaligned multi-device sessions and serves exactly one recording; the server binds 127.0.0.1 only.
- `recordings/` and `PILOT/` are git-ignored session data (real participants); never commit them.
