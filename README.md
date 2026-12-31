# multitalker-annotator

A browser page for annotating multi-speaker recordings: a playable waveform per speaker, speech segments you
can drag, and for each segment the text (漢字, よみがな, romaji), the pitch accent, an emotion and optional
ratings. It also has a pilot mode with three annotation tasks for the HAI001 pilot. Everything runs on your
own laptop and nothing is uploaded; or one computer of the lab serves it to several annotators, each with their own
account ([shared server](#shared-server-several-annotators-accounts), [how to set it up](docs/server.md)).

It works on the sessions made by the recorder,
[human-ai-lab/multitalker-recorder](https://github.com/human-ai-lab/multitalker-recorder)
(several iPads recorded at once, aligned to the sample). Keep the recorder next to this repo, or pass the
session folder explicitly.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m tools.annotate ../multitalker-recorder/recordings/<session>
```

Python 3.11 or newer. No certificate, no iPads and no recording server are needed. To get the exact versions the tests were run with
(Python 3.12 or newer), add `-c constraints.txt` to the `pip install`.

Optional: `ffmpeg` (`brew install ffmpeg`) lets the page make a quickly seekable copy of a session's face video.

In the commands below, `recordings/<session>` is a session folder made by the recorder. From this repo that is
`../multitalker-recorder/recordings/<session>` (or any other path you give); `recordings/` here is only
used when you pass no path at all and this repo has such a folder.

> **Moved:** the recorder's server used to serve this page at `https://<laptop-ip>:8443/annotate`. That route is
> gone; this launcher (`http://127.0.0.1:8765/annotate`) is now the only way in.

## Before you annotate a session

Aligning and the speech drafts belong to the recording side. Run them **in the recorder repo**
(`../multitalker-recorder`), then point the annotator at the session:

```bash
cd ../multitalker-recorder
.venv/bin/python -m tools.align      recordings/<session>   # align tracks, correct clock drift
.venv/bin/python -m tools.draft_rttm recordings/<session>   # draft speech + overlap regions
.venv/bin/python -m tools.utterances recordings/<session>   # attach emotion taps to speech segments (optional)
```

This repo carries copies of `tools/draft_rttm.py` and `tools/utterances.py` (Auto-segment uses their code, and
you can run them from here too). The annotator reads `session.json`, `aligned/*.wav`, `aligned/draft.rttm`,
`aligned/utterances.tsv`, `aligned/emotions.tsv` and `aligned/video.json` from the session folder.

`static/emotions.js` is also a copy of the recorder's file. Emotion ids are written into `session.json` by the
recorder and into `transcript.json` here, so **keep the two files identical**.

## Transcribing

A browser page for writing down what each speaker said, next to a playable waveform of their own microphone.

![The transcription page: one waveform per speaker at the top, and below it the speech segments with their four lines](docs/annotate-editor.png)

### Starting it from the command line

```bash
.venv/bin/python -m tools.annotate recordings/<session>    # open one session
.venv/bin/python -m tools.annotate                         # list the sessions in recordings/ and pick one
.venv/bin/python -m tools.annotate /path/to/sessions       # the same, for sessions kept in another folder
```

The command prints the address, opens it in your browser (`http://127.0.0.1:8765/annotate`) and keeps
running until you press Ctrl+C. It runs on the laptop only and needs no certificate and no iPads.

| Option | What it does |
|---|---|
| `--port 9000` | use another port (default 8765), for example when 8765 is already in use |
| `--no-open` | do not open the browser; open the printed address yourself |

For a session with several devices, align it first (in the recorder repo, see above) so that every speaker is on
the same timeline and Auto-segment can tell the speakers apart. Without a path the command looks in `./recordings`,
then in `../multitalker-recorder/recordings`.

The よみ and romaji drafts need the `fugashi` and `unidic-lite` packages (about 250 MB). They are in
`requirements.txt`; if your `.venv` is older than this page, run `.venv/bin/pip install -r requirements.txt`
again. Without them the page still works and you type the よみ yourself.

### The four lines

The page shows one waveform per device and, below it, the list of speech segments. Each segment has four
lines:

![One segment: the text, its reading with ＊ after the devoiced morae, one pitch box per mora, and the romaji](docs/annotate-lines.png)

| Line | What goes in it | Example |
|---|---|---|
| **漢字** | what was said, as normally written | 学生でした。 |
| **よみ** | the reading in hiragana, with a space between words; `＊` after a mora marks a devoiced vowel | がく＊せい でし＊た。 |
| **高低** | pitch accent, one box per mora of the よみ: `L` low, `H` high, `D` devoiced (and low) | `LDHH HDL` |
| **Romaji** | Hepburn, long vowels spelled out; a devoiced vowel is a capital | gakUsei deshIta. |

You only type the first line. When you leave it, the よみ and romaji lines are drafted for you, and you
correct them where the reading is wrong (names and words like 私 or 日本 are common cases). A line you
corrected by hand is not overwritten when you edit the text again; **↻ よみ** rewrites both lines on purpose.
Correcting the よみ line updates the romaji. A line gets an orange edge when something is left over in it
(kanji or digits in the よみ, non-Latin characters in the romaji). Switch **よみ・Romaji** off in the toolbar to
type plain text only, for example for English.

The pitch line is filled in by hand. It always has exactly as many boxes as the よみ has morae (きょ, ん, っ and
ー each count as one). Click a box to step through L → H → D, or put the cursor in the line and type the
letters one after another (`LHHLL…`); ← and → move between morae. High boxes sit high and low boxes sit low,
so the line reads as the pitch contour. When you edit the よみ, the morae that did not change keep their
marks and new ones start empty (saved as `_`).

Devoicing is one fact written three ways, and the page keeps them in step: `＊` in the よみ, `D` in the pitch
line, a capital vowel in the romaji. Set any one of them and the other two follow, as long as the romaji is
still the automatic draft.

### Working through a session

1. **Auto-segment** marks the speech in every track that has no segments yet. It uses `aligned/utterances.tsv`
   if you ran `tools.utterances`, else `aligned/draft.rttm`, else the pauses in each track. For several
   speakers, run `tools.align` and `tools.draft_rttm` first: pauses alone cannot tell a speaker from the
   neighbour's voice in their microphone. Once every speaker has segments, the button asks before it makes all of them
   again. The room mics (`center`, `lav`) hear everybody, so they get segments only when there is no speaker track, or
   when one of the two files names them. A `lav` receiver is one track here, whatever its number of channels: the
   transcript of such a recording does not say who spoke.
2. Fix the segments on the waveform: drag an edge to move it, drag on empty space to add one, and use
   **Split**, **Merge ↓** and **Delete** in the list. **Undo** takes back any of these.
3. Type. **Enter** goes to the next segment and plays it, **Esc** pauses or replays the current one. The
   **Shortcuts** button lists the rest.

**Text from a speech recognizer (optional).** Run `tools.asr_draft` on the session before Auto-segment (no `--pilot`; setup and engines
are under "Pilot mode" below, `--engine haas` follows each speaker's voice):

```bash
../Haas-ASR/.venv/bin/python -m tools.asr_draft recordings/<session> --engine haas      # Haas runs in its own environment
.venv/bin/python -m tools.asr_draft recordings/<session> --engine whisper               # whisper, sherox: after installing requirements-ai.txt
```

It transcribes the segments Auto-segment is going to make and writes `asr_draft.json` next to `transcript.json` (run it again to
replace it). Auto-segment then fills in the text, with the yomigana and romaji drafted from it, wherever the segment's boundaries are exactly
the ones it was made for: if you re-segmented in between, nothing stale is filled in. Each such segment shows **⚠ ASR text: check**, and
the counter says `N ASR text to check` and does not count it as transcribed. Listen, correct the text, then press **R** (or click the
badge) to mark it checked; a segment you split keeps the mark on both halves. The mark is saved with the transcript, not in the
table. The session list does not count such a segment as done either. A session needs to be aligned **before** you run `tools.asr_draft`: the text belongs to the timeline it was made on, so after `tools.align` (or running it again) the page does not use the old file and says so (run `tools.asr_draft` again); a file that cannot be read is reported the same way instead of being skipped silently. Several devices need the aligned timeline. When Auto-segment would cut at the pauses (no `utterances.tsv` or `draft.rttm`), every
track also holds the other speakers' bleed as segments of its own, so no one would ever be alone. With `--engine haas` the voiceprints are
then made from a **level comparison** instead: each track is measured against its own noise floor (so iPads with different gains compare
fairly), and a stretch counts as one speaker's alone when only their track is within 6 dB of the loudest one: the same per-frame rule as
`tools.draft_rttm`, which is why running that first changes nothing for the voiceprints. The segments that get transcribed are the same as
before, which means that with strong crosstalk the pauses still make a segment of the same speech on every track (and so two texts): for any engine, run
`tools.draft_rttm` and `tools.utterances` first (see above): their segments reject crosstalk, but only where the level comparison can tell the
tracks apart. Where both voices reach both mics at levels within about 6 dB of each other it cannot, `draft_rttm` keeps both tracks active, and the
same speech stays on both (and is transcribed twice). There nobody is alone either: those speakers are transcribed without focus, and the run says so.
The voiceprint is taken from stretches that are both a segment of that speaker's own track and the loudest mic; nothing tells speech from other
loud sound there, so a cough or a clap that the pause detector made a segment of can end up in it.

With several devices, clicking a segment plays that speaker's own microphone; **Mix** plays everyone. A track whose WAV cannot be read is
left out with a message, and the others open as usual; so are the taps, the markers or the face videos when their file is damaged. A recording
whose `session.json` cannot be read stays in the list and is marked there.

### Emotions

Every segment has one emotion. It starts as the emotion the speaker had tapped during most of the segment
while recording, or Neutral when nothing was tapped, and you can change it:

- pick another one from the list in the segment's row, or
- select the segment and press **1** to **8** (the order of the list, which is the order in
  `static/emotions.js`).

On the waveform a segment is drawn in the colour of its emotion from its start to its end: a solid span with
the emotion's name in the band above the waveform, and a lighter fill over the waveform itself. When the
emotion changes inside a segment, **Split** it there and set the two halves.

What the participant tapped is never rewritten. It stays in `session.json` (and `aligned/emotions.tsv`) and
shows as a thin strip along the bottom of the lane, so you can compare it with the labels you set.

### Face video and ratings

The panel on the right (switch it with **Face・Affect** in the toolbar) shows the face video and three rating cards:

- **Face**: the selected speaker's face video, muted and following the playhead (playing, paused or after a
  seek). It appears when the session has face video and was aligned with `tools.align`, which writes
  `aligned/video.json`. The first time a video is opened the page may take a few seconds: the server makes a
  copy that browsers can seek in quickly (in `aligned/.cache/`, the picture is not re-encoded).
- **Affect** (affective states): click the **Affect Grid** (after Russell's affect grid) once to set
  **valence** (across: 1 unpleasant … 9 pleasant) and **arousal** (up: 1 sleepy … 9 aroused) together. The four
  corners are Tense · Angry, Excited · Happy, Sad · Bored and Calm · Relaxed, and the middle (5, 5) is neutral.
- **Cognitive** (認知): **engagement** (1 disengaged … 9 engaged; includes attention), **cognitive load**
  (1 effortless … 9 high mental effort) and **certainty** (1 uncertain … 9 confident), plus two yes/no
  switches, **Confused** and **Drowsy**.
- **Social** (対人): **dominance** (1 submissive … 9 dominant: how the speaker acts toward the others, leading
  and interrupting or deferring and following), **rapport** (1 cold, distant … 9 warm, connected) and
  **politeness** (1 blunt, rude … 9 very polite).

All of them rate the selected segment and all are optional. Click a number to set a scale and the same
number again to remove it; each card's **Clear** removes that card's ratings. A rated segment shows them in
its row, affective · cognitive · social, e.g. `V7 A3 · E6 L4 confused · D5 R6 P7` (V valence, A arousal,
E engagement, L cognitive load, C certainty, D dominance, R rapport, P politeness).

The ratings are separate from the emotion label: rate either one, or both. Split gives both halves the
same ratings; Undo takes back a rating like any other edit.

### What it saves

Everything is saved as you type, in `aligned/` if the session is aligned and in the session folder otherwise:

- `transcript.tsv`: `speaker, device, start_s, end_s, dur_s, emotion, text, kana, pitch, romaji, valence,
  arousal, engagement, cognitive_load, certainty, confused, drowsy, dominance, rapport, politeness`. The
  columns of `utterances.tsv` plus the four lines and the ratings; `emotion` is the segment's emotion as set
  on the page. `pitch` has one letter per mora, grouped like the words in `kana`. A scale nobody set is
  empty; `confused` and `drowsy` are `1` when switched on, otherwise empty.
- `transcript.json`: the same segments, which the page loads again next time.

`speaker` is the participant's ID as the recorder has it, or the device's name if none was typed in; the recorder's AI voice is `AI` (any
further one has its device's name in capitals). The tables have no quoting: a tab or a line break inside a text is written as a space.

On a [shared server](#shared-server-several-annotators-accounts) the files are `transcript_<code>.json` and `.tsv`, one pair per annotator. The two kinds
do not know about each other: to go on with a local `transcript.json` as annotator `r1` on the server, copy it to `transcript_r1.json` before they open the recording.

Align a session before you transcribe it. A transcript made on the unaligned tracks stays in the session
folder and is not moved onto the aligned timeline; the page says that it is there.

**Your work is protected:**

- *A missing track.* If a device's audio is gone (a deleted or not-yet-aligned WAV), the page cannot show that
  speaker, but their segments are **kept** in `transcript.json` on every save and a banner says how many are
  hidden. They come back when the audio does.
- *Unreadable is not new.* No `transcript.json` means a new transcript. A file that exists but cannot be read
  (cut off, not JSON) is never treated as new: the page says so, the session list shows "transcript unreadable",
  and nothing is saved over it.
- *Backups.* Before each save the previous readable `transcript.json` is kept as `transcript.json.bak1` (the three
  newest: `.bak1` .. `.bak3`). Restore with `python -m tools.annotate --recover <session folder>`: the unreadable
  file is moved aside to `transcript.json.corrupt-<time>` (never deleted) and the newest readable backup is put in
  its place.
- *Earlier versions.* The three backups are only the last seconds of typing. A state is also kept about every 20 minutes of work, and one before
  any save that drops many segments or texts at once, in `.history/` next to the transcript (the newest 48, then one a day for 120 days):

  ```bash
  .venv/bin/python -m tools.annotate --versions <session folder>            # list them
  .venv/bin/python -m tools.annotate --restore <version> <session folder>   # go back to one; the present state is kept as a version too
  ```

  For a shared server's `transcript_<code>.json` add `--annotator <code>` to `--recover`, `--versions` and `--restore`; for the pilot's
  `work_<annotator>.json` add `--pilot`, `--pilot-id` and `--annotator` (and `--second`). Reload the page afterwards.
- *Nothing typed is lost.* A page that cannot save says so and why, keeps what was typed and goes on trying: when the server or the network is away,
  when the sign-in has ended (sign in again in another tab and come back), or when the disk is full. If the recording was changed in another window
  meanwhile, **Download what is on this page** saves this window's text as a table before you reload.
- *Retries.* `transcript.tsv` is written first and `transcript.json` last; the JSON's revision is the commit. If a
  save fails half way, the page's retry is accepted. A retry of a save that did go through (its answer was lost) is
  recognised and is not reported as "changed in another window".
- *Default emotion.* A new segment starts with the emotion tapped for the longest **total** time inside it (two
  2 s stretches of one emotion beat one 3 s stretch of another; a tie goes to the one tapped first).

To see the drafted よみ and romaji for a sentence without opening the page:

```bash
.venv/bin/python -m tools.reading "今日は東京へ行きます。"
# きょう は とうきょう へ いきます。
# kyou wa toukyou e ikimasu.
```

## Tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
npm install --no-save playwright && npx playwright install chromium   # once, for the tests in a real browser (optional, needs node)
```

All fixtures are synthetic (tiny generated WAVs and hand-written JSON). Pilot tests use a stand-in with the logic of
HAI001's `corpus.overlap`; a few tests also run against the real `../HAI001-dataset` and against the recorder
(`../multitalker-recorder`, or `RECORDER_REPO=...`) when they are checked out, and are skipped otherwise.
The recorder tests check that the files copied here (`emotions.js`, `app.css`, `draft_rttm.py`, `utterances.py`) are identical to
the recorder's, that the recorder still writes what this tool reads, and that its scheduler still signs people in the way this server expects.
The browser tests (`tests/browser.js`) edit, save, sign out and in, and run the pilot's tasks in Chromium; without node and Playwright they are skipped.
On GitHub every push is tested with the recorder next to it (`.github/workflows/tests.yml`).

## Pilot mode (three tasks, for the HAI001 pilot)

The same page can run the pilot's annotation tasks (segmentation review, transcription, QA) on top of the files
of the HAI001-dataset `corpus` package, instead of the four-line Japanese editor:

```bash
python -m corpus vad session.json -o PILOT/P1/vad.json        # segments + crosstalk_suspect flags (HAI001 repo)
# ASR first draft. One-time setup for either engine: uv pip install -p .venv -r requirements-ai.txt
# ASR first draft (faster-whisper) on the merged turns, written once to PILOT/P1/draft.json before anyone edits:
.venv/bin/python -m tools.asr_draft recordings/<session> --pilot PILOT --pilot-id P1 --model large-v3 --language ja
# or, Japanese only, no GPU, ~15x faster: the sherox toolkit's (github.com/bagustris/sherox, expected at ../sherox) NeMo Parakeet CTC (sherpa-onnx is in requirements-ai.txt):
.venv/bin/python -m tools.asr_draft recordings/<session> --pilot PILOT --pilot-id P1 --engine sherox
# or Haas-ja (Japanese only, GPU or CPU), which follows each speaker's voice so the other person's voice in their mic stays out of the draft (see "Haas first draft" below):
../Haas-ASR/.venv/bin/python -m tools.asr_draft recordings/<session> --pilot PILOT --pilot-id P1 --engine haas
.venv/bin/python -m tools.annotate recordings/<session> --pilot PILOT --pilot-id P1 --annotator r1
.venv/bin/python -m tools.annotate recordings/<session> --pilot PILOT --pilot-id P2 --annotator r2 --second
python -m corpus pilot-report PILOT --speakers 30             # (HAI001 repo)
```

`--corpus /path/to/HAI001-dataset` says where the `corpus` package is (default: `../HAI001-dataset`). The speaker ids
in `vad.json` must match the iPads' device names or participant IDs. Run `python -m tools.align` in the recorder repo first (pilot mode
refuses an unaligned session with several devices) and point `recordings.near` of the session JSON at the tool's
`aligned/<device>.wav`, so the VAD flags and the page's timeline are the same. Both `vad.json` and `draft.json` must
exist before the page starts. The page starts only if every speaker has a device and every device has its aligned
audio (otherwise turns would be left out of the export). One server serves one recording: the others cannot be
opened or saved while it runs.

- **Segmentation review**: the page starts on the *flagged queue*: turns that contain a VAD segment flagged
  `crosstalk_suspect`. Fix the edges, delete false speech, add missed speech, then **✓ Reviewed, next** (`R`).
- **Transcription**: one text line per turn, starting from `draft.json`. **(F …)**, **(B …)** (Alt+F / Alt+B wrap the
  selection), **(LAUGH)**, **(NOISE)** and **(?)** insert the tags `corpus.text` knows. Pressed again inside its own tag, the button takes the
  tag off; inside the other one it changes it (tags do not nest there). Ctrl+Z works on them.
  Draft text nobody has checked shows **⚠ ASR text: check** and does not count as transcribed (on the page, in the session list or in
  the progress report). Correcting the text clears it; if the draft is right as it is, press **✓ Text checked, next** (`R`) or click the
  badge. The mark is kept in the work file only, never exported; in a work file from before it existed, all text counts.
- **QA**: saves what the page shows, then runs `corpus validate` on it and lists the problems; click one to jump to the turn.
  If the save did not go through, nothing is checked.
- **Timer**: pick a task, Start / Pause / **Stop & log**. A block is appended to `PILOT/timelog.csv` as
  `annotator,session_id,task,minutes,note,role`. Changing task stops and logs the running block. **Training** blocks are not logged.
  `role` is `primary`, or `independent` for a `--second` run; `corpus pilot-report` needs it. A log written before this column is
  upgraded at the next block (the old file is kept as `timelog.csv.bak1`, or the next free number). Each annotator's older rows get
  their role from that annotator's own work file when they log a block; one that stays empty is named by the report: fill it in by hand.
  Restart every annotator server on the folder with this version before logging: an older one does not lock the file.
  A block the server did not accept (offline, slow) is kept in the browser and sent again at the next stop or reload;
  a resent block is never written twice. Time during which the computer slept is not counted.
- Yomigana, pitch, romaji and emotions are hidden and not exported: none of the three tasks asks for them.

Each annotator has their own working file (`PILOT/P1/work_r1.json`), so a second annotator never sees the first one's
work. Every save rewrites `final.json` (or `final_b.json` with `--second`) as session JSON. Default mode (no `--pilot`)
is unchanged.

**Primary and second annotation stay apart.** The work file records its role and the export is stamped with
`metadata.annotation = {annotator, role, work_rev, saved_at}`. A run refuses to resume or overwrite a file that another
annotator, or the other role, wrote: r2 without `--second` cannot overwrite r1's `final.json`; `r1 --second` cannot resume
r1's primary work; and the independent second annotation must be by a different annotator than the primary. The timer
state in the browser is kept per annotator and role.

**Haas first draft (`--engine haas`).** [Haas-ja-v1.5](https://github.com/third-intelligence/Haas-ASR) is a Japanese-only
model with a focus mode: given a short clip of one person alone, it follows that voice in noisy or overlapping speech. Each
iPad's close-talk mic also hears the other person, and a plain model writes that down as if the wearer said it. Here each speaker's
voiceprint is made from up to 30 s of the stretches of `vad.json` where nobody else is speaking (0.3 s margin around the other speaker's segments; a segment flagged
`crosstalk_suspect` is the other voice reaching that mic, so it is not enrollment for its own track and does not block the other speaker), cut from that speaker's own aligned track, and every turn of that speaker is transcribed with it. The annotator then checks
the draft instead of typing it. A speaker with less than 3 s of such speech is transcribed without focus, with a warning
(`--no-focus` turns focus off for everyone). On synthetic two-voice speech where the other voice reached the mic at the same level (0 dB), the plain model wrote the other person's sentence for the wearer's turn, and focus wrote the wearer's own words; on clean speech the two are identical. A turn made only of the other person's voice (the VAD firing on crosstalk, usually flagged `crosstalk_suspect`) came out empty with focus even at 0 dB, while the plain model wrote the other person's sentences. All of this was measured on synthetic text-to-speech audio; real iPad recordings are not measured yet, and Haas itself does not promise that other voices are fully excluded, so still delete turns that are not the wearer's.

- **Setup.** Haas pins torch and NeMo, so it gets its own environment from its lock file; a plain `pip install` of it picks a newer torch
  that NeMo cannot import. About 8.5 GB: 7 GB for the environment, 1.2 GB for the model.
  ```bash
  git clone https://github.com/third-intelligence/Haas-ASR ../Haas-ASR && (cd ../Haas-ASR && uv sync)
  uv pip install -p ../Haas-ASR/.venv -r requirements.txt soxr
  ../Haas-ASR/.venv/bin/python -m tools.asr_draft recordings/<session> --pilot PILOT --pilot-id P1 --engine haas
  ```
  That line only adds packages (fastapi, uvicorn, fugashi and the like); with haas-asr 1.5.0 it changed no version that `uv sync` had installed. `uv sync` in `../Haas-ASR` removes them again, so run the second line again after any `uv sync`.
- **Style.** `--haas-mode verbatim` (default) keeps fillers and restarts, so the annotator can wrap them in `(F …)`; `intended` drops them.
  Haas gets only the filter's speaking-rate rule (Japanese faster than 14 characters per second is blanked and kept under `asr_dropped`), not the video-outro phrase rules, which are about Whisper (`filter: v2-rate` in `draft.json`): on silence, noise and crosstalk-only clips it wrote nothing, but only synthetic audio was tried.
- **Long turns.** A turn over 30 s is cut at its quietest points by Haas itself, and every piece gets the voiceprint.
- **Recorded in `draft.json`:** model, `haas_asr` version, mode, whether focus was used and for which speaker (`focus_by_speaker`), whether the fast engine was, and seconds of enrollment per speaker. The run also prints the speakers it had no focus for.
- `--no-focus` and `--haas-mode` are refused with the other engines, since the draft is written once.
- **Not Haas-ja-v1.0.** It cannot follow a speaker or write in a style; `--no-focus` still works with it.
- Speed (RTX 5090, GPU only; CPU not measured): 40 turns, 6 min of audio took 38 s including loading the model. The very first run also downloads the 1.2 GB model.

**Checks on startup and on every open** (a bad setup stops at the command line, or the page says why):
the recording is the one `vad.json` was made for (`metadata.recorder_session`); the recording is aligned
(`aligned/alignment.json`, even with one device); every speaker in `vad.json` has a device and aligned audio; `draft.json`
has turns for every speaker and records where it came from (`source`: sha1 of `vad.json` and of the alignment, written by
`tools.asr_draft`; an older draft only gets a warning). The work file stores fingerprints of `vad.json`, `draft.json` and
the alignment: if one changed since the work began, it is not resumed (restore the file, or move `work_<annotator>.json`
away to start again).

**Turns and speech are kept apart.** A turn (the draft's turns: VAD segments merged across gaps up to 1 s) is what gets
text; the speech inside it has gaps. The work file keeps the corrected speech intervals per device, and the export
lists them as a top-level `speech` array (`id`, `turn`, `speaker_id`, `start`, `end`). A turn's `overlap` and
`overlap_with` come from those intervals, so a speaker talking entirely inside another speaker's pause gives **zero
overlap**. Editing a turn's edges moves the speech with it: pulled in, the speech is clipped; pulled out over new ground,
that ground is speech; a split half inherits its parent's gaps (also a half cut from a half before the first cut was
saved); a turn deleted, or pulled in at an edge, and brought back with Undo gets its speech back, because the work file keeps the
speech of recently deleted turns and of the ground a turn was pulled in from (`removed`, forgotten on the next page load, never exported); a turn added on the page is speech throughout.

Known limits: `segments` in `final.json` are the turns. A HAI001 `corpus` that does not read `speech` (before
[HAI001-dataset#5](https://github.com/human-ai-lab/HAI001-dataset/pull/5)) recomputes overlap from the turns' edges: its
`corpus validate` reports `overlap_flag_mismatch` warnings on a turn whose pause holds another speaker's speech, and its
overlap statistics, VAD recall and agreement count the gaps inside a turn as speech. QA on the page checks the flags
against `speech` and does not show them, with either corpus version. `language` is always `ja`, also for a turn that is all English.

## Shared server (several annotators, accounts)

Without `--serve` the page is for one person on this machine (127.0.0.1, no login) and nothing below applies.
**[docs/server.md](docs/server.md) is the step-by-step guide**: installing, accounts, HTTPS with Caddy or nginx, running it as a service,
and what to do when something goes wrong. This section says what the parts do.

With `--serve` one process serves the whole `recordings/` folder to several annotators. Every request must come from a
signed-in user; each annotator's work is kept apart; and a recording is opened only by the people it is assigned to
and never by anyone who **spoke in it** (the recorder's `schedule.participants`, or any device's `speaker_id`; HAI001's rule:
never assign an annotator to a recording they spoke in). That is checked on every request, audio included.

```bash
.venv/bin/python -m tools.annotate ../multitalker-recorder/recordings --serve --auth dev:alice --assignments assignments.json
```

**Login bypass for trying it by hand and offline.** `--auth dev:<id>[:admin]` makes every request that one user, with no
scheduler, network or secret. `<id>` is the scheduler user id the person would have (it is what the conflict-of-interest check
compares with the recordings' speakers), so you can try the rules by giving yourself the id of a speaker. It refuses any
`--host` other than 127.0.0.1, ::1 or localhost, and the page shows a DEV LOGIN badge. Without `--assignments`
you see every recording you did not speak in.

**Email and password accounts** (`--auth accounts`, a real login; `dev:` is only for trying it):

```bash
python -m tools.accounts add chie@example.org --name Chie --code r1 [--role admin] [--id <scheduler user id>] [--also ABC]
#   Temporary password (shown once; they must change it at first sign-in): xxxx
python -m tools.accounts edit EMAIL [--name ...] [--role ...] [--id ...] [--also ...]     # anything but the code, which is in file names
python -m tools.accounts list | passwd EMAIL | remove EMAIL | recover      # --state DIR for another state folder (default ./.annotator)
.venv/bin/python -m tools.annotate ../multitalker-recorder/recordings --serve --auth accounts \
    --assignments assignments.json --public-url https://annotate.lab.example --behind-proxy
```

- Passwords are kept only as scrypt hashes in `.annotator/accounts.json` (mode 600, git-ignored); at least 10 characters. A temporary password only lets the
  person change it. The account's `id` is what `session.json` calls the speaker (default: the code), so the conflict-of-interest rule can match them.
  One person can have several ids there: the scheduler's user id in a scheduled recording, three typed letters in one started by hand. Give the others with `--also`.
- Sessions last 12 hours and end when the server restarts; a new password ends the person's other sessions; repeated wrong passwords are slowed down; a wrong
  password and an unknown email look the same. Accounts can be changed while the server runs.
- **Forgotten password.** With SMTP settings and `--public-url`, the sign-in page offers "Forgot your password?": a single-use link valid 30 minutes is emailed to the
  account's address (it is built from `--public-url`, never from the request), the answer is the same whether or not the address has an account, and using the
  link ends the person's other sessions. Without SMTP the link is hidden and an admin runs `passwd`. The SMTP settings are never put on a command line or in the repo:
  environment variables `ANNOTATOR_SMTP_HOST`, `_PORT`, `_USER`, `_PASSWORD`, `_FROM`, `_SECURITY` (`starttls` default, `ssl`, `none`), or `.annotator/smtp.json`
  (`{"host": ..., "port": 587, "user": ..., "password": ..., "from": ..., "security": "starttls"}`, which must be chmod 600).
- On a network address it refuses to start without HTTPS: `--ssl-certfile/--ssl-keyfile`, or `--behind-proxy` when a reverse proxy provides it.

**The scheduler** (`--auth scheduler`: people sign in with their account of the lab's scheduler app, `schedule_manager/` in the recorder repo).
The scheduler has the sign-in, but **it does not hand out assignments yet**: the `/api/annotator/...` addresses below are only proposed (in the comment on
multitalker-recorder PR #8). Until it has them, give the assignments as a file:

```bash
python -m tools.annotate ../multitalker-recorder/recordings --serve --auth scheduler --assignments assignments.json \
    --public-url https://annotate.lab.example --behind-proxy
```

In that file `user` is the scheduler's user id, and `users` gives each id its annotator code. On the scheduler, set `ANNOTATOR_AUTH_SECRET` to the same value as here
and `ANNOTATOR_RETURN_URLS` to exactly `https://annotate.lab.example/auth/callback`. To try it without the real scheduler (`--sign-in-only` makes the stand-in
behave like today's scheduler; without it, it has the proposed addresses too, and the annotator needs no `--assignments`):

```bash
python -m tools.stub_scheduler --data stub.json --public-url http://127.0.0.1:8765 --state .annotator   # a fake scheduler; writes .annotator/scheduler.json
python -m tools.annotate ../multitalker-recorder/recordings --serve --auth scheduler --public-url http://127.0.0.1:8765 --port 8765
```

- **Settings** are never on a command line: `ANNOTATOR_SCHEDULE_URL`, `ANNOTATOR_AUTH_SECRET` (signs the sign-in token, 32+ characters) and, only without `--assignments`, `ANNOTATOR_API_TOKEN` (bearer, 32+, a different value), or `.annotator/scheduler.json` (chmod 600). `https` only (http for localhost).
- **Sign-in** goes through the scheduler (Google stays there). `/auth/login` sends the browser to `{scheduler}/annotator/launch?return=<public-url>/auth/callback&state=<random>`; the scheduler returns it to
  the callback with a ≤60 s HS256 token whose `aud` is `--public-url` and whose `nonce` is that state; it is accepted once, in the browser that started it, for the roles ANNOTATOR and ADMIN only.
  The person comes back to the recording they had asked for.
- **Assignments and names** come from `GET /api/annotator/assignments` and `/api/annotator/users?ids=`, refreshed every minute in the background. An assignment's `sessionId` is matched to the recording whose `session.json` has
  that `schedule.sessionId`. The last good answer is kept on disk, so an outage or a bad answer never empties the page. The same visibility and conflict-of-interest rules apply.
- **Progress** (status, segments, those with text, pilot minutes, revision) is recorded in `.annotator/progress.json` for every login backend, and with a scheduler it is POSTed to
  `/api/annotator/assignments/{id}/progress` (newest state wins; retried every minute; a refusal is kept and retried only after new work). Never any text. The editor's **Mark done** button sets the status.
- **Progress report** (admins): `/annotate/report` lists every assignment with status, done/total, minutes, last work, overdue and whether the scheduler has been told. An
  orange box on top names what in the setup cannot work: an assignment to somebody who spoke in the recording or has no account, a recording that does not exist, a missing
  `vad.json`, an assignments file with a mistake. The same lines are printed when the server starts.

**Assignments file** (`--assignments`; in place of the scheduler's assignment API):

```json
{"show_names": "admin",
 "users": {"cm3x9k2a0000": {"name": "Chie", "code": "r1", "also": ["CHI"]}},
 "assignments": [
   {"id": "a1", "session": "20261221_070000_Blue_02_x", "user": "cm3x9k2a0000", "role": "primary", "pilot_id": "P1", "due": "2026-12-31"},
   {"id": "a2", "session": "20261221_070000_Blue_02_x", "user": "u-other", "role": "second", "pilot_id": "P1"}]}
```

- `code` is the annotator id in file names and `timelog.csv` (`r1`, `r2`; letters, digits, `-`, `_`, at most 32). It defaults to the user id. `also`: as for an account, above.
- `user` is the person's id or code. With `--auth accounts`, `users` can be left out: the accounts have the codes and names. Every assignment needs an `id` of its own; `due` is written `2026-12-31`.
- The file is read again when it changes, without a restart. If the new version has a mistake, the last good one stays in use and the progress report says what is wrong.
- With assignments (an `--assignments` file, or the scheduler), an annotator sees only their own recordings; an admin sees all. A recording that is not yours answers 404. This holds while the list is empty too: no assignments yet, or a scheduler that has not answered and has nothing cached, opens nothing. Without `--assignments` and without the scheduler (the offline trial), every recording the user did not speak in is open.
- Every write (save, time log, Mark done) carries the annotator the page was opened as. If the browser has since signed in as someone else (in another tab), the server refuses with 409 and writes nothing, so work never lands in the next person's file.
- An assignment with `pilot_id` is pilot mode for that user (`--pilot DIR` is then required): `PILOT/<id>/work_<code>.json`,
  `final.json` for the primary and `final_b.json` for the second. The same person cannot be both, and the second never sees the primary's work.
  An assignment without it is the default page.
- Default-page text is saved as `transcript_<code>.json/.tsv` (with `"annotator"`), one pair per annotator, so two people on one recording never collide.
  The `speaker` column keeps the speaker **id**; real names are never written to files.
- `show_names`: who sees participants' real names on the page: `"admin"` (default) or `"all"`; everyone else sees the device label.

**Network use.** Put a reverse proxy with HTTPS (Caddy, nginx) in front of it, on the same machine: then the server itself needs no `--host` and nobody can go around the
proxy. `--proxy-ip` names a proxy on another machine; only its word about who is asking is believed. `--public-url` is the address people open: a host name of its own, no path.
Writes need a JSON body and, when the browser sends an `Origin`, one that is this address (so a page on another site cannot save into your session). A request over 64 MB is
refused (64 KB on the sign-in page). `/healthz` answers without a login, for a monitor. Browsers: Chrome, Edge or Firefox are the ones to use; check audio playback on Safari
before relying on it.

## Project layout

```
tools/annotate.py     page backend and launcher (python -m tools.annotate)
tools/reading.py      よみがな and romaji drafts
tools/pilot.py        pilot mode (segmentation review, transcription, QA, timer)
tools/asr_draft.py    ASR first draft for pilot mode and for the default page (faster-whisper, sherox, or Haas with per-speaker focus)
tools/draft_rttm.py   copy of the recorder's draft speech regions (used by Auto-segment)
tools/utterances.py   copy of the recorder's utterance builder (used by Auto-segment)
tools/fsio.py         atomic writes, backups, earlier versions, unreadable-vs-new, --recover
tools/common.py       session.json loader, where the recorder checkout is
tools/serve.py        shared server rules: assignments, who may open what, per-annotator workspaces
tools/auth.py         shared server login gate, the dev bypass, and the cross-site write check
tools/accounts.py     email + password accounts (python -m tools.accounts), reset tokens
tools/login.py        the accounts login: sessions, sign-in page routes, throttling, emailed reset
tools/schedule_client.py  the scheduler's API, its sign-in settings, assignments and names with an offline cache
tools/progress.py     per-assignment progress, and sending it to the scheduler
tools/jwtlite.py      HS256 sign-in tokens (stdlib only)
tools/stub_scheduler.py  a fake scheduler for trying and testing the above
tools/mailer.py       SMTP settings (env or .annotator/smtp.json) and the one mail it sends
tools/schedule_meta.py  the recorder scheduler's `schedule` block in session.json; who spoke in a recording
tests/                pytest suite (synthetic fixtures; recorder, HAI001 and browser checks skip when absent)
static/               annotate.html / .js / .css, tags.js (the pilot's tag buttons); emotions.js and app.css are copies of the recorder's
docs/                 server.md: setting up the shared server; screenshots used in this README
constraints.txt       the exact package versions the tests were run with
```

## Tips

- Get consent from everyone you record. `recordings/` and `PILOT/` are git-ignored; never commit them.
