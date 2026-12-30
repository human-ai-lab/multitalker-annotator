"""ASR first draft, so annotators correct text instead of typing it.

Pilot mode (--pilot PILOT --pilot-id P1) writes PILOT/<id>/draft.json, once. Default mode (no --pilot) writes asr_draft.json next to
transcript.json for the segments the page's Auto-segment will make (utterances.tsv, else draft.rttm, else pauses); the page fills in
that text where the boundaries are the same, and marks it as not checked until the annotator confirms it. Run again to replace it.
Everything below is pilot mode; default mode needs only the session folder (aligned first when it has several devices).

    .venv/bin/python -m tools.asr_draft recordings/<session> [--pilot PILOT --pilot-id P1] [--engine whisper|sherox|haas] [--model large-v3] [--language ja]

Needs (run these first): `python -m tools.align` (aligned/<device>.wav) and `python -m corpus vad ... -o PILOT/P1/vad.json`.
Each speaker's turns (their VAD segments joined across gaps up to 1 s, the protocol's rule) are cut from that speaker's
own close-talk track and transcribed with faster-whisper (default), with sherox's Parakeet CTC Japanese (--engine sherox), or with
Haas-ja (--engine haas, Japanese only, github.com/third-intelligence/Haas-ASR). Haas runs in focus mode: each speaker's voiceprint is
made from the stretches of the recording where only that speaker talks, and the model follows that voice, so the other person's voice
in the close-talk mic (crosstalk) is left out of the draft.
The draft is the pilot's CER baseline, so it is written once, before any human edit: the tool refuses to overwrite an
existing draft.json, even against a competing run (delete it yourself if you must redo it, and only before the first
annotator has opened the page). It also refuses a vad.json that was made for another recording, or before the aligned
tracks were last rewritten (--allow-stale-vad to override).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

from tools import fsio
from tools.common import ROOM_MICS, load_session
from tools.draft_rttm import AI_RE, frame_energy_db, segments as active_runs
from tools.pilot import FLAG, device_map, merge_turns, sha1_file

SR = 16000
PAD_S = 0.2     # context around a turn: Whisper drops the first/last word of tightly cut clips


# Whisper invents video-outro phrases on short or crosstalk-only clips ("ご視聴ありがとうございました" was 30% of the first
# pilot draft). Such text is dropped (the turn stays, empty, and the dropped text is kept under "asr_dropped"; the page
# only reads "text"). The rules are narrow on purpose, so that real speech survives:
#  * the WHOLE turn is a stock outro phrase (a sentence that merely contains 字幕 or 視聴 is kept), or
#  * the WHOLE turn is a short thank-you / sign-off in a turn too short to hold anything else, or
#  * Japanese text (kana / kanji) faster than any speaker talks, which only happens when a clip is too short for what was written.
# Other languages are never touched by the rate rule: Indonesian or English run at 12-16 letters per second.
OUTRO_FULL = re.compile(r"(ご視聴|ご清聴|ご覧)?(いただき)?(ありがとうございました|ありがとうございます)|チャンネル登録(を)?(お願いします|お願いいたします)?|高評価(を)?(お願いします)?")
OUTRO_SHORT = re.compile(r"(ありがとうございました|それではまた|次回予告|またね|おやすみなさい|ばいばい)")
JA_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
MAX_CPS = 14.0          # Japanese characters per second; speech is about 5-9
SHORT_S = 1.5


def hallucinated(text: str, dur: float, outros: bool = True) -> bool:
    """outros=False keeps only the rate rule: the stock-phrase rules are about Whisper's habit, the rate rule about any decoder running away."""
    t = re.sub(r"[、。,.!?！？…\s]", "", text)
    if not t:
        return False
    if outros and dur < SHORT_S and (OUTRO_FULL.fullmatch(t) or OUTRO_SHORT.fullmatch(t)):
        return True
    if outros and OUTRO_FULL.fullmatch(t) and ("視聴" in t or "清聴" in t or "登録" in t or "高評価" in t):
        return True                     # nobody says these in a discussion, at any length
    n_ja = len(JA_CHAR.findall(t))
    return n_ja >= 0.5 * len(t) and n_ja / max(dur, 0.1) > MAX_CPS


def load_16k(path: Path) -> np.ndarray:
    """Read one aligned track; fails if the file changed while it was read (e.g. tools.align rewriting it)."""
    before = path.stat()
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        sys.exit(f"{path} changed while it was being read (is tools.align running?): run asr_draft again when it has finished.")
    x = x.mean(axis=1)
    if sr == SR:
        return x
    try:
        import soxr
    except ImportError:
        sys.exit("soxr is not installed (it resamples the turns to 16 kHz): uv pip install -p .venv -r requirements-ai.txt")
    return soxr.resample(x, sr, SR)


def publish_new(path: Path, text: str) -> None:
    """Write path only if it does not exist, atomically: a competing run that finishes first wins, this one fails and changes nothing.
    (os.replace would silently overwrite; os.link refuses an existing destination.)"""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, fsio.NEW_MODE)   # mkstemp's 0600 would keep the draft from everyone else who works on the pilot folder
        try:
            os.link(tmp, path)
        except FileExistsError:
            sys.exit(f"{path} was written by another run while this one was transcribing: it stays as it is (never overwritten).")
    finally:
        Path(tmp).unlink(missing_ok=True)


# ---------------- Haas focus mode ----------------
HAAS_MODEL = "third-intelligence/Haas-ja-v1.5"
SOLO_MARGIN_S = 0.3     # a stretch counts as "only this speaker" when nobody else's VAD segment is within this much of it
ENROLL_MAX_S = 30.0     # the model takes 0.5-60 s of enrollment; 30 s of the clearest solo speech is plenty
ENROLL_MIN_S = 3.0      # below this the voiceprint is a guess, so the speaker is transcribed without focus (the model's own floor is 0.5 s)
PIECE_MIN_S = 0.4       # shorter solo pieces are mostly a breath or a syllable


def solo_regions(segs: list[dict], spk: str, margin: float = SOLO_MARGIN_S) -> list[tuple[float, float]]:
    """Stretches of `spk`'s unflagged VAD segments where nobody else is speaking (margin kept on both sides of every other
    speaker's segment). A segment flagged crosstalk_suspect is not "somebody else talking": it is probably `spk`'s own voice
    reaching that person's mic, so it neither is enrollment for them nor shrinks `spk`'s solo speech. Each speaker has their own
    track, so without this a pair of mirrored flags would leave neither of them any enrollment."""
    blocked: list[list[float]] = []
    for g in sorted((g for g in segs if g["speaker_id"] != spk and (g.get("vad") or {}).get("flag") != FLAG), key=lambda g: g["start"]):
        a, b = g["start"] - margin, g["end"] + margin
        if blocked and a <= blocked[-1][1]:
            blocked[-1][1] = max(blocked[-1][1], b)
        else:
            blocked.append([a, b])
    out = []
    for g in segs:
        if g["speaker_id"] != spk or (g.get("vad") or {}).get("flag") == FLAG:
            continue
        pos = g["start"]
        for a, b in blocked:
            if b <= pos:
                continue
            if a >= g["end"]:
                break
            if a > pos:
                out.append((pos, a))
            pos = max(pos, b)
        if pos < g["end"]:
            out.append((pos, g["end"]))
    return sorted((a, b) for a, b in out if b - a >= PIECE_MIN_S)


LEVEL_SNR_DB = 12.0         # tools.draft_rttm's defaults: a speaker is talking when their channel is this far above its own noise floor ...
LEVEL_OVERLAP_DB = 6.0      # ... and within this many dB of the loudest channel
LEVEL_MIN_DUR_S, LEVEL_MIN_GAP_S = 0.25, 0.30


def level_segments(paths: dict[str, Path]) -> list[dict]:
    """Who is talking when, from the levels of the close-talk tracks alone: for every 20 ms frame, the rule of tools.draft_rttm
    (recorder repo; the copy here must not change). Each channel is normalised by its own noise floor (10th percentile of its levels,
    so iPads with different gains compare fairly); a speaker counts as talking when well above that floor and within LEVEL_OVERLAP_DB
    of the loudest channel. Another person's voice reaching this mic is far below the wearer's own in their mic and is rejected; real
    overlap, and bleed as loud as the wearer's own voice, keep both speakers active, which is what stops either being used for a voiceprint.
    Returns segments in solo_regions' format. The tracks must be on one timeline (aligned)."""
    devs = sorted(paths)
    levels = [frame_energy_db(paths[d], None)[0] for d in devs]
    n = min(len(e) for e in levels)
    if n == 0:
        return []
    E = np.stack([e[:n] for e in levels])
    snr = E - np.percentile(E, 10, axis=1, keepdims=True)
    active = (snr > LEVEL_SNR_DB) & (snr >= snr.max(axis=0, keepdims=True) - LEVEL_OVERLAP_DB)
    active = median_filter(active.astype(np.uint8), size=(1, 7)) > 0
    return [{"speaker_id": d, "start": float(s), "end": float(e)}
            for d, act in zip(devs, active) for s, e in active_runs(act, LEVEL_MIN_DUR_S, LEVEL_MIN_GAP_S)]


def within(regions: list[tuple[float, float]], spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The parts of `regions` that lie inside `spans` (pieces shorter than PIECE_MIN_S dropped)."""
    out = []
    for a, b in regions:
        for c, d in spans:
            lo, hi = max(a, c), min(b, d)
            if hi - lo >= PIECE_MIN_S:
                out.append((lo, hi))
    return sorted(set(out))


def enrollment_clip(track: np.ndarray, regions: list[tuple[float, float]], max_s: float = ENROLL_MAX_S) -> np.ndarray:
    """The longest solo pieces first, up to max_s in all, cut from the speaker's own track and joined in time order."""
    chosen, left = [], max_s
    for a, b in sorted(regions, key=lambda r: r[1] - r[0], reverse=True):
        take = min(b - a, left)
        if take < PIECE_MIN_S:
            break
        chosen.append((a, a + take))
        left -= take
    parts = [track[int(a * SR):int(b * SR)] for a, b in sorted(chosen)]
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def haas_preflight(a):
    """The checks that need no audio and no model, so a wrong flag or a missing install fails at once, not after the tracks are read."""
    if (a.language or "") != "ja":
        sys.exit(f"--engine haas is Japanese only, but --language is {a.language!r}: use --engine whisper for other languages.")
    try:
        import haas_asr
        return haas_asr
    except ImportError as e:
        sys.exit(f"Cannot import haas_asr ({e}). Haas pins torch and NeMo, so give it its own environment, made from its lock file:\n"
                 "  git clone https://github.com/third-intelligence/Haas-ASR ../Haas-ASR && (cd ../Haas-ASR && uv sync)\n"
                 "  uv pip install -p ../Haas-ASR/.venv -r requirements.txt soxr\n"
                 "and run this tool with ../Haas-ASR/.venv/bin/python (a plain `pip install` picks a newer torch that NeMo cannot import).")


def make_haas(a, enroll: dict[str, np.ndarray]):
    haas_asr = haas_preflight(a)
    print(f"Loading {a.model} on {a.device} (the first run downloads it)…")
    try:
        model = haas_asr.load_model(a.model, device=a.device)
    except Exception as e:
        sys.exit(f"Cannot load {a.model}: {e}")
    modes = getattr(model, "modes", None)
    mode = a.haas_mode if modes else None
    if modes and mode not in modes:
        sys.exit(f"{a.model} writes in {list(modes)}, not {mode!r}.")
    if not modes and a.haas_mode != "verbatim":
        sys.exit(f"{a.model} has no writing modes (--haas-mode {a.haas_mode} needs Haas-ja-v1.5).")
    fast = None
    try:
        from haas_asr import fast as haas_fast      # optional: its own imports may be missing while the model itself runs
        fast = haas_fast.accelerate(model)
    except Exception as e:      # the plain NeMo path gives the same text up to rounding, only slower
        print(f"Warning: fast inference unavailable ({e}); using the plain path.")
    engine = fast if fast is not None else model
    prints: dict[str, object] = {}
    if enroll and not getattr(model, "has_speaker_condition", False):
        sys.exit(f"{a.model} cannot follow a speaker: pass --no-focus, or use Haas-ja-v1.5.")
    for spk, clip in sorted(enroll.items()):
        if len(clip) < ENROLL_MIN_S * SR:
            print(f"Warning: {spk} has {len(clip) / SR:.1f} s of speech with nobody else talking (need {ENROLL_MIN_S:.0f} s): "
                  f"{spk} is transcribed without focus, so other voices in their mic can end up in the draft.")
            continue
        try:
            prints[spk] = haas_asr.embed_speaker(model, np.ascontiguousarray(clip, dtype=np.float32))
        except Exception as e:
            sys.exit(f"Cannot make {spk}'s voiceprint from {len(clip) / SR:.1f} s of their solo speech: {e}")

    def run(x: np.ndarray, spk: str | None = None) -> str:
        # transcribe_longform cuts a turn over 30 s at its quietest points; the voiceprint follows every piece
        return haas_asr.transcribe_longform(engine, np.ascontiguousarray(x, dtype=np.float32), mode=mode, speaker=prints.get(spk)).strip()
    info = {"engine": "haas", "model": a.model, "language": "ja", "haas_asr": getattr(haas_asr, "__version__", "unknown"),
            "mode": mode, "focus": bool(prints), "focus_by_speaker": {spk: spk in prints for spk in sorted(enroll)}, "fast": fast is not None,
            "enroll_s": {spk: round(len(c) / SR, 1) if spk in prints else 0.0 for spk, c in sorted(enroll.items())}}
    return run, info


def make_transcriber(a, enroll=None):
    """Return (audio (16 kHz float32), speaker id) -> text for the chosen engine, and a label for draft.json."""
    if a.engine == "haas":
        return make_haas(a, enroll or {})
    if a.engine == "sherox":
        # The sherox toolkit, github.com/bagustris/sherox (sherpa-onnx, no GPU, no PyTorch): its Japanese default, NeMo Parakeet CTC 0.6B int8.
        sys.path.insert(0, str(a.sherox.resolve()))
        try:
            from sherox.asr_engine import build_offline_recognizer
            from sherox.config import Config
        except ImportError as e:
            sys.exit(f"Cannot import sherox from {a.sherox} ({e}): pass --sherox /path/to/sherox, and `uv pip install -p .venv sherpa-onnx`.")
        mdir = a.model_dir or a.sherox / "models" / "parakeet-ctc-ja-int8"
        if not mdir.exists():
            sys.exit(f"{mdir} not found: run `sherox.asr --wav x.wav --model-type parakeet-ctc-ja` once (it downloads the model) or pass --model-dir.")
        rec = build_offline_recognizer(Config(model_dir=str(mdir), model_type="nemo_ctc", offline=True, language="ja", num_threads=a.threads))

        def run(x: np.ndarray, spk: str | None = None) -> str:
            st = rec.create_stream()
            st.accept_waveform(SR, x)
            rec.decode_stream(st)
            return st.result.text.strip()
        return run, {"engine": "sherox", "model": mdir.name, "language": "ja"}
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("faster-whisper is not installed: uv pip install -p .venv faster-whisper")
    print(f"Loading whisper '{a.model}' (the first run downloads it)…")
    model = WhisperModel(a.model, device=a.device, compute_type=a.compute_type)

    def run(x: np.ndarray, spk: str | None = None) -> str:
        segs, _ = model.transcribe(x, language=a.language or None, beam_size=a.beam, vad_filter=False,
                                   condition_on_previous_text=False, no_speech_threshold=0.6)
        return " ".join(t for t in (s.text.strip() for s in segs if s.no_speech_prob < 0.8 or s.avg_logprob > -1.0) if t).strip()
    return run, {"engine": "faster-whisper", "model": a.model, "language": a.language or "auto", "beam_size": a.beam}


def cut_and_transcribe(a, transcribe, x: np.ndarray, spk: str, start: float, end: float) -> tuple[str, str | None]:
    """(text, dropped): the text of one turn cut from its speaker's track with PAD_S of context, and the text a filter blanked."""
    lo, hi = max(0, int((start - PAD_S) * SR)), min(len(x), int((end + PAD_S) * SR))
    text = transcribe(x[lo:hi], spk) if hi - lo > SR * 0.1 else ""
    # Haas wrote nothing for silence, noise or crosstalk-only clips (synthetic audio), so only the rate rule applies to it
    if hallucinated(text, end - start, outros=a.engine != "haas"):
        return "", text
    return text, None


def audio_snapshot(base: Path, files: dict[str, Path]) -> tuple:
    """What the aligned timeline is made of right now: the alignment and the size and time of every track. tools.align writes both, and a draft
    made from some tracks read before it and some after (the levels, the segments and the transcribed audio are separate reads) is of no audio."""
    def stat(f: Path):
        try:
            st = f.stat()
            return st.st_size, st.st_mtime_ns
        except OSError:
            return None
    return sha1_file(base / "alignment.json"), {d: stat(f) for d, f in files.items()}


def session_main(a) -> None:
    """Default mode (no --pilot): text for the segments that Auto-segment on the page will make, written to asr_draft.json next to
    transcript.json. The page attaches it where the boundaries are the same and marks it 'ASR, not checked yet'."""
    from tools import annotate          # fastapi etc.: only this mode needs the page's own draft
    meta = load_session(a.session)
    tl, base = annotate.timeline(a.session, meta)
    files = annotate.track_files(meta, base)
    if not files:
        sys.exit(f"No audio tracks in {a.session} (or in its aligned/ folder).")
    if tl == "raw" and len(files) > 1:
        sys.exit(f"{a.session} has {len(files)} tracks and is not aligned: run `python -m tools.align {a.session}` first, "
                 "or the segments of different tracks would not be on one clock.")
    before = audio_snapshot(base, files)
    try:
        drafted = annotate.draft(a.session, meta, tl, base, list(files))
    except annotate.HTTPException as e:   # a damaged table of the recorder
        sys.exit(e.detail)
    rows = drafted["segments"]
    if drafted.get("warning"):
        print(f"Note: {drafted['warning']}")
    if not rows:
        sys.exit("No speech was found to draft text for.")
    wearers = [d for d in files if d not in ROOM_MICS]      # the close-talk tracks: the ones whose levels can be compared
    focus = a.engine == "haas" and not a.no_focus
    pauses = drafted["source"] == "silence" and len(wearers) > 1
    # a clean AI loopback track is digital silence between turns: draft_rttm compares it with its own rule, which is not the one here
    by_level = pauses and not any(AI_RE.fullmatch(d) for d in wearers)
    if pauses:
        print("Note: these segments come from pauses in each track, so crosstalk can make the same speech appear as a segment on both tracks (and be\n"
              "transcribed twice). With strong crosstalk run `python -m tools.draft_rttm` and `tools.utterances` (recorder repo) first, and then run\n"
              "this again. Their segments reduce crosstalk only where the microphone levels tell the speakers apart; where voices reach both\n"
              "mics at similar levels, some crosstalk remains.")
    if by_level and focus:
        print("Voiceprints are made from a level comparison, not from those segments (each track has everyone's): only stretches where one speaker's\n"
              "mic is clearly the loudest count as that speaker's alone (the rule of tools.draft_rttm). Nobody is alone where voices reach both mics\n"
              "at similar levels, or on a mic so quiet that it never rises 12 dB above its own noise floor; a speaker with too little solo speech is\n"
              "transcribed without focus (said below).")
    tracks = {dev: load_16k(files[dev]) for dev in sorted({r["device"] for r in rows})}
    enroll = {}
    if focus:
        # a room mic hears everyone: its segments are not "somebody else talking" and must not shrink the speakers' solo speech
        segs = [{"speaker_id": r["device"], "start": r["start"], "end": r["end"]} for r in rows if r["device"] not in ROOM_MICS]
        if by_level:    # pause-based segments of several speakers: ask the levels who is talking, not the segments (each track has them all)
            levels = level_segments({d: files[d] for d in wearers})
            # and enrol only from stretches that are also a segment of this speaker's track: the pause detector leaves out the sync chirps
            # and quiet stretches, which the levels alone would take for the loudest mic's talking (a loud cough or a clap that the pause detector
            # also takes for a segment still gets in: nothing here tells speech from other sound)
            spans = {dev: [(r["start"], r["end"]) for r in rows if r["device"] == dev] for dev in tracks}
            enroll = {dev: enrollment_clip(x, within(solo_regions(levels, dev), spans[dev])) for dev, x in tracks.items() if dev not in ROOM_MICS}
        else:
            enroll = {dev: enrollment_clip(x, solo_regions(segs, dev)) for dev, x in tracks.items() if dev not in ROOM_MICS}
    transcribe, asr_info = make_transcriber(a, enroll)
    out_rows = []
    for i, r in enumerate(rows, 1):
        text, dropped = cut_and_transcribe(a, transcribe, tracks[r["device"]], r["device"], r["start"], r["end"])
        out_rows.append({"device": r["device"], "start": r["start"], "end": r["end"], "text": text} | ({"asr_dropped": dropped} if dropped else {}))
        print(f"[{i}/{len(rows)}] {r['device']} {r['start']:.1f}-{r['end']:.1f}: {text or ('[dropped: ' + dropped + ']' if dropped else '')}")
    unfocused = [k for k, v in (asr_info.get("focus_by_speaker") or {}).items() if not v]
    if unfocused:
        print(f"Without focus (their segments may hold the other person's voice, check them closely): {', '.join(unfocused)}.")
    if audio_snapshot(base, files) != before:
        sys.exit(f"The audio or the alignment of {a.session} changed while this was running (tools.align?): the segments, the levels and the text "
                 "would come from different audio, so nothing was written. Run it again.")
    out = base / annotate.ASR_DRAFT
    replaced = out.exists()
    # alignment_sha1: the page ignores this text once the session has been aligned again (its boundaries no longer mean the same audio)
    source = {"segments_from": drafted["source"], "timeline": tl, "recorder_session": meta.get("session_id"),
              "alignment_sha1": before[0] if tl == "aligned" else None}
    doc = {"asr": dict(asr_info, filter="v2-rate" if a.engine == "haas" else "v2"), "source": source, "segments": out_rows}
    fsio.write_atomic(out, json.dumps(doc, ensure_ascii=False, indent=1))
    print(f"{'Replaced' if replaced else 'Wrote'} {out}: {len(out_rows)} segments ({sum(not g['text'] for g in out_rows)} with no text). "
          f"Open the page and press Auto-segment: it fills in this text, marked as not checked yet.")
    if tl == "raw":
        print("Note: this session is not aligned, so the text is on the raw timeline. If you run `python -m tools.align` afterwards the page "
              "does not use it: run this tool again then.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path, help="recording folder (session.json + aligned/)")
    ap.add_argument("--pilot", type=Path, default=None, help="the pilot folder: writes PILOT/<id>/draft.json. Without --pilot and --pilot-id: "
                    "text for the default page's Auto-segment, written to asr_draft.json next to transcript.json")
    ap.add_argument("--pilot-id", default=None)
    ap.add_argument("--engine", choices=["whisper", "sherox", "haas"], default="whisper",
                    help="whisper = faster-whisper (any language, GPU); sherox = sherox's NeMo Parakeet CTC Japanese via sherpa-onnx (ja only, CPU); "
                         "haas = Haas-ja with focus mode on each speaker (ja only, GPU or CPU, needs haas-asr)")
    ap.add_argument("--sherox", type=Path, default=Path(__file__).resolve().parents[2] / "sherox", help="the sherox repo (default: ../sherox)")
    ap.add_argument("--model-dir", type=Path, default=None, help="sherox model folder (default: <sherox>/models/parakeet-ctc-ja-int8)")
    ap.add_argument("--threads", type=int, default=4, help="sherox CPU threads")
    ap.add_argument("--model", default=None, help=f"whisper: tiny/base/small/medium/large-v3 or a CTranslate2 model path (default large-v3); haas: a Hugging Face id or .nemo path (default {HAAS_MODEL})")
    ap.add_argument("--language", default="ja", help="'' to detect per turn")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--haas-mode", default="verbatim", choices=["verbatim", "intended"],
                    help="haas writing style: verbatim keeps fillers and restarts, which the page marks with (F …); intended drops them")
    ap.add_argument("--no-focus", action="store_true", help="haas: skip the per-speaker voiceprints (plain transcription of each close-talk track)")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda (haas also takes mps)")
    ap.add_argument("--compute-type", default="auto", help="e.g. int8 on CPU, float16 on GPU")
    ap.add_argument("--allow-stale-vad", action="store_true",
                    help="accept a vad.json older than the aligned tracks (only if you know the alignment did not change)")
    a = ap.parse_args()
    if a.model is None:
        a.model = HAAS_MODEL if a.engine == "haas" else "large-v3"
    if (a.pilot is None) != (a.pilot_id is None):
        ap.error("--pilot and --pilot-id go together: give both (pilot mode) or neither (default mode).")
    if a.engine != "haas" and (a.no_focus or a.haas_mode != "verbatim"):
        sys.exit(f"--no-focus and --haas-mode only apply to --engine haas, not --engine {a.engine}: the draft is written once, so they are not ignored quietly.")

    if a.pilot is None:
        if a.engine == "haas":
            haas_preflight(a)
        return session_main(a)
    if a.pilot_id in ("", ".", "..") or Path(a.pilot_id).name != a.pilot_id or "\\" in a.pilot_id:
        sys.exit(f"--pilot-id must be one folder name inside {a.pilot}, not {a.pilot_id!r}.")
    if a.engine == "haas":
        haas_preflight(a)
    sdir = a.pilot / a.pilot_id
    out = sdir / "draft.json"
    if out.exists():
        sys.exit(f"{out} already exists: the draft is made once, before any edit, and never overwritten.")
    vad_path = sdir / "vad.json"
    if not vad_path.exists():
        sys.exit(f"{vad_path} not found: run `python -m corpus vad session.json -o {vad_path}` first.")
    vad = json.loads(vad_path.read_text(encoding="utf-8"))
    meta = load_session(a.session)
    dev = device_map(meta)
    made_for = (vad.get("metadata") or {}).get("recorder_session")     # written by `corpus from-recorder`
    if made_for and made_for != meta.get("session_id"):
        sys.exit(f"{vad_path} was made for recording {made_for!r}, but {a.session} is {meta.get('session_id')!r}: "
                 "its timestamps do not belong to this audio.")
    align_json = a.session / "aligned" / "alignment.json"
    if align_json.exists() and align_json.stat().st_mtime > vad_path.stat().st_mtime and not a.allow_stale_vad:
        sys.exit(f"The aligned tracks were rewritten after {vad_path} was made: its timestamps may no longer fit. "
                 "Run `python -m corpus vad` again (or pass --allow-stale-vad).")

    turns = merge_turns(vad["segments"])
    unknown = sorted({t["speaker_id"] for t in turns} - set(dev))
    if unknown:
        sys.exit(f"Speakers {unknown} in vad.json have no device in {a.session}/session.json.")
    tracks = {}
    for spk in sorted({t["speaker_id"] for t in turns}):
        wav = a.session / "aligned" / f"{dev[spk]}.wav"
        if not wav.exists():
            sys.exit(f"{wav} not found: run `python -m tools.align {a.session}` first.")
        tracks[spk] = load_16k(wav)

    enroll = {}
    if a.engine == "haas" and not a.no_focus:
        # a room mic hears everyone: its segments are not "somebody else talking" and it gets no voiceprint (as in default mode)
        room = lambda spk: dev[spk] in ROOM_MICS
        wearers = [g for g in vad["segments"] if not room(g["speaker_id"])]
        enroll = {spk: enrollment_clip(x, solo_regions(wearers, spk)) for spk, x in tracks.items() if not room(spk)}
    transcribe, asr_info = make_transcriber(a, enroll)

    segs = []
    for i, t in enumerate(sorted(turns, key=lambda t: (t["start"], t["speaker_id"])), 1):
        text, dropped = cut_and_transcribe(a, transcribe, tracks[t["speaker_id"]], t["speaker_id"], t["start"], t["end"])
        seg = {"speaker_id": t["speaker_id"], "start": t["start"], "end": t["end"], "text": text}
        if dropped:
            seg["asr_dropped"] = dropped
            text = f"[dropped: {dropped}]"
        segs.append(seg)
        print(f"[{i}/{len(turns)}] {t['speaker_id']} {t['start']:.1f}-{t['end']:.1f}{' (flagged)' if t['flag'] else ''}: {text}")

    # where this draft came from: the page refuses to open on a draft whose vad.json or alignment is no longer these
    source = {"vad_sha1": sha1_file(vad_path), "alignment_sha1": sha1_file(align_json), "recorder_session": meta.get("session_id")}
    doc = {"session_id": vad.get("session_id", a.pilot_id), "asr": dict(asr_info, filter="v2-rate" if a.engine == "haas" else "v2"), "source": source, "segments": segs}
    publish_new(out, json.dumps(doc, ensure_ascii=False, indent=1))
    empty, dropped = sum(not s["text"] for s in segs), sum("asr_dropped" in s for s in segs)
    unfocused = [k for k, v in (asr_info.get("focus_by_speaker") or {}).items() if not v]
    if unfocused:
        print(f"Without focus (their turns may hold the other person's voice, check them closely): {', '.join(unfocused)}.")
    print(f"Wrote {out}: {len(segs)} turns ({empty} with no text, {dropped} of them dropped as likely hallucinations). Now start the page with --pilot {a.pilot} --pilot-id {a.pilot_id}.")


if __name__ == "__main__":
    main()
