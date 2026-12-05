# 2026-12-04: first kalimba clips, and whether their notes can be labelled automatically

The `pluck` class needs frame labels with several pitches at once (roadmap in `AGENTS.md`).
For whistles the labels come from `peak_tracker`, for hums from pYIN. Question here: can the
notes of a kalimba clip be found well enough to be the ground truth, **without knowing the
instrument's notes** (the owner's requirement: a note is found wherever it is and given a
pitch; the kalimba is tuned to itself, not to a reference)?

Result in short:

- **Single notes: yes.** A purpose-built labeller (prototype in the scripts folder; since
  built into the package, section 7) finds exactly one note in all 43 single-note clips, with no tuning table, at
  17 distinct pitches that repeat within 2 cents; the onset is within 6 ms of the pluck for
  90% of them (worst 32 ms).
- **Chords: mostly, and not by loudness.** The second note of a recorded chord is 0-20 dB
  under the first; a tine that only rings along with a pluck is 7 dB or more under it.
  Loudness alone gets 2 of 12 chords. A tine that rings along dies 1.2-2.9x faster than a
  plucked note of that pitch; with that as a second cue 11 of 12 chords give exactly two
  notes and no single-note clip gives two. The cue's thresholds were set on these same
  clips and the window is narrow.
- **Not with what we have.** The whistle labeller (`peak_tracker`, labelling params) finds
  none of the 34 notes below A4 and reports 33 events that are no note.
- **Today's live model hears a kalimba as whistles and hums**: 32 of the 92 labelled notes
  come out as events (17 `whistle`, 15 `hum`). No tune fired while the first clips were
  recorded.

Machine: the Mac, on copies of the clips from dirk (`data/recordings` there; nothing in
`data/` was changed anywhere). Scripts: `notebook/scripts/2026-12-04-kalimba-labels/`,
each takes the folder with the copies (`<folder>/rec/<id>.wav` + `.json`). An earlier
version of this entry used a tuning table learned from the clips; that is gone.

## 1. The clips

58 clips labelled `kalimba`, recorded on the Fifine through dirk's Live page in two
sessions (21:33-21:40 and 22:20-22:25 UTC): 43 single notes (2-5 s each), 12 chords of two
tines (the recording's notes field says `chord`; which tines is not written down), two
10.6 s melodies with overlapping notes (`871d5be62caf`, `53a190c64706`), and three notes
with speech on top (`ac244e8baa63`). Peaks -56 to -17 dBFS, room about -69 dBFS RMS.

## 2. What a note looks like (`first_look.py`, `summary.py`)

The 92 labelled notes fall on 17 pitches, a C major scale from C4 to E6 (Hz; cents from
A = 440; decay in dB/s; n = notes found there):

| | C4 | D4 | E4 | F4 | G4 | A4 | B4 | C5 | D5 |
|---|----|----|----|----|----|----|----|----|----|
| Hz | 265.6 | 296.4 | 333.4 | 353.7 | 397.6 | 446.5 | 499.5 | 531.7 | 596.4 |
| cents | +26 | +16 | +20 | +22 | +25 | +25 | +20 | +28 | +27 |
| decay | 14 | 15 | 14 | 16 | 17 | 32 | 27 | 27 | 37 |
| n | 7 | 6 | 5 | 7 | 9 | 7 | 10 | 8 | 5 |

| | E5 | F5 | G5 | A5 | B5 | C6 | D6 | E6 |
|---|----|----|----|----|----|----|----|----|
| Hz | 671.3 | 719.2 | 798.6 | 899.6 | 1005.8 | 1066.6 | 1200.3 | 1346.3 |
| cents | +31 | +51 | +32 | +38 | +31 | +33 | +37 | +36 |
| decay | 51 | 52 | 39 | 53 | 67 | 81 | 94 | 129 |
| n | 5 | 5 | 5 | 4 | 3 | 2 | 2 | 2 |

- The whole instrument is about a quarter tone sharp of A = 440, and F5 another 20 cents
  above its neighbours. The same tine in different clips, an hour apart, agrees within 2
  cents.
- **Fundamental:** a steady sine, 35 dB and more over the room just after the pluck. Decay grows
  with pitch, roughly `0.0056 * hz^1.37` dB/s (plucked notes are within x1.2 of that, 1 sd),
  but not smoothly: A4 dies twice as fast as G4.
- **Overtone:** at 6.47-6.57x the fundamental for C4-A4 (1.7-2.9 kHz), gone in 0.2-0.5 s.
  At the start it can be louder than the fundamental. Matches the literature (5.3-6.9x).
- **Harmonics** at 2x, 3x, 4x: 14-43 dB under the fundamental; the 2nd is 2-14 cents under
  the tine an octave up.
- **Other tines ring along** with a pluck, the neighbours on the instrument most: 7 dB
  under the plucked note at the loudest (E5 with G5), usually 15-45 dB. A real tone at a
  real note's pitch, and the main hazard for labels.
- **The thump** of the pluck is broadband, lasts 50-90 ms and pulls the spectral peak of a
  soft note around by up to half a semitone while it lasts.

## 3. The labeller (`labeller.py`)

Nothing about the instrument goes in: no note table, no scale, no reference pitch.

1. STFT with a 186 ms window (5.4 Hz bins: E4 and F4 are 20 Hz apart, and a 93 ms window
   blurred them), hop 5.8 ms, up to 4 kHz. Peaks at least 14 dB over the spectrum around
   them (25th percentile over +-220 Hz of the same frame: a click or a voice raises the bar,
   a few sines do not), linked into tracks; pieces a thump broke apart are joined.
2. A track is cut where its level comes back up and stays up (the tine plucked again).
3. A candidate tone is steady in frequency after its first 80 ms (spread under 6 cents),
   decaying, and not already sounding when the clip starts.
4. Loudest first, each tone either starts with a louder note or is a pluck of its own. A
   pluck's own note must be 35 dB over the room, last 0.25 s and die slower than 160 dB/s.
5. A tone that starts with a louder note is: the **overtone** (5-7.3x a tone that outlasts
   it; dropped), a **harmonic** (2x, 3x, 4x and 10 dB under; dropped), within 6 dB of the
   pluck's loudest (a **second note**), more than 22 dB under (**rings along**; dropped), or
   in between: **unsure** by loudness.
6. **Decay cue for the unsure ones:** pass 1 over all clips gives the plucks' own notes;
   a line through their decay against pitch (log-log, two numbers) is the usual decay. An
   unsure tone that dies no faster than 1.15x the usual is a second note, faster than 1.5x
   rings along, in between stays unsure.
7. Onset: the long window blurs it, so each pluck is timed from all the partials it set
   off, where their energy rises fastest in a 23 ms window. Partials above 1 kHz decide
   when there are any: lower down, two tines share a band of the short window and beat,
   and a beat looks like a rise.

## 4. Results (`label_clips.py`, `summary.py`, `unsure_cues.py`, `overlay.py`)

| | single clips with 1 note | ... of them with an unsure tone | chord clips with 2 notes |
|---|---|---|---|
| loudness only | 43 of 43 | 5 | 2 of 12 (10 have the second note as unsure) |
| + decay cue | 43 of 43 | 1 | 11 of 12 (the other: second note unsure) |

- **Single notes** need neither cue: the loudest steady decaying tone of the pluck is the
  note in all 43. Onset against the broadband energy jump (12 ms window, measured
  separately): median 3 ms, 90% within 6 ms, worst 32 ms.
- **Why loudness fails for chords.** Taking the loudest quieter tone of each chord clip as
  its second note: -1, -5, -7, -7, -11, -11, -12, -14, -15, -16, -19, -20 dB. Tones that ring
  along in single-note clips: -7, -13, -15, -17, -18, -20 dB and down. No threshold
  separates them.
- **Decay does better.** Against the usual decay at their pitch the 12 second notes are at
  x0.5-1.35 (11 of them under x1.17), the 9 tones that ring along at x1.2-2.9 (8 of them
  at x1.35 or more). The chord that stays unsure is F5 with C4: the fitted line is about a fifth low
  at C4, so a normal C4 looks fast.
- **How firm:** with the "second note" limit at 1.05 instead of 1.15, 8 of 12 chords; at
  1.25 a single-note clip gets a second note. The limits were chosen on these clips, and
  the spread of plucked notes around the line (x1.2) is as large as the gap. Treat the
  chord labels as good enough to test on, not as proven.
- **Melodies:** 13 and 10 notes, checked by eye against the spectrogram (no independent
  truth). `overlay.py` writes audition files (left: the clip, right: a decaying sine per
  label). Three muted G4 plucks in `871d5be62caf` are not labelled: at 0.95 s a thump whose
  tone is gone in 0.13 s, at 3.87 s a tone 32 dB over the room (under the 35 dB limit), at
  7.22 s a tone that wanders by 18 cents. They fall on the pulse of the clip, so they were
  probably meant and came out damped.
- **Speech on top:** the 3 notes, nothing from the voice. Steady stretches of voice
  harmonics are candidates; what removes them is that they are short (0.2 s) or already
  sounding when the clip starts. A clip with more speech would let some through.

## 5. What today's detectors make of the clips (`existing.py`, `compare.py`)

Against the 92 labelled notes (an event counts when its pitch is within 50 cents of the note
and it overlaps it):

| detector | notes below A4 found | A4 and up | events that are no labelled note |
|---|---|---|---|
| whistle labeller (`peak_tracker`, `stft_log`, labelling params) | 0 of 34 | 56 of 58 | 33 |
| live pipeline (`humnet-long-gate-ft`, adaptive gate, Mac copy with six profiles) | 13 of 34 | 19 of 58 | 6 |

The live pipeline's 32 found notes come out as 17 `whistle` and 15 `hum`. dirk posted no
tune event between 21:33 and 21:40 UTC while the first clips were recorded; the Falling /
Rising pairs just before and after have pitches that are not tines (whistled).

## 6. Consequences and open points

- **Training labels can avoid the doubt.** A single-note clip has one certain note; chords
  and melodies for training can be made by mixing single-note clips, where every note is
  known. Tones that ring along would be left out of the loss (as doubtful speech frames
  already are) rather than called silence. Recorded chords and melodies are then for
  testing.
- The decay cue needs many plucks from the same instrument for its line. It is not a note
  table, but it is still a property of one instrument; a clip from an unknown instrument
  gets the loudness rule only.
- Chords of three, a tine plucked again while it rings, deliberately damped notes, and
  chords where the two notes are an octave apart at very different loudness: not recorded.
- More speech or other sound over the notes: one clip only.
- Exact-pitch tunes: the instrument is 16-51 cents sharp of the written pitches. A tune of
  several notes is inside the default `exact_tolerance`; a one-note tune on F5 sits on the
  limit. A reference pitch per tune or instrument would settle it.
- Next: labels with several pitches per frame in `data/training.py`.

## 7. In the package (same day)

`src/whistle_house/data/pluck_labels.py` is the prototype with a config, a per-clip cache
(`data/cache/labels/pluck-<config>.json`), the CLI command `pluck-labels`, the route
`/api/recordings/<id>/pluck-notes` and an overlay on the Data page (solid green = note,
dashed orange = unsure). Differences from `labeller.py` here:

- **The decay cue is a second step** (`apply_decay`), so a clip's cached labels do not
  depend on the other clips. `label_recordings` fits the usual decay over all recordings
  with the same label, and only from 20 certain notes spread over an octave.
- **Pluck timing no longer depends on what an unsure tone turns out to be.** The prototype
  timed a pluck from its notes and what they set off; a tone promoted by the decay cue
  brought its own overtone along, and chord `cf611e345691` was only timed right (1.19 s,
  broadband jump at 1.197 s) because of that; by loudness alone it came out at 1.24 s.
  Now the unsure tones, and what they set off, always take part.
- `_merge_fragments` checks the gap before the pitch: 33 s instead of 61 s for the 58
  clips on the Mac, same output.

On the 58 clips it gives the prototype's labels: the same notes and unsure tones in every
clip (pitches within 0.1 Hz, onsets within 10 ms), 43 of 43 single-note clips with one
note, 11 of 12 chords with two, usual decay `0.00556 * hz^1.372` from 83 notes.

Tests (`tests/test_pluck_labels.py`) use synthetic tines (decaying sine, overtone at 6.5x,
noise thump, room noise) at pitches on no scale. One of them found a gap: **a loud click
over a ringing note hides it for longer than the 0.1 s that fragments are joined over, and
the part after the click comes out as a second note.** Tried: join a piece that takes up
the same pitch within 0.5 s no louder than the track was when it broke off. That changed
the labels of 7 of the 58 real clips (10 of 12 chords, another decay fit), because the
first frames of a real new pluck are still rising and look "no louder". Taken out again;
the gap is in the module docstring. The speech clip here is not affected, but more speech
over notes would be the place it shows.

On dirk (deployed the same evening, commit 9ddfe9c): the first request labelled the 58
clips in 36 s in two worker processes with the service live; the engine stayed `running`
with nothing in its log, and the labels are the Mac's (same notes, same decay fit from 83
notes). A request after that takes 12 ms.

Not done: a violin, anything that trains on the labels.

## 8. Is a chord the sum of two single notes? (`chord_superposition.py`)

The plan in section 6 makes training chords by mixing single-note clips, so: is a recorded
chord what you get by adding two single takes? For each of the 12 chords, every single
take of its two tines (2-4 each, 1 s after the pluck) was laid under it, each with the
shift and gain that fit best around its own fundamental. Yardsticks through the same
procedure: a pseudo-chord (two OTHER takes truly added, same level ratio) and one take of
a note against another take of it.

| share of the energy that is wrong (median) | at the fundamentals | elsewhere |
|---|---|---|
| recorded chord against the sum of two takes | 0.19 (0.13-0.35) | 1.56 |
| true sum of two other takes against the sum of two takes | 0.15 (0.09-0.43) | 1.44 |
| one take against another, same session (22 pairs) | 0.12 | 1.11 |
| one take against another, the other session (52 pairs) | 0.21 | 1.23 |

- **The notes themselves add.** The fundamentals hold 83-98% of a chord's energy, and a
  chord differs from a sum of two takes there about as much as a true sum of other takes
  does, and as much as two takes of one note an hour apart do (the chords are all from
  the second session, the takes from both).
- **Each note is the same note.** Pitch in a chord against the tine alone: +0.4 cents in
  the median, 1.0 at most. Decay: x0.82-1.28 of the tine alone (5-95%; single takes among
  themselves x0.87-1.2). Outside that: x0.63 and x1.34 on notes 20 and 16 dB under their
  chord's louder one (a masked tail is measured badly), and x1.28 on one of equal loudness.
- **Elsewhere nothing can be said.** Outside the fundamentals (2-17% of the energy: thump,
  overtone, tines ringing along) no take predicts another: the error is over 100% for
  chords and for true sums alike. Superposition is not worse there than take-to-take
  variation, which is all this measure can show.
- **One chord is not a pure sum.** C4 + F4 (`edb0432a5c09`, the two lowest tines of any
  chord) has a tone at 619.1 Hz = f1 + f2 (265.6 + 353.7 = 619.3; no tine is there), 31 dB
  under the louder note, 18 dB over what the two takes have at that frequency and 35 dB
  over the room. It dies at 30 dB/s, about the two notes' rates added (18 + 17), as a
  product of the two would; the clip peaks at -32 dBFS, so it is not clipping. The
  labeller calls it "rings along". Of the other chords, 8 have at f1 + f2 no more than
  the takes do, or 4-6 dB more (two of them), at -53 to -68 dB, and 3 cannot be tested (the sum falls on a tine or a
  harmonic). Difference tones could not be tested at all (under 150 Hz or on a tine).
- **Not measured: how far apart the two notes of a chord start.** The estimate from the
  fitted shifts is off by -45 to +36 ms (5-95%) on sums of known offset: a slowly decaying
  tone shifted is nearly the same tone scaled, and the thumps differ between takes. An
  earlier try with band-passed envelopes was no better (the first pluck's thump is in the
  second note's band).

So mixing single-note clips is a fair stand-in for two-note chords on this instrument, as
far as 12 chords can show. What a mix lacks is the sum tone of two loud low tines; if
the detector turns out to report it on the recorded chords, a weak product of the two
takes can be added to the mix. Chords of three, and anything on another instrument, are
not covered.
