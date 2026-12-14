// Note labels of a clip of plucked notes (kalimba / pluck) with hand corrections: the
// controls to say a tone is a note or is not, add a note the labeller missed, undo a
// correction or clear them all (state in lib/pluckEditor.ts). Used by the Data page's clip
// view (AnalysisView) and by the take review (Takes page). Pitches are shown in Hz only:
// the instrument is tuned to itself, nothing here knows note names.
import { useEffect, useMemo, useState } from 'react'
import type { PluckEdit, PluckNotes } from '../api'
import {
  findTone,
  fmtHz,
  fmtT,
  listTones,
  STATE_TEXT,
  toneTitle,
  type PluckEditor,
  type Tone,
} from '../lib/pluckEditor'

/** What can be done to a tone: the buttons of the selected tone and of a tone in a list. */
export function ToneActions({ tone, editor }: { tone: Tone; editor: PluckEditor }) {
  const busy = editor.act.busy
  return (
    <>
      {tone.state !== 'note' && (
        <button disabled={busy} onClick={() => editor.edit('note', tone)}>
          It is a note
        </button>
      )}
      {tone.state !== 'rest' && (
        <button disabled={busy} onClick={() => editor.edit('rest', tone)}>
          Not a note
        </button>
      )}
      {tone.by_hand && (
        <button disabled={busy} onClick={() => editor.edit('auto', tone)} title="Drop this correction: back to what the labeller says">
          Undo correction
        </button>
      )}
    </>
  )
}

function editText(e: PluckEdit) {
  return `${e.verdict === 'note' ? 'is a note' : 'not a note'}: ${fmtHz(e.hz)} at ${fmtT(e.onset)}`
}

/** The correction controls, the selected tone and the lists of tones and corrections.
 *  `window`: only tones in this time span are listed (a long take). */
export function PluckPanel({
  data,
  editor,
  seek,
  window,
  label,
}: {
  data: PluckNotes
  editor: PluckEditor
  seek?: (t: number) => void
  window?: [number, number]
  label: string
}) {
  const all = useMemo(() => listTones(data), [data])
  const tones = useMemo(() => (window ? all.filter((t) => t.onset < window[1] && t.end > window[0]) : all), [all, window])
  const sel = findTone(all, editor.selected)
  const hand = data.edits.filter((e) => (e.by ?? 'hand') === 'hand')
  const pinned = data.edits.filter((e) => e.by === 'take')
  const rejected = tones.filter((t) => t.state === 'rest')
  const [confirming, setConfirming] = useState(false)
  useEffect(() => setConfirming(false), [data.edits.length])
  return (
    <div className="pluck-panel">
      <div className="row wrap">
        <button
          className={editor.adding ? 'sel' : ''}
          aria-pressed={editor.adding}
          onClick={() => {
            editor.setAdding(!editor.adding)
            editor.addAct.setError(null)
          }}
          title="Then click (or tap) the spectrogram where a note the labeller missed starts, at its pitch"
        >
          {editor.addAct.busy ? 'Measuring…' : editor.adding ? 'Cancel adding' : '+ Add a note'}
        </button>
        <span className="grow" />
        <span className="small muted">
          {hand.length === 0 ? 'no corrections' : `${hand.length} ${hand.length === 1 ? 'correction' : 'corrections'} by hand`}
          {pinned.length > 0 && ` · ${pinned.length} kept from the take`}
        </span>
        {confirming ? (
          <span className="row wrap" role="group" aria-label="Confirm clearing">
            <span className="small warn">
              Clear all {data.edits.length}? The labels go back to the labeller's
              {pinned.length > 0 ? ' (the ones kept from the take too)' : ''}.
            </span>
            <button
              className="danger"
              disabled={editor.act.busy}
              onClick={async () => {
                await editor.clear()
                setConfirming(false)
              }}
            >
              Yes, clear
            </button>
            <button onClick={() => setConfirming(false)}>Keep them</button>
          </span>
        ) : (
          <button className="danger" disabled={data.edits.length === 0 || editor.act.busy} onClick={() => setConfirming(true)}>
            Clear corrections
          </button>
        )}
      </div>
      {/* one line always there, so a message never moves the spectrogram under a click */}
      <div className="small status-line" aria-live="polite">
        {editor.addAct.error && !editor.adding ? (
          <span className="error">{editor.addAct.error}</span>
        ) : editor.act.error ? (
          <span className="error">{editor.act.error}</span>
        ) : editor.act.busy ? (
          <span className="muted">saving…</span>
        ) : null}
      </div>
      {sel && (
        <div className={`tone-card state-${sel.state}${sel.by_hand ? ' hand' : ''}`}>
          <div>
            <b>{fmtHz(sel.hz)}</b> at {fmtT(sel.onset)} · <b>{STATE_TEXT[sel.state]}</b>
            {sel.by_hand ? ' (set by hand)' : ''}
            <span className="muted small">
              {' '}
              · {sel.snr.toFixed(0)} dB over the room · dies at {sel.rate.toFixed(0)} dB/s
              {sel.state !== 'note' && sel.rel ? ` · ${sel.rel.toFixed(0)} dB under its pluck` : ''}
            </span>
          </div>
          {sel.state === 'rest' && sel.why && <div className="small muted">why not a note: {sel.why}</div>}
          <div className="row wrap">
            <ToneActions tone={sel} editor={editor} />
            {seek && <button onClick={() => seek(sel.onset - 0.3)}>▶ Play from here</button>}
            <button onClick={() => editor.setSelected(null)} aria-label="Close">
              ✕
            </button>
          </div>
        </div>
      )}
      <div className="tone-list" role="list" aria-label="Tones">
        {tones
          .filter((t) => t.state !== 'rest')
          .map((t, i) => (
            <button
              key={`t${i}`}
              role="listitem"
              className={`tone-chip state-${t.state}${t.by_hand ? ' hand' : ''}${t === sel ? ' sel' : ''}`}
              onClick={() => editor.setSelected(t)}
              title={toneTitle(t)}
            >
              {t.hz.toFixed(1)} Hz · {t.onset.toFixed(2)} s{t.state === 'unsure' ? ' · unsure' : ''}
              {t.by_hand ? ' ✎' : ''}
            </button>
          ))}
        {tones.every((t) => t.state === 'rest') && <span className="small muted">no notes{window ? ' in this window' : ''}</span>}
      </div>
      {rejected.length > 0 && (
        <details>
          <summary className="small muted">
            {rejected.length} {rejected.length === 1 ? 'tone' : 'tones'} not taken for a note
          </summary>
          <div className="tone-list col">
            {rejected.map((t, i) => (
              <button
                key={`r${i}`}
                className={`tone-chip state-rest${t.by_hand ? ' hand' : ''}${t === sel ? ' sel' : ''}`}
                onClick={() => editor.setSelected(t)}
              >
                {t.hz.toFixed(1)} Hz · {t.onset.toFixed(2)} s: {t.why}
              </button>
            ))}
          </div>
        </details>
      )}
      {data.edits.length > 0 && (
        <details>
          <summary className="small muted">corrections ({data.edits.length})</summary>
          {data.edits.map((e, i) => (
            <div key={i} className="row wrap small">
              <span className={e.verdict === 'note' ? 'label-hand-text' : 'label-handrest-text'}>{editText(e)}</span>
              {e.effect && <span className="muted">{e.effect}</span>}
              {e.by === 'take' && (
                <span className="muted" title={`Pinned when this clip was cut from its take, so a later change of the '${label}' decay cue cannot change it`}>
                  (kept from the take)
                </span>
              )}
              <button disabled={editor.act.busy} onClick={() => editor.edit('auto', e)}>
                Undo
              </button>
            </div>
          ))}
        </details>
      )}
    </div>
  )
}
