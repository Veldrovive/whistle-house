// Plucked-note labels with hand corrections, the logic side of components/PluckLabels.tsx:
// which tones to show, spectrogram labels for them, and the corrections' state and calls
// (POST / DELETE /api/recordings/<id>/pluck-edits). Pitches in Hz only.
import { useCallback, useEffect, useState } from 'react'
import { api, type PluckNotes, type PluckTone, type PluckVerdict } from '../api'
import type { SpecLabel } from '../components/Spectrogram'
import { useAction } from './hooks'

export type ToneState = 'note' | 'unsure' | 'rest'
export type Tone = PluckTone & { state: ToneState }
export type ToneRef = { onset: number; hz: number }

/** Rejected tones louder than this over the room are listed (and drawn) so they can be
 *  made notes; quieter ones are mostly overtones and room tones. */
export const REST_LIST_SNR = 30

const cents = (a: number, b: number) => Math.abs(1200 * Math.log2(a / b))
export const fmtHz = (hz: number) => `${hz.toFixed(1)} Hz`
export const fmtT = (t: number) => `${t.toFixed(2)} s`

/** A soft pluck the labeller did not take for a note (a take lists it as a `weak` pluck). */
export const isSoftPluck = (t: PluckTone) => t.why === 'too weak for a note' && t.rel === 0

/** Every tone worth showing, in time order: notes, unsure tones, and the rejected tones
 *  that are loud enough or were set by hand; within `window` = [t0, t1] s if given. */
export function listTones(d: PluckNotes, window?: [number, number]): Tone[] {
  const all: Tone[] = [
    ...d.notes.map((t) => ({ ...t, state: 'note' as const })),
    ...d.unsure.map((t) => ({ ...t, state: 'unsure' as const })),
    ...d.rest.filter((t) => t.snr >= REST_LIST_SNR || t.by_hand || isSoftPluck(t)).map((t) => ({ ...t, state: 'rest' as const })),
  ]
  return all
    .filter((t) => !window || (t.onset < window[1] && t.end > window[0]))
    .sort((a, b) => a.onset - b.onset || a.hz - b.hz)
}

/** The tone of `tones` nearest to `ref` (within 0.15 s and 50 cents), if any. */
export function findTone(tones: Tone[], ref: ToneRef | null): Tone | null {
  if (!ref) return null
  let best: Tone | null = null
  let bestD = Infinity
  for (const t of tones) {
    if (Math.abs(t.onset - ref.onset) > 0.15 || cents(t.hz, ref.hz) > 50) continue
    const d = Math.abs(t.onset - ref.onset) * 1000 + cents(t.hz, ref.hz)
    if (d < bestD) [best, bestD] = [t, d]
  }
  return best
}

/** Shown over the spectrogram while 'add a note' is on (an overlay: it moves nothing). */
export const ADD_HINT = 'Click where the note starts, at its pitch · Esc to stop'

/** The add-a-note overlay: the hint, or why the last try was refused (no layout change). */
export function addOverlay(e: { adding: boolean; addAct: { busy: boolean; error: string | null } }): string | undefined {
  if (!e.adding) return undefined
  if (e.addAct.busy) return 'Measuring…'
  return e.addAct.error ? `${e.addAct.error} · try again, or Esc` : ADD_HINT
}

export const STATE_TEXT: Record<ToneState, string> = { note: 'note', unsure: 'unsure', rest: 'not a note' }

export function toneTitle(t: Tone): string {
  const by = t.by_hand ? ' (set by hand)' : ''
  const why = t.state === 'rest' && t.why ? `: ${t.why}` : ''
  return `${fmtHz(t.hz)} at ${fmtT(t.onset)} · ${STATE_TEXT[t.state]}${by}${why} · ${t.snr.toFixed(0)} dB over the room`
}

/** Spectrogram labels for a list of tones (same order, so onLabel's index maps back). */
export function specLabels(tones: Tone[], selected: Tone | null): SpecLabel[] {
  return tones.map((t) => ({
    onset: t.onset,
    end: t.end,
    hz: t.hz,
    state: t.state,
    hand: !!t.by_hand,
    selected: t === selected,
    title: toneTitle(t),
  }))
}

/** State + actions of the corrections of one recording. `onChanged` gets the labels the
 *  server returns after every change (re-render from them). */
export function usePluckEditor(recId: string, onChanged: (p: PluckNotes) => void) {
  const [selected, setSelected] = useState<ToneRef | null>(null)
  const [adding, setAdding] = useState(false)
  const act = useAction()
  const addAct = useAction()
  const { setError } = act
  const setAddError = addAct.setError
  useEffect(() => {
    setSelected(null)
    setAdding(false)
    setError(null)
    setAddError(null)
  }, [recId, setError, setAddError])
  useEffect(() => {
    if (!adding) return setAddError(null) // a refusal is shown only while the mode is on
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && setAdding(false)
    window.addEventListener('keydown', esc)
    return () => window.removeEventListener('keydown', esc)
  }, [adding, setAddError])

  const edit = useCallback(
    async (verdict: PluckVerdict, t: ToneRef) => {
      const p = await act.run(() => api.pluckEdit(recId, verdict, t.onset, t.hz))
      if (p) onChanged(p)
      return p
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [recId, onChanged],
  )
  /** "add a note" mode: a note where the labeller has none, at a clicked (time, Hz). */
  const add = useCallback(
    async (t: number, hz: number) => {
      const p = await addAct.run(() => api.pluckEdit(recId, 'note', Math.max(0, t), hz))
      if (p) {
        onChanged(p)
        setAdding(false)
        setSelected({ onset: t, hz })
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [recId, onChanged],
  )
  /** Drop every correction (the caller asks first: PluckPanel confirms in the page). */
  const clear = useCallback(
    async () => {
      const p = await act.run(() => api.clearPluckEdits(recId))
      if (p) {
        onChanged(p)
        setSelected(null)
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [recId, onChanged],
  )
  return { selected, setSelected, adding, setAdding, act, addAct, edit, add, clear }
}
export type PluckEditor = ReturnType<typeof usePluckEditor>

