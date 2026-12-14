import { useEffect, useMemo, useRef, type ReactNode } from 'react'
import type { EventJson, KindScores, Onsets } from '../api'

// Inferno-ish colormap built from a few stops.
const STOPS: [number, [number, number, number]][] = [
  [0, [0, 0, 4]],
  [0.25, [87, 16, 110]],
  [0.5, [188, 55, 84]],
  [0.75, [249, 142, 9]],
  [1, [252, 255, 164]],
]
const LUT = (() => {
  const lut = new Uint8ClampedArray(256 * 3)
  for (let i = 0; i < 256; i++) {
    const x = i / 255
    let k = 0
    while (k < STOPS.length - 2 && x > STOPS[k + 1][0]) k++
    const [x0, c0] = STOPS[k]
    const [x1, c1] = STOPS[k + 1]
    const f = (x - x0) / (x1 - x0)
    for (let j = 0; j < 3; j++) lut[i * 3 + j] = c0[j] + f * (c1[j] - c0[j])
  }
  return lut
})()

function percentile(v: Float32Array, p: number): number {
  if (!v.length) return 0
  const step = Math.max(1, Math.floor(v.length / 5000))
  const s: number[] = []
  for (let i = 0; i < v.length; i += step) s.push(v[i])
  s.sort((a, b) => a - b)
  return s[Math.min(s.length - 1, Math.floor(p * s.length))]
}

/** Hz -> fractional bin index by interpolating the axis centre frequencies. */
function hzToBin(hz: number, freqs: number[]): number {
  if (hz <= freqs[0]) return 0
  for (let i = 1; i < freqs.length; i++) {
    if (hz <= freqs[i]) return i - 1 + (hz - freqs[i - 1]) / (freqs[i] - freqs[i - 1])
  }
  return freqs.length - 1
}

/** fractional bin index -> Hz (inverse of hzToBin). */
function binToHz(b: number, freqs: number[]): number {
  const i = Math.max(0, Math.min(freqs.length - 2, Math.floor(b)))
  return freqs[i] + (b - i) * (freqs[i + 1] - freqs[i])
}

/** A reference note drawn over the spectrogram (the plucked-note labeller). `state`: note
 *  (solid), unsure (dashed), rest (a tone not taken for a note: faint dotted); `hand`: set
 *  by a hand correction (drawn thicker, with a ring at the onset); `selected`: highlighted. */
export type SpecLabel = {
  onset: number
  end: number
  hz: number
  unsure?: boolean
  state?: 'note' | 'unsure' | 'rest'
  hand?: boolean
  selected?: boolean
  title?: string
}

export type SpectrogramProps = {
  values: Float32Array // row-major (nFrames x nBins)
  nFrames: number
  nBins: number
  freqs: number[]
  times: number[] // frame centre times
  events?: EventJson[]
  active?: EventJson[]
  /** where a matched tune's written notes were found: bars at the pitch each should have */
  notes?: { start: number; end: number; hz: number }[]
  /** reference pitch track (e.g. pYIN hum labels): [time s, Hz] points, Hz 0 = gap */
  pitch?: [number, number][]
  /** reference notes (the plucked-note labeller): a bar from onset to end at the pitch,
   *  with a tick at the onset; `unsure` ones are drawn dashed in another colour */
  labels?: SpecLabel[]
  /** click / tap on a drawn label (index into `labels`); the click then does not seek */
  onLabel?: (index: number) => void
  /** pick mode: a click reports (time, Hz) here instead of seeking */
  onPick?: (t: number, hz: number) => void
  /** coloured marks along the top (e.g. the plucks of a take); click calls onMark */
  marks?: { start: number; end: number; cls: string; title?: string }[]
  onMark?: (index: number) => void
  /** a shaded time span (e.g. the selected pluck's clip) */
  highlight?: { start: number; end: number } | null
  /** a line of text over the top of the spectrogram (no layout change), e.g. a mode hint */
  overlay?: ReactNode
  overlayError?: boolean
  scores?: number[]
  /** per-kind score traces (whistle, hum); drawn instead of `scores` when present */
  kindScores?: KindScores
  /** the model's onset output per kind: a tick at [time, Hz] where it takes a note to
   *  start, brighter the surer it is */
  onsets?: Onsets
  segments?: { start: number; end: number; label: string }[]
  playhead?: number | null
  vmin?: number
  vmax?: number
  height?: number
  onSeek?: (t: number) => void
}

export function Spectrogram(p: SpectrogramProps) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [lo, hi] = useMemo(() => {
    if (p.vmin !== undefined && p.vmax !== undefined) return [p.vmin, p.vmax]
    return [percentile(p.values, 0.02), percentile(p.values, 0.995)]
  }, [p.values, p.vmin, p.vmax])

  useEffect(() => {
    const c = canvas.current
    if (!c || !p.nFrames) return
    c.width = p.nFrames
    c.height = p.nBins
    const ctx = c.getContext('2d')!
    const img = ctx.createImageData(p.nFrames, p.nBins)
    const range = hi - lo || 1
    for (let t = 0; t < p.nFrames; t++) {
      for (let b = 0; b < p.nBins; b++) {
        const v = (p.values[t * p.nBins + b] - lo) / range
        const k = Math.max(0, Math.min(255, Math.round(v * 255))) * 3
        const o = ((p.nBins - 1 - b) * p.nFrames + t) * 4
        img.data[o] = LUT[k]
        img.data[o + 1] = LUT[k + 1]
        img.data[o + 2] = LUT[k + 2]
        img.data[o + 3] = 255
      }
    }
    ctx.putImageData(img, 0, 0)
  }, [p.values, p.nFrames, p.nBins, lo, hi])

  const t0 = p.times[0] ?? 0
  const t1 = p.times[p.times.length - 1] ?? 1
  const span = Math.max(t1 - t0, 1e-3)
  const h = p.height ?? 220
  const x = (t: number) => ((t - t0) / span) * 1000
  const y = (hz: number) => (1 - hzToBin(hz, p.freqs) / (p.nBins - 1)) * 1000
  const ticks = [100, 200, 500, 1000, 2000, 3000, 4000, 6000].filter(
    (f) => f >= p.freqs[0] && f <= p.freqs[p.freqs.length - 1],
  )

  const line = (e: EventJson) => e.contour.map(([t, hz]) => `${x(t)},${y(hz)}`).join(' ')
  const kindClass = (e: EventJson) => `kind-${e.kind ?? 'whistle'}`
  const trace = (s: number[]) => s.map((v, i) => `${x(p.times[i])},${1000 - v * 180}`).join(' ')
  const kindTraces = Object.entries(p.kindScores ?? {}).filter(([, s]) => s.length === p.times.length)
  // split the reference pitch track into voiced runs, one polyline each
  const pitchRuns = useMemo(() => {
    const lo = p.freqs[0]
    const hi = p.freqs[p.freqs.length - 1]
    const runs: [number, number][][] = [[]]
    for (const pt of p.pitch ?? []) {
      if (pt[1] >= lo && pt[1] <= hi) runs[runs.length - 1].push(pt)
      else if (runs[runs.length - 1].length) runs.push([])
    }
    return runs.filter((r) => r.length > 1)
  }, [p.pitch, p.freqs])

  return (
    <div
      className={`spec${p.onPick ? ' picking' : ''}`}
      style={{ height: h }}
      onClick={(ev) => {
        const r = (ev.currentTarget as HTMLDivElement).getBoundingClientRect()
        const t = t0 + ((ev.clientX - r.left) / r.width) * span
        if (p.onPick) {
          const fy = (ev.clientY - r.top) / r.height
          p.onPick(t, binToHz((1 - fy) * (p.nBins - 1), p.freqs))
        } else p.onSeek?.(t)
      }}
    >
      <canvas ref={canvas} />
      <svg viewBox="0 0 1000 1000" preserveAspectRatio="none">
        {p.segments?.map((s, i) => (
          <rect
            key={i}
            x={x(s.start)}
            width={x(s.end) - x(s.start)}
            y={0}
            height={1000}
            className={`seg seg-${s.label}`}
          />
        ))}
        {p.events?.map((e, i) => (
          <polyline key={i} points={line(e)} className={`ev ${kindClass(e)}`} vectorEffect="non-scaling-stroke" />
        ))}
        {p.notes?.map((n, i) => (
          <line key={`n${i}`} x1={x(n.start)} x2={x(n.end)} y1={y(n.hz)} y2={y(n.hz)} className="tune-note" vectorEffect="non-scaling-stroke" />
        ))}
        {pitchRuns.map((r, i) => (
          <polyline
            key={`p${i}`}
            points={r.map(([t, hz]) => `${x(t)},${y(hz)}`).join(' ')}
            className="pitch"
            vectorEffect="non-scaling-stroke"
          />
        ))}
        {p.highlight && (
          <rect
            x={x(p.highlight.start)}
            width={Math.max(1, x(p.highlight.end) - x(p.highlight.start))}
            y={0}
            height={1000}
            className="spec-highlight"
          />
        )}
        {p.labels?.map((n, i) => {
          if (n.hz < p.freqs[0] || n.hz > p.freqs[p.freqs.length - 1] || n.end < t0 || n.onset > t1) return null
          const state = n.state ?? (n.unsure ? 'unsure' : 'note')
          const cls = `label-note ${state}${n.hand ? ' hand' : ''}${n.selected ? ' sel' : ''}${p.onLabel ? ' pickable' : ''}`
          return (
            <g
              key={`l${i}`}
              className={cls}
              onClick={
                p.onLabel && !p.onPick
                  ? (ev) => {
                      ev.stopPropagation()
                      p.onLabel!(i)
                    }
                  : undefined
              }
            >
              {n.title && <title>{n.title}</title>}
              <line x1={x(n.onset)} x2={x(n.end)} y1={y(n.hz)} y2={y(n.hz)} vectorEffect="non-scaling-stroke" />
              <line x1={x(n.onset)} x2={x(n.onset)} y1={y(n.hz) - 22} y2={y(n.hz) + 22} vectorEffect="non-scaling-stroke" />
              {p.onLabel && (
                <line
                  className="hit"
                  x1={x(n.onset)}
                  x2={Math.max(x(n.end), x(n.onset) + 8)}
                  y1={y(n.hz)}
                  y2={y(n.hz)}
                  vectorEffect="non-scaling-stroke"
                />
              )}
            </g>
          )
        })}
        {p.marks?.map((m, i) => (
          <rect
            key={`m${i}`}
            x={x(m.start)}
            width={Math.max(4, x(m.end) - x(m.start))}
            y={0}
            height={22}
            className={`spec-mark ${m.cls}`}
            onClick={
              p.onMark
                ? (ev) => {
                    ev.stopPropagation()
                    p.onMark!(i)
                  }
                : undefined
            }
          >
            {m.title && <title>{m.title}</title>}
          </rect>
        ))}
        {Object.entries(p.onsets ?? {}).flatMap(([kind, marks]) =>
          marks
            .filter(([t, hz]) => t >= t0 && t <= t1 && hz >= p.freqs[0] && hz <= p.freqs[p.freqs.length - 1])
            .map(([t, hz, prob], i) => (
              <line
                key={`o-${kind}-${i}`}
                x1={x(t)}
                x2={x(t)}
                y1={y(hz) - 30}
                y2={y(hz) + 30}
                className={`onset kind-${kind}`}
                opacity={0.3 + 0.7 * prob}
                vectorEffect="non-scaling-stroke"
              />
            )),
        )}
        {p.active?.map((e, i) => (
          <polyline key={`a${i}`} points={line(e)} className={`ev active ${kindClass(e)}`} vectorEffect="non-scaling-stroke" />
        ))}
        {kindTraces.map(([kind, s]) => (
          <polyline key={`s-${kind}`} className={`score kind-${kind}`} vectorEffect="non-scaling-stroke" points={trace(s)} />
        ))}
        {kindTraces.length === 0 && p.scores && p.scores.length === p.times.length && (
          <polyline className="score" vectorEffect="non-scaling-stroke" points={trace(p.scores)} />
        )}
        {p.playhead != null && (
          <line x1={x(p.playhead)} x2={x(p.playhead)} y1={0} y2={1000} className="playhead" vectorEffect="non-scaling-stroke" />
        )}
      </svg>
      {p.overlay && <div className={`spec-overlay${p.overlayError ? ' error' : ''}`}>{p.overlay}</div>}
      <div className="ticks">
        {ticks.map((f) => (
          <span key={f} style={{ top: `${y(f) / 10}%` }}>
            {f >= 1000 ? `${f / 1000}k` : f}
          </span>
        ))}
      </div>
    </div>
  )
}
