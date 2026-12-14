// Takes: record many plucked notes in one go (a "take": label kalimba / pluck, tag `take`),
// let the note labeller split it into plucks, correct it where it is wrong, and cut the
// plucks into one clip each (data/takes.py on the server). /takes = record + list + what the
// data covers; /takes/<id> = the review of one take. Pitches are in Hz only.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import {
  api,
  decodeBlock,
  isTake,
  TAKE_TAG,
  type Analysis,
  type EngineStatus,
  type PluckCoverage,
  type PluckNotes,
  type Recording,
  type TakeCommit,
  type TakePluck,
  type TakeView,
} from '../api'
import { PluckPanel, ToneActions } from '../components/PluckLabels'
import { addOverlay, findTone, fmtHz, listTones, specLabels, usePluckEditor, type PluckEditor, type Tone, type ToneRef } from '../lib/pluckEditor'
import { Spectrogram } from '../components/Spectrogram'
import { fmtDate, useAction, useLoad } from '../lib/hooks'

const TAKE_LABELS = ['kalimba', 'pluck']
const STATUS_TEXT: Record<string, string> = {
  cuttable: 'cuttable',
  overlaps: 'overlaps',
  edge: 'at the edge',
  unsure: 'unsure',
  weak: 'too soft?',
  added: 'added',
}
const STATUS_HELP: Record<string, string> = {
  cuttable: 'can be cut into a clip of its own',
  overlaps: 'an earlier note still rings, or the next pluck came too soon: stays in the take only',
  edge: 'too close to the start or the end of the take',
  unsure: 'has a tone the labeller cannot settle: say whether it is a note',
  weak: 'a soft pluck the labeller did not take for a note: confirm it if it is one',
  added: 'a clip was cut from it',
}
const STATE_LABEL = { note: 'note', unsure: 'unsure', rest: 'not a note' } as const
const STATUS_ORDER = ['cuttable', 'weak', 'unsure', 'overlaps', 'edge', 'added']

const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
const cents = (a: number, b: number) => Math.abs(1200 * Math.log2(a / b))
const store = {
  get: (k: string) => {
    try {
      return localStorage.getItem(k)
    } catch {
      return null
    }
  },
  set: (k: string, v: string | null) => {
    try {
      if (v === null) localStorage.removeItem(k)
      else localStorage.setItem(k, v)
    } catch {
      /* storage blocked: only a convenience */
    }
  },
}

export function Takes() {
  const { id } = useParams()
  return id ? <TakeReview key={id} id={id} /> : <TakesHome />
}

// ------------------------------------------------------------------------------ home

function TakesHome() {
  const recs = useLoad(() => api.recordings(), [])
  const takes = useMemo(
    () => (recs.data ?? []).filter((r) => isTake(r) && TAKE_LABELS.includes(r.label)).sort((a, b) => b.created.localeCompare(a.created)),
    [recs.data],
  )
  const [covLabel, setCovLabel] = useState(store.get('takes.label') ?? 'kalimba')
  const cov = useLoad(() => api.pluckCoverage(covLabel), [covLabel])
  return (
    <div className="page">
      <RecordTake onLabel={setCovLabel} />
      <h3>Takes</h3>
      <TakeList takes={takes} loaded={recs.data !== null} />
      <h3>
        What the data has{' '}
        <select value={covLabel} onChange={(e) => setCovLabel(e.target.value)} aria-label="Instrument">
          {TAKE_LABELS.map((l) => (
            <option key={l}>{l}</option>
          ))}
        </select>
      </h3>
      {cov.error && <div className="error">{cov.error}</div>}
      {!cov.data && !cov.error && <div className="muted">counting… (the first time, every clip is labelled: a minute or two)</div>}
      {cov.data && <CoverageTable have={cov.data} />}
    </div>
  )
}

/** Record / Stop for a take, with the time against the cap. */
function RecordTake({ onLabel }: { onLabel?: (l: string) => void }) {
  const [label, setLabel] = useState(store.get('takes.label') ?? 'kalimba')
  const [notes, setNotes] = useState('')
  const [status, setStatus] = useState<EngineStatus | null>(null)
  const [mine, setMine] = useState(store.get('takes.recording') === '1')
  const [saved, setSaved] = useState<Recording | null>(null)
  const { busy, error, run } = useAction()
  const navigate = useNavigate()
  useEffect(() => {
    const tick = () =>
      api
        .status()
        .then((s) => setStatus(s.engine))
        .catch(() => setStatus(null))
    tick()
    const h = setInterval(tick, 500)
    return () => clearInterval(h)
  }, [])
  const setMineStored = (v: boolean) => {
    setMine(v)
    store.set('takes.recording', v ? '1' : null)
  }
  const live = status?.state === 'running'
  const recording = !!status?.recording
  const elsewhere = recording && !mine
  const max = status?.recording_max_seconds ?? 600
  const secs = status?.recording_seconds ?? 0

  const start = async () => {
    setSaved(null)
    const s = await run(() => api.recordStart({ label, notes, tags: [TAKE_TAG] }))
    if (s) {
      setStatus(s)
      setMineStored(true)
    }
  }
  const stop = async () => {
    const r = await run(api.recordStop)
    setMineStored(false)
    if (r && isTake(r)) navigate(`/takes/${r.id}`)
    else if (r) setSaved(r)
  }
  const discard = async () => {
    if (!confirm(`Throw away this recording (${mmss(secs)})? It is not saved.`)) return
    await run(api.recordCancel)
    setMineStored(false)
  }
  return (
    <div className="card">
      <div className="row wrap">
        <label>
          Instrument{' '}
          <select
            value={label}
            disabled={recording}
            onChange={(e) => {
              setLabel(e.target.value)
              store.set('takes.label', e.target.value)
              onLabel?.(e.target.value)
            }}
          >
            {TAKE_LABELS.map((l) => (
              <option key={l}>{l}</option>
            ))}
          </select>
        </label>
        <label className="row grow" style={{ minWidth: 200 }}>
          Note{' '}
          <input
            className="grow"
            value={notes}
            disabled={recording}
            placeholder="optional: which instrument, how it was played"
            onChange={(e) => setNotes(e.target.value)}
          />
        </label>
      </div>
      <div className="row wrap">
        {!recording ? (
          <button className="rec" disabled={!live || busy} onClick={start}>
            ● Record a take
          </button>
        ) : (
          <>
            <button className="rec on" disabled={busy} onClick={stop}>
              ■ Stop and label
            </button>
            <button className="danger" disabled={busy} onClick={discard}>
              Discard
            </button>
          </>
        )}
        {recording && (
          <>
            <span className="take-status">
              {mmss(secs)} / {mmss(max)}
            </span>
            <div className={`meter grow${status?.recording_full ? ' full' : ''}`} aria-hidden>
              <span style={{ width: `${Math.min(100, (secs / max) * 100)}%` }} />
            </div>
          </>
        )}
      </div>
      <div className="small muted">
        Pluck one note (or chord) at a time and let it ring out before the next. Soft and loud, every tine; the labeller cuts
        the take into one clip per pluck afterwards.
      </div>
      {status?.recording_full && (
        <div className="warn">The {mmss(max)} limit is reached: nothing after it is kept. Stop to save the take.</div>
      )}
      {elsewhere && (
        <div className="warn small">
          A recording is already running (started on the Live page or in another window). Stop it here to save it, or there.
        </div>
      )}
      {status && !live && (
        <div className="warn small">
          The live engine is not running ({status.state}
          {status.error ? `: ${status.error}` : ''}), so nothing can be recorded. Start it on the <Link to="/live">Live</Link> page.
        </div>
      )}
      {!status && <div className="warn small">No answer from the server.</div>}
      {error && <div className="error">{error}</div>}
      {saved && (
        <div className="ok small">
          Saved {saved.label} recording <Link to={`/data?rec=${saved.id}`}>{saved.id}</Link> ({saved.duration.toFixed(1)} s). It
          was not started as a take, so it is an ordinary clip.
        </div>
      )}
    </div>
  )
}

function countsText(counts: Record<string, number>) {
  const keys = [...STATUS_ORDER, ...Object.keys(counts).filter((k) => !STATUS_ORDER.includes(k))]
  return keys
    .filter((s) => counts[s])
    .map((s) => `${counts[s]} ${STATUS_TEXT[s] ?? s}`)
    .join(' · ')
}

/** The takes, newest first, with their counts once labelled. */
function TakeList({ takes, loaded }: { takes: Recording[]; loaded: boolean }) {
  const [views, setViews] = useState<Record<string, TakeView>>({})
  const ids = takes
    .slice(0, 12)
    .map((t) => t.id)
    .join(',')
  useEffect(() => {
    // one at a time: asking for a take that is not labelled starts its labelling
    let stale = false
    ;(async () => {
      for (const id of ids.split(',').filter(Boolean)) {
        if (stale) return
        try {
          const v = await api.take(id)
          if (!stale) setViews((vs) => ({ ...vs, [id]: v }))
        } catch {
          /* shown as unknown */
        }
      }
    })()
    return () => {
      stale = true
    }
  }, [ids])
  if (!loaded) return <div className="muted">loading…</div>
  if (!takes.length) return <div className="muted">No takes yet: record one above.</div>
  return (
    <div className="list">
      {takes.map((t) => {
        const v = views[t.id]
        return (
          <Link key={t.id} to={`/takes/${t.id}`} className="item clickable take-item">
            <div className="row wrap">
              <b>{fmtDate(t.created)}</b>
              <span className={`tag tag-${t.label}`}>{t.label}</span>
              <span>{mmss(t.duration)}</span>
              {t.notes && <span className="muted small">{t.notes}</span>}
            </div>
            <div className="small muted">
              {!v && 'not looked at yet'}
              {v?.state === 'working' && 'labelling…'}
              {v?.state === 'error' && <span className="error">labelling failed</span>}
              {v?.state === 'ready' && `${v.plucks.length} plucks: ${countsText(v.counts)}`}
            </div>
          </Link>
        )
      })}
    </div>
  )
}

// ------------------------------------------------------------------------------ coverage

const BANDS = ['soft', 'medium', 'loud'] as const

/** Single-note clips by pitch and loudness: what the data has, and what a take would add. */
function CoverageTable({ have, withTake }: { have: PluckCoverage; withTake?: PluckCoverage }) {
  const rows = useMemo(() => {
    type Row = { hz: number; have: Record<string, number>; add: Record<string, number> }
    const out: Row[] = have.pitches.map((p) => ({
      hz: p.hz,
      have: { soft: p.soft, medium: p.medium, loud: p.loud, count: p.count },
      add: { soft: 0, medium: 0, loud: 0, count: 0 },
    }))
    for (const p of withTake?.pitches ?? []) {
      const r = out.find((o) => cents(o.hz, p.hz) <= (have.cluster_cents ?? 40))
      const tgt = r ?? { hz: p.hz, have: { soft: 0, medium: 0, loud: 0, count: 0 }, add: { soft: 0, medium: 0, loud: 0, count: 0 } }
      if (!r) out.push(tgt)
      for (const b of [...BANDS, 'count'] as const) tgt.add[b] = Math.max(0, p[b] - tgt.have[b])
    }
    return out.sort((a, b) => a.hz - b.hz)
  }, [have, withTake])
  const [lo, hi] = [have.bands.soft[1], have.bands.loud[0]]
  const cell = (n: number, plus: number) => (
    <>
      {n}
      {plus > 0 && <span className="plus"> +{plus}</span>}
    </>
  )
  if (!rows.length) return <div className="muted">No single-note {have.label} clips yet.</div>
  return (
    <div className="scroll-x">
      <table className="coverage small">
        <thead>
          <tr>
            <th>pitch</th>
            <th title={`under ${lo} dB over the room`}>soft</th>
            <th title={`${lo}-${hi} dB over the room`}>medium</th>
            <th title={`${hi} dB and more over the room`}>loud</th>
            <th>all</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              <td>{fmtHz(r.hz)}</td>
              {BANDS.map((b) => {
                const n = r.have[b] + r.add[b]
                return (
                  <td key={b} className={n === 0 ? 'empty' : n <= 2 ? 'thin' : ''}>
                    {cell(r.have[b], r.add[b])}
                  </td>
                )
              })}
              <td>{cell(r.have.count, r.add.count)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="small muted">
        {have.clips} single-note {have.label} clips{withTake ? '; +n = what this take would add' : ''}. Red: none at that
        loudness, yellow: 1-2. Pitches are grouped from the clips themselves, so a tine with no clip at all is not listed.
      </div>
    </div>
  )
}

// ------------------------------------------------------------------------------ review

type Ready = Extract<TakeView, { state: 'ready' }>

/** The full tone (with its onset) of a tone of a pluck, for a correction. */
function pluckTone(v: PluckNotes, p: TakePluck, hz: number): ToneRef {
  const t = [...v.notes, ...v.unsure, ...v.rest].find((t) => Math.abs(t.onset - p.onset) <= 0.1 && cents(t.hz, hz) < 10)
  return t ?? { onset: p.onset, hz }
}
/** The soft tone of a `weak` pluck (the labeller's "too weak for a note"). */
function weakTone(v: PluckNotes, p: TakePluck): ToneRef | null {
  const near = v.rest
    .filter((t) => Math.abs(t.onset - p.onset) <= 0.1 && /weak/.test(t.why))
    .sort((a, b) => b.snr - a.snr)[0]
  if (near) return near
  const hz = (p.notes[0] ?? p.unsure[0])?.hz
  return hz ? { onset: p.onset, hz } : null
}
const loudness = (p: TakePluck, v: Ready) => {
  const snr = Math.max(...[...p.notes, ...p.unsure].map((t) => t.snr), -Infinity)
  if (!isFinite(snr)) return ''
  const [lo, hi] = [v.coverage.bands.soft[1] ?? 38, v.coverage.bands.loud[0] ?? 50]
  return `${snr.toFixed(0)} dB · ${snr < lo ? 'soft' : snr < hi ? 'medium' : 'loud'}`
}

function TakeReview({ id }: { id: string }) {
  const rec = useLoad(() => api.recording(id), [id])
  const [view, setView] = useState<TakeView | null>(null)
  const [loadErr, setLoadErr] = useState<string | null>(null)
  const [poll, setPoll] = useState(0)
  const reload = useCallback(() => setPoll((n) => n + 1), [])
  useEffect(() => {
    let stale = false
    let timer: ReturnType<typeof setTimeout> | undefined
    const get = () =>
      api
        .take(id)
        .then((v) => {
          if (stale) return
          setView(v)
          setLoadErr(null)
          if (v.state === 'working') timer = setTimeout(get, 1500)
        })
        .catch((e) => !stale && setLoadErr(String(e.message ?? e)))
    get()
    return () => {
      stale = true
      clearTimeout(timer)
    }
  }, [id, poll])

  return (
    <div className="page">
      <div className="row wrap">
        <Link to="/takes">← all takes</Link>
        <b>Take {rec.data ? fmtDate(rec.data.created) : id}</b>
        {rec.data && (
          <>
            <span className={`tag tag-${rec.data.label}`}>{rec.data.label}</span>
            <span>{mmss(rec.data.duration)}</span>
            {rec.data.notes && <span className="muted small">{rec.data.notes}</span>}
            <Link className="small" to={`/data?rec=${id}`}>
              on the Data page
            </Link>
          </>
        )}
      </div>
      {loadErr && <div className="error">{loadErr}</div>}
      {!view && !loadErr && <div className="muted">loading…</div>}
      {view?.state === 'working' && (
        <div className="card">
          <div>
            Labelling the take… <span className="take-status">{view.seconds.toFixed(0)} s</span>
          </div>
          <div className="small muted">
            The labeller goes through the whole take once (on the Pi this can take minutes). You can leave this page and come
            back.
          </div>
        </div>
      )}
      {view?.state === 'error' && (
        <div className="card">
          <div className="error">Labelling failed: {view.error}</div>
          <div>
            <button onClick={reload}>Try again</button>
          </div>
        </div>
      )}
      {view?.state === 'ready' && <ReadyReview id={id} view={view} setView={setView} reload={reload} />}
    </div>
  )
}

function ReadyReview({
  id,
  view,
  setView,
  reload,
}: {
  id: string
  view: Ready
  setView: (v: TakeView) => void
  reload: () => void
}) {
  const W = typeof window !== 'undefined' && window.innerWidth < 640 ? 8 : 16
  const [w0, setW0] = useState(0)
  const w1 = Math.min(view.duration, w0 + W)
  const win = useMemo<[number, number]>(() => [w0, w0 + W], [w0, W])
  // the selected pluck and the unticked ones by onset: a correction renumbers the plucks
  const [selOnset, setSelOnset] = useState<number | null>(null)
  const sel = selOnset === null ? null : (view.plucks.find((p) => Math.abs(p.onset - selOnset) < 0.05)?.index ?? null)
  const setSel = (i: number) => setSelOnset(view.plucks[i].onset)
  const [unticked, setUnticked] = useState<Set<string>>(new Set())
  const key = (p: TakePluck) => p.onset.toFixed(2)
  const [commitNotes, setCommitNotes] = useState('')
  const [result, setResult] = useState<TakeCommit | null>(null)
  const commit = useAction()
  const rowRefs = useRef(new Map<number, HTMLDivElement>())

  // corrections: apply the labels at once, then fetch the take again for the plucks' status
  const onChanged = useCallback(
    (p: PluckNotes) => {
      setView({ ...view, ...p })
      reload()
    },
    [view, setView, reload],
  )
  const editor = usePluckEditor(id, onChanged)

  // spectrogram of the window (analysed on the server, cached per window)
  const cache = useRef(new Map<number, Analysis>())
  const [an, setAn] = useState<Analysis | null>(null)
  const anAct = useAction()
  useEffect(() => {
    const hit = cache.current.get(w0)
    if (hit) return setAn(hit)
    let stale = false
    anAct.run(() => api.analyze(id, undefined, [w0, w0 + W])).then((a) => {
      if (!a || stale) return
      cache.current.set(w0, a)
      setAn(a)
    })
    return () => {
      stale = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, w0, W])
  const raw = useMemo(() => (an ? decodeBlock(an.raw) : null), [an])

  const showTime = useCallback(
    (t: number) => {
      if (t >= w0 + 0.3 && t <= w0 + W - 1) return
      const start = Math.max(0, Math.min(Math.floor((t - W * 0.25) / 2) * 2, Math.ceil((view.duration - W) / 2) * 2))
      setW0(Math.max(0, start))
    },
    [w0, W, view.duration],
  )
  const select = (i: number, from: 'list' | 'spec') => {
    setSel(i)
    const p = view.plucks[i]
    showTime(p.onset)
    const first = p.notes[0] ?? p.unsure[0]
    if (first) editor.setSelected(pluckTone(view, p, first.hz))
    else {
      const w = weakTone(view, p)
      if (w) editor.setSelected(w)
    }
    if (from === 'spec') rowRefs.current.get(i)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }

  // audio: the whole take; a pluck plays from its clip's start to its end
  const audio = useRef<HTMLAudioElement>(null)
  const stopAt = useRef<number | null>(null)
  const [playhead, setPlayhead] = useState<number | null>(null)
  useEffect(() => {
    let raf = 0
    const loop = () => {
      const a = audio.current
      if (a && !a.paused) {
        setPlayhead(a.currentTime)
        if (stopAt.current !== null && a.currentTime >= stopAt.current) {
          a.pause()
          stopAt.current = null
        }
      }
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [])
  const play = (from: number, to: number | null = null) => {
    const a = audio.current
    if (!a) return
    stopAt.current = to
    a.currentTime = Math.max(0, from)
    a.play()
  }
  // follow playback onto the next window
  useEffect(() => {
    if (playhead !== null && audio.current && !audio.current.paused && playhead > w0 + W - 0.5 && w0 + W < view.duration)
      setW0(Math.floor(playhead / 2) * 2)
  }, [playhead, w0, W, view.duration])

  const tones = useMemo(() => listTones(view, [w0 - 2, w0 + W + 2]), [view, w0, W])
  const allTones = useMemo(() => listTones(view), [view])
  const selTone = findTone(tones, editor.selected)
  const labels = useMemo(() => specLabels(tones, selTone), [tones, selTone])
  const inWin = view.plucks.filter((p) => p.onset < w0 + W && p.cut_stop > w0)
  const cuttable = view.plucks.filter((p) => p.status === 'cuttable')
  const chosen = cuttable.filter((p) => !unticked.has(key(p))).map((p) => p.index)
  const selP = sel !== null ? view.plucks[sel] : null
  // the list: plucks, and between them every tone set "not a note" by hand that is no
  // longer part of a pluck (a single note taken away), so it can be undone where it was
  const listItems = useMemo(() => {
    const orphans = allTones.filter(
      (t) => t.state === 'rest' && t.by_hand && !view.plucks.some((p) => Math.abs(p.onset - t.onset) <= 0.1),
    )
    return [...view.plucks.map((p) => ({ p, t: p.onset })), ...orphans.map((tone) => ({ tone, t: tone.onset }))].sort(
      (a, b) => a.t - b.t,
    )
  }, [view.plucks, allTones])

  // keep the selected tone if it moved out of the list (after an edit)
  useEffect(() => {
    if (editor.selected && !findTone(allTones, editor.selected)) editor.setSelected(null)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [allTones])

  const doCommit = async () => {
    const r = await commit.run(() => api.commitTake(id, chosen, commitNotes))
    if (r) {
      setResult(r)
      reload()
    }
  }

  return (
    <>
      <div className="card">
        <div>
          <b>{view.plucks.length} plucks</b>: {countsText(view.counts) || 'none'}
        </div>
        <div className="small muted">
          {STATUS_ORDER.filter((s) => view.counts[s]).map((s) => (
            <span key={s} title={STATUS_HELP[s]} style={{ marginRight: 10 }}>
              <span className={`st-tag st-${s}`}>{STATUS_TEXT[s]}</span> {STATUS_HELP[s]}
            </span>
          ))}
        </div>
      </div>

      <div className="card">
        <audio ref={audio} controls src={api.audioUrl(id)} style={{ width: '100%' }} onPause={() => setPlayhead(audio.current?.currentTime ?? null)} />
        <div className="row wrap">
          <button disabled={w0 <= 0} onClick={() => setW0(Math.max(0, w0 - (W - 2)))} aria-label="Earlier">
            ◀ Earlier
          </button>
          <span className="take-status small">
            {w0.toFixed(0)}–{w1.toFixed(0)} s of {mmss(view.duration)} · {inWin.length} plucks here
          </span>
          <button disabled={w0 + W >= view.duration} onClick={() => setW0(w0 + (W - 2))} aria-label="Later">
            Later ▶
          </button>
          {anAct.busy && <span className="small muted">loading spectrogram…</span>}
          {anAct.error && <span className="small error">{anAct.error}</span>}
        </div>
        <Overview view={view} w0={w0} W={W} sel={sel} onJump={(t) => showTime(t)} />
        {an && raw ? (
          <Spectrogram
            values={raw}
            nFrames={an.raw.n_frames}
            nBins={an.raw.n_bins}
            freqs={an.raw_axis.freqs}
            times={an.raw.times}
            labels={labels}
            onLabel={(i) => {
              editor.setSelected(tones[i])
              const p = view.plucks.find((p) => Math.abs(p.onset - tones[i].onset) <= 0.1)
              if (p) {
                setSel(p.index)
                rowRefs.current.get(p.index)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
              }
            }}
            onPick={editor.adding ? (t, hz) => editor.add(t, hz) : undefined}
            overlay={addOverlay(editor)}
            overlayError={editor.adding && !!editor.addAct.error}
            marks={inWin.map((p) => ({
              start: p.onset,
              end: p.onset + Math.min(0.4, Math.max(0.15, p.end - p.onset)),
              cls: `st-${p.status}`,
              title: `#${p.index + 1} ${STATUS_TEXT[p.status] ?? p.status}${p.reason ? `: ${p.reason}` : ''}`,
            }))}
            onMark={(i) => select(inWin[i].index, 'spec')}
            highlight={selP ? { start: selP.cut_start, end: selP.cut_stop } : null}
            playhead={playhead}
            onSeek={(t) => play(t)}
            height={260}
          />
        ) : (
          <div className="spec empty" style={{ height: 260 }}>
            {anAct.busy ? 'loading…' : ''}
          </div>
        )}
        <div className="small muted">
          Bars: <span className="label-note-text">note</span>, <span className="label-unsure-text">unsure</span>, dotted grey: not
          taken for a note, <span className="label-hand-text">note by hand</span>,{' '}
          <span className="label-handrest-text">not a note by hand</span>. Marks along the top: plucks, by status (click one).
          Click a bar to correct it; click elsewhere to play from there.
        </div>
        <PluckPanel data={view} editor={editor} seek={(t) => play(t)} window={win} label={view.label} />
      </div>

      <h3>Plucks</h3>
      <div className="pluck-list" role="list">
        {listItems.map((it) =>
          'tone' in it ? (
            <div key={`h${it.tone.onset}-${it.tone.hz}`} role="listitem" className="pluck-row hand-rest">
              <span style={{ width: 13 }} />
              <span className="when small">{it.tone.onset.toFixed(2)} s</span>
              <span className="label-handrest-text small">{fmtHz(it.tone.hz)} · not a note (by hand)</span>
              <ToneActions tone={it.tone} editor={editor} />
            </div>
          ) : (
          <PluckRow
            key={it.p.index}
            p={it.p}
            view={view}
            selected={sel === it.p.index}
            ticked={!unticked.has(key(it.p))}
            busy={editor.act.busy}
            rowRef={(el) => {
              if (el) rowRefs.current.set(it.p.index, el)
              else rowRefs.current.delete(it.p.index)
            }}
            onSelect={() => select(it.p.index, 'list')}
            onTick={(v) =>
              setUnticked((s) => {
                const n = new Set(s)
                if (v) n.delete(key(it.p))
                else n.add(key(it.p))
                return n
              })
            }
            onPlay={() => (it.p.cut_stop > it.p.cut_start ? play(it.p.cut_start, it.p.cut_stop) : play(it.p.onset - 0.3, it.p.end + 0.5))}
            onEdit={(verdict, t) => editor.edit(verdict, t)}
            editor={editor}
            allTones={allTones}
          />
          ),
        )}
        {view.plucks.length === 0 && <div className="muted">The labeller found no plucks in this take.</div>}
      </div>
      {editor.act.error && <div className="error small">{editor.act.error}</div>}

      <h3>Coverage</h3>
      <CoverageTable have={view.coverage} withTake={view.coverage_with_take} />

      <h3>Add to the data</h3>
      <div className="card">
        <div className="row wrap">
          <label className="row grow" style={{ minWidth: 200 }}>
            Notes for the new clips{' '}
            <input className="grow" value={commitNotes} onChange={(e) => setCommitNotes(e.target.value)} placeholder="optional" />
          </label>
          <button className="sel" disabled={commit.busy || chosen.length === 0} onClick={doCommit}>
            {commit.busy ? 'Cutting…' : `Add ${chosen.length} ${chosen.length === 1 ? 'clip' : 'clips'}`}
          </button>
        </div>
        <div className="small muted">
          Each ticked cuttable pluck becomes a {view.label} clip of its own. A clip is kept only if, labelled on its own, it is
          exactly that pluck. The take itself is not changed.
        </div>
        {commit.error && <div className="error">{commit.error}</div>}
        {result && (
          <div>
            <div className="ok">
              Added {result.added.length} {result.added.length === 1 ? 'clip' : 'clips'}
              {result.skipped.length > 0 && `, skipped ${result.skipped.length}`}.
            </div>
            {result.skipped.map((s) => (
              <div key={s.index} className="small warn">
                #{s.index + 1}: {s.reason}
              </div>
            ))}
          </div>
        )}
      </div>
    </>
  )
}

/** The whole take as a thin strip: plucks coloured by status, the window, click to jump. */
function Overview({ view, w0, W, sel, onJump }: { view: Ready; w0: number; W: number; sel: number | null; onJump: (t: number) => void }) {
  const d = Math.max(view.duration, 1e-3)
  return (
    <div
      className="overview"
      title="The whole take: click to jump there"
      onClick={(e) => {
        const r = e.currentTarget.getBoundingClientRect()
        onJump(((e.clientX - r.left) / r.width) * d)
      }}
    >
      {view.plucks.map((p) => (
        <span
          key={p.index}
          className={`ov-pluck st-${p.status}${sel === p.index ? ' sel' : ''}`}
          style={{ left: `${(p.onset / d) * 100}%` }}
        />
      ))}
      <span className="ov-window" style={{ left: `${(w0 / d) * 100}%`, width: `${(Math.min(W, d - w0) / d) * 100}%` }} />
    </div>
  )
}

function PluckRow({
  p,
  view,
  selected,
  ticked,
  busy,
  rowRef,
  onSelect,
  onTick,
  onPlay,
  onEdit,
  editor,
  allTones,
}: {
  p: TakePluck
  view: Ready
  selected: boolean
  ticked: boolean
  busy: boolean
  rowRef: (el: HTMLDivElement | null) => void
  onSelect: () => void
  onTick: (v: boolean) => void
  onPlay: () => void
  onEdit: (verdict: 'note' | 'rest', t: ToneRef) => void
  editor: PluckEditor
  allTones: Tone[]
}) {
  const weak = p.status === 'weak' ? weakTone(view, p) : null
  // the selected pluck lists its tones with their actions here, where the user is
  const rowTones = useMemo(() => {
    if (!selected) return []
    const refs = [...p.notes, ...p.unsure].map((n) => pluckTone(view, p, n.hz))
    const found = refs.map((r) => findTone(allTones, r)).filter((t): t is Tone => t !== null)
    // tones near it set "not a note" by hand, so the correction can be undone from here
    const handRest = allTones.filter((t) => t.state === 'rest' && t.by_hand && Math.abs(t.onset - p.onset) <= 0.1)
    return [...new Set([...found, ...handRest])]
  }, [selected, p, view, allTones])
  return (
    <div ref={rowRef} role="listitem" className={`pluck-row${selected ? ' sel' : ''}`}>
      {p.status === 'cuttable' ? (
        <input type="checkbox" checked={ticked} onChange={(e) => onTick(e.target.checked)} aria-label={`Cut pluck ${p.index + 1} into a clip`} />
      ) : (
        <span style={{ width: 13 }} />
      )}
      <button className="when" onClick={onSelect} aria-pressed={selected} title="Show it on the spectrogram">
        #{p.index + 1} · {p.onset.toFixed(2)} s
      </button>
      <span>
        <span className={p.status === 'weak' ? 'muted' : ''}>
          {p.notes.map((n) => `${n.hz.toFixed(1)}${n.by_hand ? '✎' : ''}`).join(' + ')}
          {p.notes.length > 0 && ' Hz'}
        </span>
        {p.unsure.length > 0 && (
          <span className="label-unsure-text">
            {p.notes.length > 0 && ' '}(unsure {p.unsure.map((n) => n.hz.toFixed(1)).join(', ')} Hz)
          </span>
        )}
        {p.notes.length === 0 && p.unsure.length === 0 && weak && <span className="muted">{weak.hz.toFixed(1)} Hz</span>}
      </span>
      <span className="muted small">{loudness(p, view)}</span>
      <span className={`st-tag st-${p.status}`} title={STATUS_HELP[p.status]}>
        {STATUS_TEXT[p.status] ?? p.status}
      </span>
      <button onClick={onPlay} aria-label={`Play pluck ${p.index + 1}`}>
        ▶
      </button>
      {weak && (
        <button disabled={busy} onClick={() => onEdit('note', weak)}>
          It is a note
        </button>
      )}
      {!selected && p.unsure.map((u, i) => {
        const t = pluckTone(view, p, u.hz)
        return (
          <span key={i} className="row small">
            {u.hz.toFixed(0)} Hz:
            <button disabled={busy} onClick={() => onEdit('note', t)}>
              note
            </button>
            <button disabled={busy} onClick={() => onEdit('rest', t)}>
              not a note
            </button>
          </span>
        )
      })}
      {p.child_id && (
        <Link className="small" to={`/data?rec=${p.child_id}`}>
          clip {p.child_id}
        </Link>
      )}
      {p.reason && p.status !== 'added' && <span className="reason small muted">{p.reason}</span>}
      {selected && rowTones.length > 0 && (
        <div className="row-tones" role="group" aria-label={`Tones of pluck ${p.index + 1}`}>
          {rowTones.map((t, i) => (
            <div key={i} className="row-tone small">
              <span className={t.by_hand ? (t.state === 'rest' ? 'label-handrest-text' : 'label-hand-text') : t.state === 'unsure' ? 'label-unsure-text' : t.state === 'note' ? 'label-note-text' : 'muted'}>
                {fmtHz(t.hz)} · {STATE_LABEL[t.state]}
                {t.by_hand ? ' (by hand)' : ''}
              </span>
              <ToneActions tone={t} editor={editor} />
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
