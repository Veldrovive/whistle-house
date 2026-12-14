import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  api,
  decodeBlock,
  type Analysis,
  type HumPitch,
  type PipelineSpec,
  type PluckNotes,
  type PluckTone,
  type Recording,
} from '../api'
import { useAction } from '../lib/hooks'
import { addOverlay, findTone, listTones, specLabels, usePluckEditor } from '../lib/pluckEditor'
import { PluckPanel } from './PluckLabels'
import { Spectrogram } from './Spectrogram'

/** Run a pipeline over a recording and show every stage's output. */
export function AnalysisView({
  recording,
  pipeline,
}: {
  recording: Recording
  pipeline?: string | PipelineSpec
}) {
  const [res, setRes] = useState<Analysis | null>(null)
  const [source, setSource] = useState<'original' | 'processed'>('original')
  const [processedUrl, setProcessedUrl] = useState<string | null>(null)
  const render = useAction()
  const [playhead, setPlayhead] = useState<number | null>(null)
  const audio = useRef<HTMLAudioElement>(null)
  const { busy, error, run } = useAction()
  const key = typeof pipeline === 'object' ? JSON.stringify(pipeline) : pipeline
  // hum recordings: overlay the offline pYIN pitch labels (what a hum head would train on)
  const [hum, setHum] = useState<HumPitch | null>(null)
  const humAction = useAction()
  useEffect(() => {
    setHum(null)
    if (recording.label !== 'hum') return
    let stale = false
    humAction.run(() => api.humPitch(recording.id)).then((h) => !stale && h && setHum(h))
    return () => {
      stale = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recording.id, recording.label])
  const humTrack = useMemo(
    () => (hum ? hum.f0.map((hz, i) => [i / hum.rate, hz] as [number, number]) : undefined),
    [hum],
  )
  // clips of plucked notes: overlay the offline note labels (what a pluck class would train on)
  const plucked = recording.label === 'kalimba' || recording.label === 'pluck'
  const [pluck, setPluck] = useState<PluckNotes | null>(null)
  const pluckAction = useAction()
  useEffect(() => {
    setPluck(null)
    if (!plucked) return
    let stale = false
    pluckAction.run(() => api.pluckNotes(recording.id)).then((n) => !stale && n && setPluck(n))
    return () => {
      stale = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recording.id, plucked])
  // hand corrections: every change re-renders from the labels the server returns
  const onPluckChanged = useCallback((p: PluckNotes) => setPluck(p), [])
  const editor = usePluckEditor(recording.id, onPluckChanged)
  const pluckTones = useMemo(() => (pluck ? listTones(pluck) : []), [pluck])
  const pluckSel = findTone(pluckTones, editor.selected)
  const pluckLabels = useMemo(() => specLabels(pluckTones, pluckSel), [pluckTones, pluckSel])
  const tone = (n: PluckTone) => `${n.hz.toFixed(1)} Hz at ${n.onset.toFixed(2)} s`
  const pluckHidden = (axis: number[]) =>
    pluckTones.filter((n) => n.state !== 'rest' && (n.hz < axis[0] || n.hz > axis[axis.length - 1])).length

  useEffect(() => {
    setRes(null)
    run(() => api.analyze(recording.id, pipeline)).then((r) => r && setRes(r))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recording.id, key])

  // processed audio is rendered on demand and invalidated when the recording/pipeline changes
  useEffect(() => {
    setSource('original')
    setProcessedUrl(null)
  }, [recording.id, key])
  useEffect(() => {
    if (source !== 'processed' || processedUrl) return
    let stale = false
    render.run(() => api.renderProcessed(recording.id, pipeline)).then((blob) => {
      if (stale) return
      if (blob) setProcessedUrl(URL.createObjectURL(blob))
      else setSource('original')
    })
    return () => {
      stale = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, processedUrl, recording.id, key])
  // free the blob when it is replaced or the view unmounts
  useEffect(
    () => () => {
      if (processedUrl) URL.revokeObjectURL(processedUrl)
    },
    [processedUrl],
  )
  const switchTo = (s: 'original' | 'processed') => {
    // keep the playback position when flipping between the two
    const t = audio.current?.currentTime ?? 0
    const playing = audio.current ? !audio.current.paused : false
    setSource(s)
    requestAnimationFrame(() => {
      if (!audio.current) return
      const restore = () => {
        audio.current!.currentTime = t
        if (playing) audio.current!.play()
      }
      if (audio.current.readyState >= 1) restore()
      else audio.current.addEventListener('loadedmetadata', restore, { once: true })
    })
  }
  const src = source === 'processed' ? processedUrl : api.audioUrl(recording.id)

  const raw = useMemo(() => (res ? decodeBlock(res.raw) : null), [res])
  const filt = useMemo(() => (res ? decodeBlock(res.filtered) : null), [res])
  const seek = (t: number) => {
    if (audio.current) {
      audio.current.currentTime = Math.max(0, t)
      audio.current.play()
    }
  }

  return (
    <div className="analysis">
      <div className="row wrap">
        <audio
          ref={audio}
          controls
          src={src ?? undefined}
          onTimeUpdate={(e) => setPlayhead((e.target as HTMLAudioElement).currentTime)}
        />
        <div
          className="row"
          title="Processed = the recording after the pipeline's transform + filters, turned back into sound: only the transform's frequency range, with whatever the filters removed taken out. Roughly what the detector hears."
        >
          <button className={source === 'original' ? 'sel' : ''} onClick={() => switchTo('original')}>
            Original
          </button>
          <button className={source === 'processed' ? 'sel' : ''} onClick={() => switchTo('processed')}>
            {render.busy ? 'Rendering…' : 'Processed'}
          </button>
        </div>
        {render.error && <span className="error small">{render.error}</span>}
      </div>
      {recording.label === 'hum' && (
        <div className="small" title="Offline pYIN pitch labels (dashed green on the transform spectrogram). Harmonic levels are relative to the strongest harmonic in each frame.">
          <b>Hum pitch (pYIN)</b>{' '}
          {humAction.busy && <span className="muted">labelling…</span>}
          {humAction.error && <span className="error">{humAction.error}</span>}
          {hum && (
            <span className="muted">
              {(hum.voiced_fraction * 100).toFixed(0)}% voiced
              {hum.f0_median !== undefined &&
                ` · ${hum.f0_p5!.toFixed(0)}–${hum.f0_p95!.toFixed(0)} Hz (median ${hum.f0_median.toFixed(0)})`}
              {' · harmonics h1…: '}
              {hum.harmonics_db.map((d) => (d === null ? '·' : d.toFixed(0))).join(' ')} dB
              {hum.f0_p5 !== undefined && res && hum.f0_p5 < res.raw_axis.freqs[0] &&
                ` · fundamental is below this transform's ${res.raw_axis.freqs[0].toFixed(0)} Hz floor`}
            </span>
          )}
        </div>
      )}
      {plucked && (
        <div
          className="small"
          title="Offline note labels: steady tones that start abruptly and die away. Nothing about the instrument's tuning is used. Solid green bars on the transform spectrogram are notes; dashed orange ones are unsure (a softer second note of a chord, or another tine ringing along with the pluck); faint dotted grey ones were not taken for a note. Cyan = made a note by hand, red dashed = made 'not a note' by hand. Click a bar to correct it."
        >
          <b>Plucked notes (auto-label)</b>{' '}
          {pluckAction.busy && (
            <span className="muted">labelling… (the first time, every clip with this label: a minute or two)</span>
          )}
          {pluckAction.error && <span className="error">{pluckAction.error}</span>}
          {pluck && (
            <>
              <span className="label-note-text">
                {pluck.notes.length} {pluck.notes.length === 1 ? 'note' : 'notes'}
                {pluck.notes.length > 0 && ': '}
                {pluck.notes.map(tone).join(' · ')}
              </span>
              {pluck.unsure.length > 0 && (
                <span className="label-unsure-text">
                  {' · '}
                  {pluck.unsure.length} unsure:{' '}
                  {pluck.unsure.map((n) => `${tone(n)} (${n.rel.toFixed(0)} dB)`).join(' · ')}
                </span>
              )}
              {res && pluckHidden(res.raw_axis.freqs) > 0 && (
                <span className="muted">
                  {' · '}
                  {pluckHidden(res.raw_axis.freqs)} outside this transform's{' '}
                  {res.raw_axis.freqs[0].toFixed(0)}–{res.raw_axis.freqs[res.raw_axis.freqs.length - 1].toFixed(0)} Hz, not drawn
                </span>
              )}
              <div
                className="muted"
                title="A tone that only rings along with a pluck dies faster than a plucked note of its pitch. With enough notes of one label, how fast its plucked notes die (against pitch) settles most unsure tones. It is a property of this one instrument, and the limits were set on one kalimba."
              >
                {pluck.decay
                  ? `decay cue on: plucked '${recording.label}' notes die at ${pluck.decay.c.toPrecision(2)} × Hz^${pluck.decay.a.toFixed(2)} dB/s (from ${pluck.decay_notes} notes)`
                  : `loudness only: the decay cue needs ${pluck.decay_min_notes} notes over an octave with the label '${recording.label}' (${pluck.decay_notes} so far)`}
              </div>
              <PluckPanel data={pluck} editor={editor} seek={seek} label={recording.label} />
            </>
          )}
        </div>
      )}
      {busy && <div className="muted">analysing…</div>}
      {error && <div className="error">{error}</div>}
      {res && raw && filt && (
        <>
          <h4>
            Transform <span className="muted small">{res.pipeline.transform.name}</span>
          </h4>
          <Spectrogram
            values={raw}
            nFrames={res.raw.n_frames}
            nBins={res.raw.n_bins}
            freqs={res.raw_axis.freqs}
            times={res.raw.times}
            segments={recording.segments}
            pitch={humTrack}
            labels={pluck ? pluckLabels : undefined}
            onLabel={pluck ? (i) => editor.setSelected(pluckTones[i]) : undefined}
            onPick={editor.adding ? (t, hz) => editor.add(t, hz) : undefined}
            overlay={addOverlay(editor)}
            overlayError={editor.adding && !!editor.addAct.error}
            playhead={playhead}
            onSeek={seek}
          />
          <h4>
            Filtered + detections{' '}
            <span className="muted small">
              {res.pipeline.filters.map((f) => f.name).join(' → ') || 'no filters'} ·{' '}
              {res.pipeline.detector.name} · {res.events.length} events
              {res.onsets && Object.keys(res.onsets).length > 0 && (
                <span title="The model's onset output: where it takes a note of each kind to start, at which pitch. Drawn as short vertical ticks in a pale shade of the kind's colour, brighter the surer it is. For plucked notes the detector starts a note there; for whistles and hums it is only shown.">
                  {' · onset output: '}
                  {Object.entries(res.onsets).map(([kind, marks], i) => (
                    <span key={kind} className={`kind-${kind}-text`}>
                      {i > 0 && ', '}
                      {kind} {marks.length}
                    </span>
                  ))}
                </span>
              )}
            </span>
          </h4>
          <Spectrogram
            values={filt}
            nFrames={res.filtered.n_frames}
            nBins={res.filtered.n_bins}
            freqs={res.axis.freqs}
            times={res.filtered.times}
            events={res.events}
            notes={res.matches.flatMap((m) => m.meta?.notes ?? [])}
            scores={res.scores}
            kindScores={res.kind_scores}
            onsets={res.onsets}
            playhead={playhead}
            onSeek={seek}
          />
          <div className="row wrap">
            <div>
              <h4>Tune matches ({res.pipeline.recognizer.name})</h4>
              {res.matches.length === 0 && <div className="muted">none</div>}
              {res.matches.map((m, i) => (
                <div key={i} className="match">
                  <b>{m.tune_name}</b> at {m.time.toFixed(2)}s · score {m.score.toFixed(2)}
                  {m.kind && m.kind !== 'whistle' ? ` · ${m.kind}` : ''}
                  {m.meta?.tempo_bpm !== undefined && m.meta.key !== undefined && (
                    <div className="small muted" title="The green bars on the spectrogram are the written notes where they were found">
                      {m.meta.tempo_bpm.toFixed(0)} bpm · {m.meta.key >= 0 ? '+' : ''}
                      {m.meta.key.toFixed(1)} semitones from written
                      {m.meta.slurred ? ` · ${m.meta.slurred} repeated notes run together` : ''}
                    </div>
                  )}
                </div>
              ))}
            </div>
            <div className="grow">
              <h4>Events</h4>
              <table className="small">
                <thead>
                  <tr>
                    <th>kind</th>
                    <th>start</th>
                    <th>dur</th>
                    <th>median Hz</th>
                    <th>conf</th>
                  </tr>
                </thead>
                <tbody>
                  {res.events.map((e, i) => {
                    const hz = e.contour.map((c) => c[1]).sort((a, b) => a - b)
                    return (
                      <tr key={i} onClick={() => seek(e.start - 0.2)} className="clickable">
                        <td className={`kind-${e.kind ?? 'whistle'}-text`}>{e.kind ?? 'whistle'}</td>
                        <td>{e.start.toFixed(2)}</td>
                        <td>{(e.end - e.start).toFixed(2)}</td>
                        <td>{hz[Math.floor(hz.length / 2)].toFixed(0)}</td>
                        <td>{e.confidence.toFixed(2)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
