import { useEffect, useState } from 'react'
import { api, modelReportUrl, type ModelStatus } from '../api'
import { useAction, useLoad } from '../lib/hooks'

const METRICS = ['loss', 'f1', 'precision', 'recall', 'false_positive_rate', 'pitch_acc_1st']
// Shown only when the run has them (training that uses mic whistle clips).
const PROBE_METRICS = [
  'mic_train_f1',
  'mic_val_f1',
  'overfit_gap',
  // per class, for models that detect more than whistles (f1 etc. are then the mean)
  'whistle_f1',
  'hum_f1',
  'whistle_false_positive_rate',
  'hum_false_positive_rate',
  'hum_pitch_acc_1st',
  // share of detected frames whose pitch is the 2nd-4th harmonic of the labelled note
  'overtone_rate',
  'whistle_overtone_rate',
]
const CURVES = [
  { key: 'f1', label: 'val F1 (generalisation; picks the checkpoint)', color: '#4ea1ff' },
  { key: 'whistle_f1', label: 'val F1, whistles', color: '#9fd0ff' },
  { key: 'hum_f1', label: 'val F1, hums', color: '#35e0d0' },
  { key: 'mic_train_f1', label: 'F1 on the mic clips being trained on', color: '#ff9f43' },
  { key: 'mic_val_f1', label: 'F1 on held-out mic clips', color: '#3ddc97' },
]

type History = Record<string, number | null>[]

/** ONNX export of a checkpoint (ml/export.py): the file the learned detector's `onnx` backend
 * runs, about twice as fast on the Pi as PyTorch and usable there without torch. */
function OnnxControls({ m, onChange }: { m: ModelStatus; onChange: () => void }) {
  const act = useAction()
  const o = m.onnx
  const when = o?.exported ? new Date(o.exported * 1000).toLocaleString() : ''
  return (
    <>
      {o?.exists && (
        <span
          className={o.stale ? 'error small' : 'muted small'}
          title={
            o.stale
              ? `${m.name}.onnx (${when}) is older than the checkpoint: export it again`
              : `${m.name}.onnx, exported ${when}. Use it with backend "onnx" on the learned detector`
          }
        >
          {o.stale ? 'ONNX out of date' : 'ONNX ✓'}
        </span>
      )}
      <button
        disabled={act.busy}
        title={`Write ${m.name}.onnx next to the checkpoint and check it against PyTorch. Copy it to the Pi and set the learned detector's backend to "onnx"`}
        onClick={() => act.run(() => api.exportModelOnnx(m.name)).then(onChange)}
      >
        {act.busy ? 'Exporting…' : o?.exists ? 'Re-export ONNX' : 'Export ONNX'}
      </button>
      {act.error && <span className="error small">{act.error}</span>}
    </>
  )
}

/** Layer-by-layer report of a whistle + hum checkpoint on every recording (ml/inspect.py):
 * build it (about a minute for ~40 clips), then open it in a new tab. */
function ReportControls({ m, onChange }: { m: ModelStatus; onChange: () => void }) {
  const act = useAction()
  const r = m.report
  if (r?.running) return <span className="muted small">building report…</span>
  return (
    <>
      {r?.exists && (
        <a
          className="small"
          href={modelReportUrl(m.name)}
          target="_blank"
          rel="noreferrer"
          title={r.built ? `built ${new Date(r.built * 1000).toLocaleString()}` : undefined}
        >
          Report
        </a>
      )}
      <button
        disabled={act.busy}
        title="Run this checkpoint over every recording and show what each layer does (harmonic stack, blocks, heads, decision space)"
        onClick={() => act.run(() => api.buildModelReport(m.name)).then(onChange)}
      >
        {r?.exists ? 'Rebuild report' : 'Build report'}
      </button>
      {act.error && <span className="error small">{act.error}</span>}
    </>
  )
}

/** F1 per validation: val flat or falling while mic-train keeps rising = overfitting. */
function ValidationCurves({ history, bestEpoch }: { history: History; bestEpoch?: number | null }) {
  const curves = CURVES.filter((c) => history.some((h) => typeof h[c.key] === 'number'))
  if (history.length < 2 || curves.length === 0) return null
  const W = 520
  const H = 120
  const P = 6
  const epochs = history.map((h) => h.epoch ?? 0)
  const e0 = Math.min(...epochs)
  const e1 = Math.max(...epochs)
  const vals = history.flatMap((h) => curves.map((c) => h[c.key]).filter((v): v is number => typeof v === 'number'))
  const lo = Math.min(...vals)
  const hi = Math.max(...vals)
  const x = (e: number) => P + ((e - e0) / Math.max(1, e1 - e0)) * (W - 2 * P)
  const y = (v: number) => H - P - ((v - lo) / Math.max(1e-6, hi - lo)) * (H - 2 * P)
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', maxWidth: W, height: 'auto' }} role="img" aria-label="Validation F1 per epoch">
        {typeof bestEpoch === 'number' && (
          <line x1={x(bestEpoch)} x2={x(bestEpoch)} y1={0} y2={H} stroke="currentColor" strokeOpacity={0.35} strokeDasharray="3 3" />
        )}
        {curves.map((c) => (
          <polyline
            key={c.key}
            fill="none"
            stroke={c.color}
            strokeWidth={1.5}
            points={history
              .filter((h) => typeof h[c.key] === 'number')
              .map((h) => `${x(h.epoch ?? 0).toFixed(1)},${y(h[c.key] as number).toFixed(1)}`)
              .join(' ')}
          />
        ))}
      </svg>
      <div className="muted small">
        {curves.map((c) => (
          <span key={c.key} style={{ marginRight: 12 }}>
            <span style={{ color: c.color }}>━</span> {c.label}
          </span>
        ))}
        <span>
          ┊ best epoch · F1 range {lo.toFixed(3)}–{hi.toFixed(3)}
        </span>
      </div>
    </div>
  )
}

export function Models() {
  const models = useLoad(() => api.models(), [])
  const pipelines = useLoad(() => api.pipelines(), [])
  const datasets = useLoad(() => api.datasets(), [])
  const [form, setForm] = useState({
    name: 'whistlenet',
    pipeline: '',
    epochs: 20,
    steps_per_epoch: 100,
    batch_size: 16,
    mix: 'mic',
    augment: 'v1',
    keep: 'best',
    speech_head: false,
    pluck: false,
    pluck_synth: 'v2',
    onsets: false,
    external: [] as string[],
    init_from: '',
    workers: 2,
    val_examples: 64,
    patience: 0,
    arch: 'small',
    activation: 'gelu',
    width: 0,
    quant: '',
    wandb_project: '',
  })
  const prepared = datasets.data?.datasets.filter((d) => d.prepared) ?? []
  const [logFor, setLogFor] = useState<string | null>(null)
  const [log, setLog] = useState('')
  const act = useAction()

  const anyRunning = models.data?.some((m) => m.running || m.report?.running)
  const reloadModels = models.reload
  useEffect(() => {
    if (!anyRunning && !logFor) return
    const h = setInterval(() => {
      reloadModels()
      if (logFor) api.modelLog(logFor).then((r) => setLog(r.log))
    }, 3000)
    return () => clearInterval(h)
  }, [anyRunning, logFor, reloadModels])

  return (
    <div className="page">
      <div className="card">
        <p className="muted small">
          The learned detector (<code>learned</code> stage) is trained on recordings with noise/speech mixed in.
          The <code>harmonic</code> model also detects hums (train it on a pipeline with the <code>stft_log</code>{' '}
          transform; <code>hum</code> recordings become positives, labelled by pYIN).
          Training is meant for a workstation/GPU: clone the repo, copy <code>data/</code>, set{' '}
          <code>WHISTLE_HOUSE_EXTERNAL</code> in <code>.env</code>, run{' '}
          <code>uv run whistle-house warmstart</code> (fetch datasets → pretrain → fine-tune on mic data), then copy{' '}
          <code>data/models/whistlenet.pt</code> + <code>.json</code> back. Starting it here runs it on this machine.
        </p>
        <div className="row wrap">
          <label>
            name <input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />
          </label>
          <label>
            front-end from{' '}
            <select value={form.pipeline} onChange={(e) => setForm({ ...form, pipeline: e.target.value })}>
              <option value="">(active pipeline)</option>
              {pipelines.data?.pipelines.map((p) => (
                <option key={p.name}>{p.name}</option>
              ))}
            </select>
          </label>
          {(['epochs', 'steps_per_epoch', 'batch_size', 'val_examples', 'patience'] as const).map((k) => (
            <label
              key={k}
              title={
                k === 'patience'
                  ? 'Stop after this many validations (epochs) without a better val F1. 0 = never. Use short epochs when fine-tuning on few mic clips.'
                  : k === 'val_examples'
                    ? 'Size of the fixed validation set. Bigger = less noisy.'
                    : undefined
              }
            >
              {k}{' '}
              <input type="number" style={{ width: 70 }} value={form[k]} onChange={(e) => setForm({ ...form, [k]: +e.target.value })} />
            </label>
          ))}
          <label title={JSON.stringify(datasets.data?.mixes[form.mix] ?? {})}>
            data mix{' '}
            <select value={form.mix} onChange={(e) => setForm({ ...form, mix: e.target.value })}>
              {Object.keys(datasets.data?.mixes ?? { mic: {} }).map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
          <label title="How every training example is put through a microphone and a room. v1: the first recipe (reverb on the whistle / hum only, mild EQ). channel: v1 plus a random frequency response per source. room: random frequency response and the same reverb on speech and other interferers too, noise under speech, and one loudness range for every example. Use room for a model that must reject speech on a microphone it was not trained on: with v1 the model told hums from speech by how much energy sits above the fundamental, which another microphone shifts by 15 dB or more. room-mic: room, with this microphone's own speech / noise clips drawn three times as often; for the fine-tune. room-gate / room-mic-gate: the same with a steady room background (mains hum, fan) under the examples and half of them passed through a noise gate, for a model whose pipeline has a spectral_gate or adaptive_gate (train on the pipeline without the gate).">
            augment{' '}
            <select value={form.augment} onChange={(e) => setForm({ ...form, augment: e.target.value })}>
              {Object.keys(datasets.data?.augments ?? { v1: {} }).map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
          <label title="Which epoch becomes the model. best: the one with the highest validation F1. last: where training ended. Validation is mostly external data, so when fine-tuning on mic clips 'best' is often the starting checkpoint; use last with patience 0 and a short schedule (e.g. 20 epochs of 100 steps), then judge the model on recordings.">
            keep{' '}
            <select value={form.keep} onChange={(e) => setForm({ ...form, keep: e.target.value })}>
              <option>best</option>
              <option>last</option>
            </select>
          </label>
          <label title="Also train a speech output: one more head on the model that says, per frame, whether someone is talking (no pitch). The learned detector can then hold hums back while and shortly after speech is heard (its speech_hold_s setting), so a word that ends like a hum is not a note. When fine-tuning, the head is added to a checkpoint that has none.">
            <input
              type="checkbox"
              checked={form.speech_head}
              onChange={(e) => setForm({ ...form, speech_head: e.target.checked })}
            />{' '}
            speech head
          </label>
          <label title="Also detect plucked or struck notes that ring (a kalimba, pizzicato): a third kind, 'pluck', whose notes can sound several at once (chords) and which gets an onset output, so that a note plucked again while it rings is two notes. Trained on the single-note 'kalimba' / 'pluck' recordings and on synthetic notes of invented instruments. Needs a harmonic model on a log-frequency pipeline (stft_log). When fine-tuning, the class is added to a checkpoint that lacks it.">
            <input
              type="checkbox"
              checked={form.pluck}
              onChange={(e) => setForm({ ...form, pluck: e.target.checked })}
            />{' '}
            plucked notes
          </label>
          <label title="How the synthetic plucked notes are made: only used for a model that detects plucked notes ('plucked notes' ticked, or fine-tuning a model that has them). v2 (since 2026-12-14): each training example invents an instrument and a way of playing it, with partials that take 2-40 ms to swell, a click at the pluck that is louder, longer and brighter than before and that hardly gets quieter when a note is plucked softly, a tine overtone that can be as loud as the note and that dies by its own pitch, a few weak partials above it, and tones of other tines ringing along that can last as long as a note. These were measured on real kalimba notes, and made wider so the model learns kalimbas it has never heard. v1: the synthetic notes of 2026-12-04, to repeat an older run.">
            synthetic plucks{' '}
            <select
              value={form.pluck_synth}
              disabled={!form.pluck && !form.init_from}
              onChange={(e) => setForm({ ...form, pluck_synth: e.target.value })}
            >
              <option>v2</option>
              <option>v1</option>
            </select>
          </label>
          <label title="Give every kind an onset output: a map over the frequency bins that says where a note starts and at which pitch. Plucked notes always have one (the detector starts a note there and tells a note plucked again from one that rings on). For whistles and hums the detector does not use it yet; the spectrograms on the Live and Data pages draw it as short ticks. When fine-tuning, the outputs are added to a checkpoint that lacks them.">
            <input
              type="checkbox"
              checked={form.onsets}
              onChange={(e) => setForm({ ...form, onsets: e.target.checked })}
            />{' '}
            onset outputs
          </label>
          <label title="small: the ~7k-parameter causal whistle model for the Pi. large: a ~190k-parameter whistle reference model with lookahead, to see how well detection can be done. harmonic: whistles + hums (~31k parameters); needs a pipeline with a log-frequency transform (stft_log) and no noise_floor filter, which swallows held hums. harmonic_deep: the same with twice the blocks (~60k parameters, 1.45 s of context instead of 0.73 s), about twice the cost. harmonic_long: 12 blocks (~75k parameters) with 2.9 s of context and 0.37 s of lookahead instead of 0.14 s, so its events arrive later (set the recognizer's settle_s to 0.5); trains on 4.5 s windows, so it needs more memory per batch. Ignored when fine-tuning (the checkpoint's architecture is kept).">
            model{' '}
            <select value={form.arch} onChange={(e) => setForm({ ...form, arch: e.target.value })} disabled={!!form.init_from}>
              <option>small</option>
              <option>large</option>
              <option>harmonic</option>
              <option>harmonic_deep</option>
              <option>harmonic_long</option>
            </select>
          </label>
          <label title="Non-linearity of the model's blocks. gelu: every model so far. relu / hardswish: for a fixed-point port to a microcontroller, whose int8 runtimes have no GELU (relu is free there, hardswish a table lookup). Ignored when fine-tuning (the checkpoint's is kept).">
            activation{' '}
            <select value={form.activation} onChange={(e) => setForm({ ...form, activation: e.target.value })} disabled={!!form.init_from}>
              <option>gelu</option>
              <option>relu</option>
              <option>hardswish</option>
            </select>
          </label>
          <label title="Channels per block instead of the model's own (0 = its own: 24 for the harmonic models). Convolution cost goes with the square: 16 channels cost 44% of 24. Ignored when fine-tuning.">
            width{' '}
            <input
              type="number"
              min={0}
              style={{ width: 50 }}
              value={form.width}
              disabled={!!form.init_from}
              onChange={(e) => setForm({ ...form, width: +e.target.value })}
            />
          </label>
          <label title="int8: train the 'fine-tune from' checkpoint as a fixed-point simulation of an int8 microcontroller runtime (quantisation-aware training: every tensor and weight rounded as ESP-DL does on an ESP32-P4). The first validation (epoch 0) is the checkpoint quantised as it is; 0 epochs does only that. The result runs in the learned detector like any model (torch backend), so it can be tried on recordings before any firmware exists. Needs a checkpoint to start from.">
            fixed point{' '}
            <select value={form.quant} onChange={(e) => setForm({ ...form, quant: e.target.value })} disabled={!form.init_from}>
              <option value="">off (float)</option>
              <option>int8</option>
            </select>
          </label>
          <label title="Also log metrics to this Weights & Biases project (needs `uv sync --extra wandb` and `wandb login` on the machine running the server). Empty = off.">
            wandb project{' '}
            <input
              style={{ width: 110 }}
              value={form.wandb_project}
              placeholder="off"
              onChange={(e) => setForm({ ...form, wandb_project: e.target.value })}
            />
          </label>
          <label>
            fine-tune from{' '}
            <select value={form.init_from} onChange={(e) => setForm({ ...form, init_from: e.target.value })}>
              <option value="">(train from scratch)</option>
              {models.data
                ?.filter((x) => x.has_checkpoint)
                .map((x) => (
                  <option key={x.name}>{x.name}</option>
                ))}
            </select>
          </label>
          {prepared.map((d) => (
            <label key={d.name}>
              <input
                type="checkbox"
                checked={form.external.includes(d.name)}
                onChange={(e) =>
                  setForm({
                    ...form,
                    external: e.target.checked ? [...form.external, d.name] : form.external.filter((x) => x !== d.name),
                  })
                }
              />{' '}
              {d.name}
            </label>
          ))}
          <button
            disabled={act.busy}
            onClick={() =>
              act
                .run(() =>
                  api.train({
                    ...form,
                    pipeline: form.pipeline || undefined,
                    init_from: form.init_from || undefined,
                    wandb_project: form.wandb_project || undefined,
                    aux: form.speech_head ? ['speech'] : [],
                    add_classes: form.pluck ? ['pluck'] : [],
                    onsets: form.onsets ? ['all'] : [],
                    quant: form.init_from ? form.quant : '',
                  }),
                )
                .then(models.reload)
            }
          >
            Train here
          </button>
        </div>
        {act.error && <div className="error">{act.error}</div>}
      </div>

      <div className="card">
        <div className="row wrap">
          <b>External datasets</b>
          <span className="muted small">
            {datasets.data?.root
              ? `WHISTLE_HOUSE_EXTERNAL = ${datasets.data.root}`
              : 'WHISTLE_HOUSE_EXTERNAL not set on this machine (expected on the Pi). Fetch on the training machine: whistle-house datasets fetch all'}
          </span>
        </div>
        <table className="small">
          <thead>
            <tr>
              <th>dataset</th>
              <th>status</th>
              <th>contents</th>
              <th>size</th>
              <th>licence</th>
            </tr>
          </thead>
          <tbody>
            {datasets.data?.datasets.map((d) => (
              <tr key={d.name} title={d.description}>
                <td>
                  <a href={d.homepage} target="_blank" rel="noreferrer">
                    {d.name}
                  </a>
                </td>
                <td>{d.prepared ? 'prepared' : d.downloaded ? 'downloaded' : '—'}</td>
                <td>
                  {d.stats
                    ? Object.entries(d.stats)
                        .map(([k, v]) => `${k}: ${v.clips} / ${v.hours}h`)
                        .join(', ')
                    : d.description}
                </td>
                <td>{d.download_size}</td>
                <td>{d.license}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {models.data?.length === 0 && <div className="muted">No models trained yet.</div>}
      {models.data?.map((m) => (
        <div key={m.name} className="card">
          <div className="row wrap">
            <b>{m.name}</b>
            <span className={`tag state-${m.state}`}>{m.running ? 'running' : m.state}</span>
            <span className="muted small">
              pipeline {m.pipeline} · {m.classes ? `detects ${m.classes.join(' + ')} · ` : ''}
              {m.classes?.includes('pluck') ? `synthetic plucks ${m.config.pluck_synth ?? 'v1'} · ` : ''}
              {m.device ?? ''} · {m.params ? `${m.params} params` : ''} ·{' '}
              {m.has_checkpoint ? `checkpoint ${m.name}.pt` : 'no checkpoint'}
            </span>
            {m.running && <button onClick={() => act.run(() => api.stopTraining(m.name)).then(models.reload)}>Stop</button>}
            {m.can_resume && (
              <button
                title={`Continue from the last finished epoch (${m.history.at(-1)?.epoch ?? 0}) with the same settings`}
                onClick={() => act.run(() => api.resumeTraining(m.name)).then(models.reload)}
              >
                Resume
              </button>
            )}
            {m.resumed?.length ? <span className="muted small">resumed {m.resumed.length}×</span> : null}
            {m.wandb && (
              <a className="small" href={m.wandb.url} target="_blank" rel="noreferrer">
                wandb
              </a>
            )}
            <button
              onClick={() => {
                setLogFor(logFor === m.name ? null : m.name)
                api.modelLog(m.name).then((r) => setLog(r.log))
              }}
            >
              {logFor === m.name ? 'Hide log' : 'Log'}
            </button>
            {m.has_checkpoint && !m.running && <OnnxControls m={m} onChange={models.reload} />}
            {m.has_checkpoint && m.classes?.includes('hum') && <ReportControls m={m} onChange={models.reload} />}
          </div>
          {m.report?.failed && (
            <details className="error small">
              <summary>Report build failed</summary>
              <pre style={{ whiteSpace: 'pre-wrap' }}>{m.report.log}</pre>
            </details>
          )}
          {m.error && <div className="error">{m.error}</div>}
          {m.data && (
            <div className="muted small">
              {m.init_from && <>fine-tuned from {m.init_from} · </>}
              {Object.entries(m.data)
                .map(([split, counts]) => `${split}: ${Object.entries(counts).map(([k, v]) => `${k}=${v}`).join(', ')}`)
                .join(' · ')}
            </div>
          )}
          {m.history.length > 0 &&
            (() => {
              const cols = [...METRICS, ...PROBE_METRICS.filter((k) => m.history.some((h) => typeof h[k] === 'number'))]
              const last = m.history[m.history.length - 1].epoch ?? 0
              const bestEpoch = m.best?.epoch
              // Always show the best row and (for fine-tunes) the epoch-0 baseline, then the latest.
              const rows = m.history.filter(
                (h, i) => i >= m.history.length - 10 || h.epoch === bestEpoch || h.epoch === 0,
              )
              return (
                <>
                  <div className="muted small">
                    {typeof bestEpoch === 'number' && (
                      <>
                        best val F1 {m.best?.f1?.toFixed(3)} at epoch {bestEpoch}
                        {bestEpoch === 0 ? ' (the starting checkpoint: fine-tuning has not improved on it)' : ''} ·{' '}
                        {last - bestEpoch} validation(s) since
                      </>
                    )}
                    {m.stopped_early ? ` · stopped early at epoch ${m.stopped_early} (patience)` : ''}
                  </div>
                  <ValidationCurves history={m.history} bestEpoch={bestEpoch} />
                  <table className="small">
                    <thead>
                      <tr>
                        <th>epoch</th>
                        {cols.map((k) => (
                          <th key={k}>{k}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((h) => (
                        <tr key={h.epoch} className={bestEpoch === h.epoch ? 'sel' : ''}>
                          <td>{h.epoch === 0 ? '0 (init)' : h.epoch}</td>
                          {cols.map((k) => (
                            <td key={k}>{h[k]?.toFixed(3)}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )
            })()}
          {logFor === m.name && <pre className="log">{log}</pre>}
        </div>
      ))}
    </div>
  )
}
