import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api, isTake, type Recording } from '../api'
import { AnalysisView } from '../components/AnalysisView'
import { MakeProfileForm, NoiseProfileManager } from '../components/NoiseProfiles'
import { LABELS } from '../lib/labels'
import { fmtDate, fmtS, useAction, useLoad } from '../lib/hooks'

export function Data() {
  const [label, setLabel] = useState('')
  const [selected, setSelectedState] = useState<Recording | null>(null)
  // the open recording is in the URL (?rec=<id>), so the Takes page can link to a clip
  const [params, setParams] = useSearchParams()
  const recParam = params.get('rec')
  const setSelected = (r: Recording | null) => {
    setSelectedState(r)
    if ((r?.id ?? null) !== recParam) setParams(r ? { rec: r.id } : {}, { replace: true })
  }
  useEffect(() => {
    if (!recParam || selected?.id === recParam) return
    api
      .recording(recParam)
      .then(setSelectedState)
      .catch(() => setSelectedState(null))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recParam])
  const [pipeline, setPipeline] = useState<string>('')
  const recs = useLoad(() => api.recordings({ label }), [label])
  const stats = useLoad(() => api.recordingStats(), [])
  const tunes = useLoad(() => api.tunes(), [])
  const pipelines = useLoad(() => api.pipelines(), [])
  const profiles = useLoad(() => api.noiseProfiles(), [])
  const silence = useLoad(() => api.recordings({ label: 'silence' }), [])
  const noise = {
    profiles: profiles.data ?? [],
    pipelines: pipelines.data?.pipelines ?? [],
    active: pipelines.data?.active ?? null,
    onChange: () => {
      profiles.reload()
      pipelines.reload()
    },
  }
  const act = useAction()
  const [upLabel, setUpLabel] = useState('whistle')

  const reload = () => {
    recs.reload()
    silence.reload()
    stats.reload()
  }
  const update = async (patch: Partial<Recording>) => {
    if (!selected) return
    const r = await act.run(() => api.updateRecording(selected.id, patch))
    if (r) {
      setSelected(r)
      reload()
    }
  }
  const tuneName = (id: string | null) => tunes.data?.find((t) => t.id === id)?.name ?? id

  return (
    <div className="page">
      <div className="row wrap stats">
        {LABELS.map((l) => {
          const s = stats.data?.[l]
          return (
            <button key={l} className={`stat ${label === l ? 'sel' : ''}`} onClick={() => setLabel(label === l ? '' : l)}>
              <b>{l}</b>
              <span>
                {s?.count ?? 0} clips · {fmtS(s?.seconds ?? 0)}
              </span>
            </button>
          )
        })}
      </div>
      <div className="row wrap toolbar">
        <span className="muted">Upload (wav/flac/ogg) as</span>
        <select value={upLabel} onChange={(e) => setUpLabel(e.target.value)}>
          {LABELS.map((l) => (
            <option key={l}>{l}</option>
          ))}
        </select>
        <input
          type="file"
          accept="audio/*"
          multiple
          onChange={async (e) => {
            for (const f of Array.from(e.target.files ?? [])) await act.run(() => api.uploadRecording(f, upLabel))
            e.target.value = ''
            reload()
          }}
        />
        {act.error && <span className="error">{act.error}</span>}
      </div>

      <NoiseProfileManager {...noise} silence={silence.data ?? []} />

      <div className="split">
        <div className="list">
          <table>
            <thead>
              <tr>
                <th>created</th>
                <th>label</th>
                <th>tune</th>
                <th>len</th>
                <th>split</th>
                <th>src</th>
              </tr>
            </thead>
            <tbody>
              {recs.data?.map((r) => (
                <tr key={r.id} className={`clickable ${selected?.id === r.id ? 'sel' : ''}`} onClick={() => setSelected(r)}>
                  <td>{fmtDate(r.created)}</td>
                  <td>
                    <span className={`tag tag-${r.label}`}>{r.label}</span>
                    {isTake(r) && <span className="tag" title="A take: many plucks, cut into clips on the Takes page"> take</span>}
                    {r.parent_id && <span className="muted small" title={`cut from take ${r.parent_id}`}> ✂</span>}
                  </td>
                  <td>{tuneName(r.tune_id)}</td>
                  <td>{fmtS(r.duration)}</td>
                  <td>{r.split}</td>
                  <td>{r.source}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {recs.data?.length === 0 && <div className="muted">No recordings yet — use the Live page to collect some.</div>}
        </div>

        {selected && (
          <div className="detail card">
            <div className="row wrap">
              <b className="mono">{selected.id}</b>
              <label>
                label{' '}
                <select value={selected.label} onChange={(e) => update({ label: e.target.value })}>
                  {LABELS.map((l) => (
                    <option key={l}>{l}</option>
                  ))}
                </select>
              </label>
              <label>
                tune{' '}
                <select value={selected.tune_id ?? ''} onChange={(e) => update({ tune_id: e.target.value || null })}>
                  <option value="">—</option>
                  {tunes.data?.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.name}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                split{' '}
                <select value={selected.split ?? ''} onChange={(e) => update({ split: e.target.value as Recording['split'] })}>
                  <option>train</option>
                  <option>val</option>
                  <option>test</option>
                </select>
              </label>
              <button
                className="danger"
                onClick={async () => {
                  if (!confirm('Delete this recording?')) return
                  await act.run(() => api.deleteRecording(selected.id))
                  setSelected(null)
                  reload()
                }}
              >
                Delete
              </button>
            </div>
            <label className="row">
              notes{' '}
              <input
                className="grow"
                defaultValue={selected.notes}
                key={selected.id}
                onBlur={(e) => e.target.value !== selected.notes && update({ notes: e.target.value })}
              />
            </label>
            {selected.label === 'silence' && <MakeProfileForm key={selected.id} {...noise} recording={selected} />}
            {selected.parent_id && (
              <div className="small">
                Cut from take <Link to={`/takes/${selected.parent_id}`}>{selected.parent_id}</Link>
                {selected.parent_offset != null && ` at ${selected.parent_offset.toFixed(2)} s`}.
              </div>
            )}
            <label>
              Analyse with{' '}
              <select value={pipeline} onChange={(e) => setPipeline(e.target.value)}>
                <option value="">(active pipeline)</option>
                {pipelines.data?.pipelines.map((p) => (
                  <option key={p.name}>{p.name}</option>
                ))}
              </select>
            </label>
            {isTake(selected) ? (
              <div className="card">
                <div>
                  This is a <b>take</b> ({fmtS(selected.duration)} of plucks). Its notes, corrections and the clips cut from it
                  are on the Takes page.
                </div>
                <div>
                  <Link to={`/takes/${selected.id}`}>Review this take →</Link>
                </div>
              </div>
            ) : (
              <AnalysisView recording={selected} pipeline={pipeline || undefined} />
            )}
          </div>
        )}
      </div>
    </div>
  )
}
