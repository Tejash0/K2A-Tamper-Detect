import { useState } from 'react'
import { getJSON, short, fmtMs, fmtS } from '../api'

const VERDICT = {
  exact: ['Exact match', 'The file is byte-for-byte a recorded segment: the only result that proves where it came from.'],
  content_match: [
    'Looks like recorded footage',
    'Perceptual similarity, not proof of origin: every comparable part of the file looks like one continuous stretch of one camera\'s recording (for example, a re-encode or a trimmed copy).',
  ],
  edited: [
    'Looks like edited recorded footage',
    'Perceptual similarity, not proof of origin: parts look like recorded footage, but recorded footage is skipped, or parts look like nothing recorded or differ from it. See the spans below.',
  ],
  ambiguous: [
    'Looks like several recordings',
    'Perceptual similarity only: more than one recorded segment looks about as close; narrow it with a camera or time range.',
  ],
  inconclusive: [
    'Similar, not settled',
    'Perceptual similarity only, and not even that is settled: too little change over time, parts not verified, or a search that hit its limit. See the notes.',
  ],
  no_match: ['No similar footage', 'Nothing recorded looks close enough to this file.'],
}

// For a perceptual result the trust is that of the reference segment the file looks like.
const TRUST = {
  sealed: ['Sealed on-chain', 'bg-green-100 text-green-900'],
  signed: ['Signed by the camera, not sealed yet', 'bg-amber-100 text-amber-900'],
  unknown: ['Not proven', 'bg-slate-200 text-slate-800'],
}

const toMs = (v) => (v ? String(new Date(v).getTime()) : null)

export default function Verify() {
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)

  async function submit(ev) {
    ev.preventDefault()
    const f = new FormData(ev.currentTarget)
    const body = new FormData()
    body.append('file', f.get('file'))
    const camera = f.get('camera').trim()
    if (camera) body.append('camera', camera)
    for (const k of ['from_ms', 'to_ms']) {
      const ms = toMs(f.get(k))
      if (ms) body.append(k, ms)
    }
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      setResult(await getJSON('/api/verify', { method: 'POST', body }))
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section>
      <h1 className="text-xl font-semibold mb-4">Verify a video</h1>
      <form onSubmit={submit} className="bg-white rounded-md shadow-sm p-4 grid gap-4 sm:grid-cols-2">
        <label className="sm:col-span-2 text-sm">
          Video file
          <input name="file" type="file" accept="video/*" required className="block mt-1" />
        </label>
        <label className="text-sm">
          Camera (optional): name or 0x id
          <input name="camera" type="text" className="block mt-1 w-full border rounded px-2 py-1" />
        </label>
        <span />
        <label className="text-sm">
          Recorded after (optional)
          <input name="from_ms" type="datetime-local" className="block mt-1 border rounded px-2 py-1" />
        </label>
        <label className="text-sm">
          Recorded before (optional)
          <input name="to_ms" type="datetime-local" className="block mt-1 border rounded px-2 py-1" />
        </label>
        <button
          disabled={busy}
          className="sm:col-span-2 justify-self-start bg-slate-800 text-white rounded px-4 py-2 disabled:opacity-50"
        >
          {busy ? 'Verifying…' : 'Verify'}
        </button>
      </form>

      {error && (
        <p role="alert" className="mt-4 text-red-700">
          {error}
        </p>
      )}
      {result && <Result r={result} />}
    </section>
  )
}

function Result({ r }) {
  const [title, explain] = VERDICT[r.verdict] ?? [r.verdict, '']
  const [trust, trustCls] = TRUST[r.trust] ?? [r.trust, '']
  const m = r.match
  return (
    <div className="mt-6 bg-white rounded-md shadow-sm p-4 space-y-3 text-sm" aria-live="polite">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="text-lg font-semibold">{title}</h2>
        {m && (
          <span className={`rounded px-2 py-0.5 ${trustCls}`}>
            {r.basis === 'sha256' ? trust : `Reference segment: ${trust}`}
          </span>
        )}
        {r.pq_signature && <span>Camera signature: {r.pq_signature}</span>}
      </div>
      <p className="text-slate-600">{explain}</p>
      {r.notes.map((n) => (
        <p key={n} className={n.startsWith('TAMPER') ? 'text-red-700 font-semibold' : 'text-slate-700'}>
          {n}
        </p>
      ))}
      <dl className="grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1">
        <dt className="text-slate-500">File sha256</dt>
        <dd className="font-mono break-all">{r.file.sha256}</dd>
        <dt className="text-slate-500">Frames / duration</dt>
        <dd>
          {r.file.frames ?? '-'} / {r.file.duration_s ?? '-'} s
        </dd>
        <dt className="text-slate-500">Segments compared</dt>
        <dd>{r.candidates_checked}</dd>
        {m && (
          <>
            <dt className="text-slate-500">{r.basis === 'sha256' ? 'Camera / segment' : 'Looks like'}</dt>
            <dd>
              <span className="font-mono">{short(m.camera)}</span> #{m.seq} ({m.source})
            </dd>
            <dt className="text-slate-500">Hash distance</dt>
            <dd>{m.distance ?? '-'} bits</dd>
            <dt className="text-slate-500">Recorded</dt>
            <dd>
              {fmtMs(m.start_ms)} to {fmtMs(m.end_ms)}
            </dd>
            {m.batch_no != null && (
              <>
                <dt className="text-slate-500">Sealed</dt>
                <dd>
                  batch {m.batch_no} at {fmtS(m.sealed_at)} ({m.seal_delay_s} s after recording)
                </dd>
              </>
            )}
          </>
        )}
      </dl>
      {m?.spans?.length > 0 && (
        <div>
          <h3 className="font-semibold">Spans</h3>
          <table className="text-left">
            <thead className="text-slate-500">
              <tr>
                <th className="pr-4 font-normal">Type</th>
                <th className="pr-4 font-normal">File (s)</th>
                <th className="pr-4 font-normal">Segment</th>
                <th className="pr-4 font-normal">In segment (s)</th>
                <th className="pr-4 font-normal">Segment starts at (s)</th>
                <th className="pr-4 font-normal">Distance</th>
                <th className="font-normal">Trust</th>
              </tr>
            </thead>
            <tbody>
              {m.spans.map((s, i) => (
                <tr key={i}>
                  <td className="pr-4">{s.type}</td>
                  <td className="pr-4">
                    {s.upload_from_s} to {s.upload_to_s}
                  </td>
                  <td className="pr-4">{s.seq != null ? `#${s.seq}` : '-'}</td>
                  <td className="pr-4">{s.record_from_s != null ? `${s.record_from_s} to ${s.record_to_s}` : '-'}</td>
                  <td className="pr-4">
                    {s.offset_range_s ? `${s.offset_range_s[0]} to ${s.offset_range_s[1]}` : '-'}
                  </td>
                  <td className="pr-4">{s.distance != null ? `${s.distance} bits / ${s.buckets ?? '-'} buckets` : '-'}</td>
                  <td>{s.seq != null ? (TRUST[s.trust]?.[0] ?? s.trust) : '-'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {m?.recording?.length > 0 && (
        <div>
          <h3 className="font-semibold">Recorded footage the file skips</h3>
          <ul>
            {m.recording.map((e, i) => (
              <li key={i}>
                at {e.upload_from_s} s: {e.type}
                {e.seq != null && ` (segment #${e.seq}${e.record_from_s != null ? `, ${e.record_from_s} to ${e.record_to_s} s` : ''})`}
              </li>
            ))}
          </ul>
        </div>
      )}
      {r.alternatives.length > 0 && (
        <div>
          <h3 className="font-semibold">Other close segments</h3>
          <ul>
            {r.alternatives.map((a) => (
              <li key={`${a.camera}-${a.seq}-${a.source}`}>
                <span className="font-mono">{short(a.camera)}</span> #{a.seq}: {a.distance ?? '-'} bits ({a.source})
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
