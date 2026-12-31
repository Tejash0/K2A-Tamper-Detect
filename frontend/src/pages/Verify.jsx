import { useState } from 'react'
import { getJSON, short, fmtMs, fmtS } from '../api'

// The server's first note says what a perceptual result is and is not; these do not repeat it.
const VERDICT = {
  exact: ['Exact match', 'The file is byte-for-byte a recorded segment: the only result that proves where it came from.'],
  content_match: [
    'Looks like recorded footage',
    'Every comparable part of the file looks like one continuous stretch of one camera\'s recording (for example, a re-encode or a trimmed copy). Short edits can go unnoticed.',
  ],
  edited: [
    'Looks like edited recorded footage',
    'Parts look like recorded footage, but recorded footage is skipped, or parts look like nothing recorded or differ from it. See the spans below.',
  ],
  ambiguous: [
    'Fits more than one recorded moment',
    'Recorded footage from different moments looks about as close, as in a still scene. Narrow it with a camera or time range.',
  ],
  inconclusive: [
    'Similar, not settled',
    'Not even the similarity is settled: too little change over time, parts not verified, frames that do not look like the rest, or a search that hit its limit. See the notes.',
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

// Span types on the timeline: bar colour, short label, and what a span of that type says.
const SPAN = {
  matched: ['bg-green-700 text-white', 'looks like'],
  partial: ['bg-green-300 text-green-950', 'looks like part of'],
  altered: ['bg-orange-500 text-black', 'differs from'],
  foreign: ['bg-red-700 text-white', 'looks like nothing recorded'],
  unresolved: ['bg-slate-300 text-slate-900', 'not verified'],
}
const EVENT = {
  missing: 'skips recorded footage',
  gap: 'spans a recording gap (nothing recorded)',
  unindexed: 'skips time with no indexed rows',
}

// An exact result is the segment's own bytes; every other result is perceptual ("looks like").
const says = (type, exact) => (exact && type === 'matched' ? 'is byte-for-byte' : SPAN[type]?.[1] ?? type)

// "#3", or "#3 on 0x1234…" when the result names more than one camera.
const ref = (x, multi) => `#${x.seq}${multi && x.camera ? ` on ${short(x.camera)}` : ''}`

const cameras = (m) => new Set([...m.spans, ...(m.recording ?? [])].map((x) => x.camera).filter(Boolean)).size

function spanText(s, exact, multi) {
  const where = `${s.upload_from_s} to ${s.upload_to_s} s`
  if (s.seq == null) return `${where}: ${says(s.type, exact)}`
  const part = s.record_from_s != null ? ` (${s.record_from_s} to ${s.record_to_s} s of it)` : ''
  return `${where}: ${says(s.type, exact)} segment ${ref(s, multi)}${part}`
}

function eventText(e, multi) {
  const rec = e.record_from_s != null ? `, ${e.record_from_s} to ${e.record_to_s} s` : ''
  const seg = e.seq != null ? ` (segment ${ref(e, multi)}${rec})` : ''
  return `at ${e.upload_from_s} s the file ${EVENT[e.type] ?? e.type}${seg}`
}

// One bar per span along the file, plus a marker at each recording event. The bars are a list
// with full text for screen readers; colour is never the only cue (labels, legend).
function Timeline({ spans, recording, exact, multi }) {
  const end = spans.at(-1).upload_to_s || 1
  const pct = (t) => `${(100 * t) / end}%`
  const types = [...new Set(spans.map((s) => s.type))]
  return (
    <figure className="space-y-1">
      <figcaption className="font-semibold">Timeline of the file</figcaption>
      <div className="relative">
        <ol className="flex h-9 w-full overflow-hidden rounded border border-slate-300">
          {spans.map((s, i) => (
            <li
              key={i}
              className={`${SPAN[s.type]?.[0] ?? 'bg-white'} flex items-center justify-center overflow-hidden border-r border-white last:border-r-0 text-xs`}
              style={{ width: pct(s.upload_to_s - s.upload_from_s) }}
              title={spanText(s, exact, multi)}
            >
              <span aria-hidden="true" className="truncate px-1">
                {s.type}
                {s.seq != null && ` ${ref(s, multi)}`}
              </span>
              <span className="sr-only">{spanText(s, exact, multi)}</span>
            </li>
          ))}
        </ol>
        {recording.map((e, i) => (
          <span
            key={i}
            aria-hidden="true"
            title={eventText(e, multi)}
            className="absolute -top-1 h-11 w-1 -ml-0.5 bg-black"
            style={{ left: pct(e.upload_from_s) }}
          />
        ))}
      </div>
      <div className="flex justify-between text-xs text-slate-500" aria-hidden="true">
        <span>0 s</span>
        <span>{end} s</span>
      </div>
      <ul className="flex flex-wrap gap-x-4 text-xs" aria-label="Legend">
        {types.map((t) => (
          <li key={t} className="flex items-center gap-1">
            <span className={`inline-block h-3 w-3 rounded-sm ${SPAN[t]?.[0] ?? ''}`} aria-hidden="true" />
            {t}: {says(t, exact)}
          </li>
        ))}
        {recording.length > 0 && (
          <li className="flex items-center gap-1">
            <span className="inline-block h-3 w-1 bg-black" aria-hidden="true" />
            marker: a recording event there (listed below)
          </li>
        )}
      </ul>
    </figure>
  )
}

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
            {m.distance != null && (
              <>
                <dt className="text-slate-500">Difference</dt>
                <dd>{m.distance} (0 means none)</dd>
              </>
            )}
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
        <Timeline spans={m.spans} recording={m.recording ?? []} exact={r.basis === 'sha256'} multi={cameras(m) > 1} />
      )}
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
                <th className="pr-4 font-normal">Difference</th>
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
                  <td className="pr-4">{s.seq != null ? ref(s, cameras(m) > 1) : '-'}</td>
                  <td className="pr-4">{s.record_from_s != null ? `${s.record_from_s} to ${s.record_to_s}` : '-'}</td>
                  <td className="pr-4">
                    {s.offset_range_s ? `${s.offset_range_s[0]} to ${s.offset_range_s[1]}` : '-'}
                  </td>
                  <td className="pr-4">{s.distance != null ? s.buckets != null ? `${s.distance} over ${s.buckets * 1.25} s` : s.distance : '-'}</td>
                  <td>{s.seq != null ? (TRUST[s.trust]?.[0] ?? s.trust) : '-'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {m?.recording?.length > 0 && (
        <div>
          <h3 className="font-semibold">Recording events</h3>
          <ul>
            {m.recording.map((e, i) => (
              <li key={i}>{eventText(e, cameras(m) > 1)}</li>
            ))}
          </ul>
        </div>
      )}
      {r.places?.length > 0 && (
        <div>
          <h3 className="font-semibold">Where it could be from</h3>
          <p>The exact moment cannot be told from the picture. It looks like footage from:</p>
          <ul>
            {r.places.map((p) => (
              <li key={`${p.upload_from_s}-${p.camera}-${p.from_ms}`}>
                {p.upload_from_s} to {p.upload_to_s} s of the file: between {fmtMs(p.from_ms)} and {fmtMs(p.to_ms)},
                camera <span className="font-mono">{short(p.camera)}</span>,{' '}
                {p.from_seq === p.to_seq ? `segment #${p.from_seq}` : `segments #${p.from_seq} to #${p.to_seq}`}
              </li>
            ))}
          </ul>
          {r.more_places && <p>Other times are possible too: this list is not complete.</p>}
        </div>
      )}
      {r.alternatives.length > 0 && !r.places?.length && (
        <div>
          <h3 className="font-semibold">Other close segments</h3>
          <ul>
            {r.alternatives.map((a) => (
              <li key={`${a.camera}-${a.seq}-${a.source}`}>
                <span className="font-mono">{short(a.camera)}</span> #{a.seq}: difference {a.distance ?? '-'} ({a.source})
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
