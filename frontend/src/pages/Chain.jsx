import { useEffect, useState } from 'react'
import { getJSON, short, fmtMs, fmtS } from '../api'

const POLL_MS = 5000
const GAP_REASON = { 1: 'recording interrupted (restart, crash or capture stall)' } // edge/logbook.py GAP_*

export default function Chain() {
  const [data, setData] = useState(null)
  const [health, setHealth] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    let live = true
    const load = async () => {
      try {
        const [c, h] = await Promise.all([getJSON('/api/chain'), getJSON('/api/health')])
        if (live) setData(c), setHealth(h), setError(null)
      } catch (e) {
        if (live) setError(e.message)
      }
    }
    load()
    const t = setInterval(load, POLL_MS)
    return () => {
      live = false
      clearInterval(t)
    }
  }, [])

  return (
    <section>
      <h1 className="text-xl font-semibold mb-2">Chain</h1>
      {health && (
        <p className="text-sm text-slate-600 mb-4">
          Indexed to block {health.cursor ?? '-'} of {health.head ?? '-'} ({health.confirmations} confirmations).
          {health.index_error && <span className="text-red-700"> Index error: {health.index_error}</span>}
        </p>
      )}
      {error && (
        <p role="alert" className="text-red-700 mb-4">
          {error}
        </p>
      )}
      {data?.cameras.length === 0 && <p className="text-slate-500">No cameras registered yet.</p>}
      <div className="space-y-6">
        {data?.cameras.map((c) => (
          <Camera key={c.camera_id} c={c} />
        ))}
      </div>
    </section>
  )
}

function Camera({ c }) {
  return (
    <article className="bg-white rounded-md shadow-sm p-4 text-sm space-y-3">
      <header className="flex flex-wrap items-center gap-3">
        <h2 className="font-semibold font-mono">{short(c.camera_id)}</h2>
        <span>{c.active ? 'active' : 'deactivated'}</span>
        <span>key {c.key_backed_up ? 'backed up' : 'not backed up'}</span>
        <span>last seal {fmtS(c.last_seal_at)}</span>
        {c.silent && (
          <span className="rounded px-2 py-0.5 bg-red-100 text-red-900">
            Silent: no seal for over twice the expected {Math.round(c.expected_interval_s)} s
          </span>
        )}
      </header>

      <table className="w-full text-left">
        <caption className="text-left font-semibold mb-1">Batches (newest first)</caption>
        <thead className="text-slate-500">
          <tr>
            <th className="font-normal">#</th>
            <th className="font-normal">Segments</th>
            <th className="font-normal">Footage</th>
            <th className="font-normal">Sealed</th>
            <th className="font-normal">Block</th>
            <th className="font-normal">Tx</th>
          </tr>
        </thead>
        <tbody>
          {c.batches.map((b) => (
            <tr key={b.batch_no} className="border-t">
              <td>{b.batch_no}</td>
              <td>
                {b.first_seq}-{b.first_seq + b.row_count - 1}
              </td>
              <td>
                {fmtMs(b.start_ms)} to {fmtMs(b.end_ms)}
              </td>
              <td>{fmtS(b.sealed_at)}</td>
              <td>{b.block_number}</td>
              <td className="font-mono">{short(b.tx_hash)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <List title="Gaps (declared missing footage)" items={c.gaps}>
        {(g) => `after segment ${g.after_seq}: ${fmtMs(g.from_ms)} to ${fmtMs(g.to_ms)}, ${GAP_REASON[g.reason] ?? `reason ${g.reason}`}`}
      </List>
      <List title="Late seals" items={c.late_seals}>
        {(l) => `batch ${l.batch_no} sealed ${l.delay_s} s after its footage ended`}
      </List>
    </article>
  )
}

function List({ title, items, children }) {
  return (
    <div>
      <h3 className="font-semibold">{title}</h3>
      {items.length === 0 ? (
        <p className="text-slate-500">None.</p>
      ) : (
        <ul>
          {items.map((it, i) => (
            <li key={i}>{children(it)}</li>
          ))}
        </ul>
      )}
    </div>
  )
}
