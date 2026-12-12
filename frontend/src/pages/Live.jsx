import { useEffect, useState } from 'react'
import { short, fmtMs, fmtS } from '../api'

const KEEP = 200 // newest events kept on screen

export default function Live() {
  const [events, setEvents] = useState([])
  const [status, setStatus] = useState('connecting')

  useEffect(() => {
    let ws, timer, closed = false
    const connect = () => {
      ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/live`)
      ws.onopen = () => setStatus('live')
      ws.onmessage = (m) => {
        const e = JSON.parse(m.data)
        setEvents((prev) => [{ ...e, at: Date.now() }, ...prev].slice(0, KEEP))
      }
      ws.onclose = () => {
        if (closed) return
        setStatus('reconnecting')
        timer = setTimeout(connect, 2000)
      }
    }
    connect()
    return () => {
      closed = true
      clearTimeout(timer)
      ws.close()
    }
  }, [])

  return (
    <section>
      <div className="flex items-center justify-between mb-4">
        <h1 className="text-xl font-semibold">Live</h1>
        <span role="status" className={`text-sm ${status === 'live' ? 'text-green-700' : 'text-amber-700'}`}>
          {status === 'live' ? '● connected' : `○ ${status}…`}
        </span>
      </div>
      <p className="text-sm text-slate-600 mb-4">
        Batches appear once the server has indexed their seal on-chain; alerts arrive signed by the camera.
      </p>
      {events.length === 0 ? (
        <p className="text-slate-500">Waiting for events.</p>
      ) : (
        <ul className="space-y-2">
          {events.map((e, i) => (
            <li key={`${e.at}-${i}`} className="bg-white rounded-md shadow-sm p-3 text-sm">
              {e.type === 'alert' ? (
                <div className="flex flex-wrap gap-x-4">
                  <span className="font-semibold text-red-700">Alert: {e.kind}</span>
                  <span>camera {short(e.camera_id)}</span>
                  <span className="text-slate-500">{fmtMs(e.t_ms)}</span>
                </div>
              ) : (
                <div className="flex flex-wrap gap-x-4">
                  <span className="font-semibold text-blue-800">Batch {e.batch_no} sealed</span>
                  <span>{e.row_count} segments</span>
                  <span>camera {short(e.camera_id)}</span>
                  <span className="font-mono text-slate-500">root {short(e.root)}</span>
                  <span className="text-slate-500">{fmtS(e.sealed_at)}</span>
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
