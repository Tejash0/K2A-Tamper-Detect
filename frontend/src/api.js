// Fetch JSON from the verification server; errors carry the server's own detail message.
export async function getJSON(path, opts) {
  const r = await fetch(path, opts)
  const body = await r.json().catch(() => null)
  if (!r.ok) {
    const d = body?.detail
    throw new Error(typeof d === 'string' ? d : d ? JSON.stringify(d) : `${r.status} ${r.statusText}`)
  }
  return body
}

export const short = (h) => (h ? `${h.slice(0, 10)}…${h.slice(-6)}` : '-')
export const fmtMs = (ms) => (ms == null ? '-' : new Date(ms).toLocaleString())
export const fmtS = (s) => (s == null ? '-' : fmtMs(s * 1000))
