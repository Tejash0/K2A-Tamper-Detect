import { Routes, Route, NavLink, Navigate } from 'react-router-dom'
import Live from './pages/Live'
import Verify from './pages/Verify'
import Chain from './pages/Chain'

const tab = ({ isActive }) =>
  `px-3 py-2 rounded-md text-sm font-medium ${isActive ? 'bg-slate-900 text-white' : 'text-slate-300 hover:bg-slate-700'}`

export default function App() {
  return (
    <div className="min-h-screen">
      <nav className="bg-slate-800">
        <div className="max-w-6xl mx-auto px-4 h-14 flex items-center justify-between">
          <span className="text-white font-semibold">K2A evidence</span>
          <div className="flex gap-2">
            <NavLink to="/live" className={tab}>Live</NavLink>
            <NavLink to="/verify" className={tab}>Verify</NavLink>
            <NavLink to="/chain" className={tab}>Chain</NavLink>
          </div>
        </div>
      </nav>
      <main className="max-w-6xl mx-auto px-4 py-6">
        <Routes>
          <Route path="/" element={<Navigate to="/live" replace />} />
          <Route path="/live" element={<Live />} />
          <Route path="/verify" element={<Verify />} />
          <Route path="/chain" element={<Chain />} />
        </Routes>
      </main>
    </div>
  )
}
