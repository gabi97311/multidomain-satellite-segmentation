import { useEffect, useState } from 'react'
import { Maximize2, X, BarChart3, FlaskConical, Eye, TrendingUp, Trophy, Database, ChevronLeft, ChevronRight } from 'lucide-react'

const GROUPS = [
  { id: 'evolution', label: 'Эволюция v1 → v5', icon: Trophy },
  { id: 'datasets', label: 'Датасеты и примеры', icon: Database },
  { id: 'eval', label: 'Базовые модели и XAI', icon: Eye },
  { id: 'eda', label: 'EDA и аудит', icon: BarChart3 },
  { id: 'ablation', label: 'Абляции и Optuna', icon: FlaskConical },
  { id: 'curves', label: 'Кривые обучения', icon: TrendingUp },
]

export default function FiguresGallery({ figuresData }) {
  const [activeGroup, setActiveGroup] = useState('evolution')
  const [lightboxIdx, setLightboxIdx] = useState(null)

  const items = figuresData?.[activeGroup] || []
  const currentFig = lightboxIdx !== null && items[lightboxIdx] ? items[lightboxIdx] : null

  useEffect(() => {
    const onKey = (e) => {
      if (lightboxIdx === null) return
      if (e.key === 'Escape') setLightboxIdx(null)
      if (e.key === 'ArrowRight') setLightboxIdx((i) => (i + 1) % Math.max(items.length, 1))
      if (e.key === 'ArrowLeft') setLightboxIdx((i) => (i - 1 + items.length) % Math.max(items.length, 1))
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [lightboxIdx, items.length])

  return (
    <div className="space-y-5">
      {/* Sub-tabs */}
      <div className="flex flex-wrap gap-2 bg-white border border-slate-200/90 p-2 rounded-2xl shadow-xs">
        {GROUPS.map((g) => {
          const Icon = g.icon
          const count = (figuresData?.[g.id] || []).length
          const active = activeGroup === g.id
          return (
            <button
              key={g.id}
              onClick={() => {
                setActiveGroup(g.id)
                setLightboxIdx(null)
              }}
              className={`flex items-center gap-2 px-3.5 py-2 rounded-xl text-sm font-medium transition cursor-pointer ${
                active
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
              }`}
            >
              <Icon className="w-4 h-4" />
              {g.label}
              <span
                className={`text-xs px-1.5 py-0.5 rounded-md font-semibold ${
                  active ? 'bg-blue-700 text-blue-50' : 'bg-slate-100 text-slate-600'
                }`}
              >
                {count}
              </span>
            </button>
          )
        })}
      </div>

      {/* Figure Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {items.map((fig, idx) => (
          <div
            key={idx}
            onClick={() => setLightboxIdx(idx)}
            className="group bg-white border border-slate-200/90 hover:border-blue-400 rounded-2xl overflow-hidden shadow-xs hover:shadow-md transition cursor-pointer flex flex-col"
          >
            <div className="relative bg-white p-3 overflow-hidden flex items-center justify-center min-h-[240px] max-h-[380px]">
              <img
                src={fig.url}
                alt={fig.title}
                loading="lazy"
                className="w-full h-full max-h-[350px] object-contain group-hover:scale-[1.015] transition duration-200"
              />
              <div className="absolute top-3 right-3 p-1.5 rounded-lg bg-slate-900/75 text-white opacity-0 group-hover:opacity-100 transition">
                <Maximize2 className="w-4 h-4" />
              </div>
            </div>
            <div className="p-4 border-t border-slate-100 bg-slate-50/60">
              <h4 className="text-sm font-bold text-slate-900">{fig.title}</h4>
              <p className="text-xs text-slate-600 mt-1">{fig.description}</p>
            </div>
          </div>
        ))}
      </div>

      {/* Presentation Slide Lightbox with Prev / Next Arrow Navigation */}
      {currentFig && (
        <div
          onClick={() => setLightboxIdx(null)}
          className="fixed inset-0 z-50 bg-slate-900/75 backdrop-blur-sm flex items-center justify-center p-4 sm:p-8"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="relative max-w-6xl w-full bg-white border border-slate-200 rounded-2xl overflow-hidden shadow-2xl"
          >
            <div className="flex items-center justify-between gap-4 px-5 py-3.5 border-b border-slate-200 bg-slate-50">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-mono px-2 py-0.5 rounded bg-blue-100 text-blue-700 font-bold">
                    {lightboxIdx + 1} / {items.length}
                  </span>
                  <h3 className="text-base font-bold text-slate-900 truncate">{currentFig.title}</h3>
                </div>
                <p className="text-xs text-slate-600 mt-0.5">{currentFig.description}</p>
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  onClick={() => setLightboxIdx((i) => (i - 1 + items.length) % items.length)}
                  title="Предыдущий график (←)"
                  className="p-2 rounded-xl bg-white hover:bg-slate-100 border border-slate-200 text-slate-700 cursor-pointer"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <button
                  onClick={() => setLightboxIdx((i) => (i + 1) % items.length)}
                  title="Следующий график (→)"
                  className="p-2 rounded-xl bg-white hover:bg-slate-100 border border-slate-200 text-slate-700 cursor-pointer"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
                <button
                  onClick={() => setLightboxIdx(null)}
                  title="Закрыть (Esc)"
                  className="p-2 rounded-xl bg-white hover:bg-slate-100 border border-slate-200 text-slate-700 cursor-pointer ml-1"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>
            <div className="bg-white p-4 max-h-[82vh] overflow-auto flex items-center justify-center">
              <img src={currentFig.url} alt={currentFig.title} className="max-w-full max-h-[75vh] object-contain" />
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
