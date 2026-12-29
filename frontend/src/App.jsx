import { useEffect, useState } from 'react'
import { Satellite, Table2, Images, ExternalLink, Cpu } from 'lucide-react'
import SegmentWorkspace from './components/SegmentWorkspace'
import BenchmarkDashboard from './components/BenchmarkDashboard'
import FiguresGallery from './components/FiguresGallery'

const TABS = [
  { id: 'segment', label: 'Сегментация снимка', icon: Satellite },
  { id: 'benchmark', label: 'Бенчмарк и абляции', icon: Table2 },
  { id: 'figures', label: 'Графики и XAI', icon: Images },
]

export default function App() {
  const [activeTab, setActiveTab] = useState('segment')
  const [modelsInfo, setModelsInfo] = useState(null)
  const [presets, setPresets] = useState([])
  const [resultsData, setResultsData] = useState(null)
  const [figuresData, setFiguresData] = useState(null)

  useEffect(() => {
    fetch('/api/models').then((r) => r.json()).then(setModelsInfo).catch(() => {})
    fetch('/api/presets').then((r) => r.json()).then((d) => setPresets(d.presets || [])).catch(() => {})
    fetch('/api/results').then((r) => r.json()).then(setResultsData).catch(() => {})
    fetch('/api/figures').then((r) => r.json()).then(setFiguresData).catch(() => {})
  }, [])

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Crisp Light Header */}
      <header className="sticky top-0 z-30 bg-white/90 backdrop-blur-md border-b border-slate-200/90">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 flex items-center justify-center shadow-sm">
              <Satellite className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-900 leading-tight">
                GeoSeg Studio
              </h1>
              <p className="text-[11px] text-slate-500">
                Aerial &amp; Satellite Semantic Segmentation • Dubai MBRSC + LandCover.ai
              </p>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="hidden md:flex items-center gap-1 bg-slate-100 p-1 rounded-xl border border-slate-200/80">
            {TABS.map((t) => {
              const Icon = t.icon
              const active = activeTab === t.id
              return (
                <button
                  key={t.id}
                  onClick={() => setActiveTab(t.id)}
                  className={`flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-sm font-medium transition cursor-pointer ${
                    active
                      ? 'bg-white text-blue-700 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  {t.label}
                </button>
              )
            })}
          </nav>

          {/* Right GPU badge + Swagger Docs */}
          <div className="flex items-center gap-2">
            {modelsInfo?.gpu_name && (
              <span className="hidden sm:inline-flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-700 font-semibold">
                <Cpu className="w-3.5 h-3.5" />
                {modelsInfo.gpu_name.replace('NVIDIA GeForce ', '')}
              </span>
            )}
            <a
              href="/docs"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-xs font-medium px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200/80 border border-slate-200 text-slate-700 transition"
            >
              API Docs
              <ExternalLink className="w-3 h-3" />
            </a>
          </div>
        </div>

        {/* Mobile Tabs */}
        <div className="md:hidden flex border-t border-slate-200 px-3 py-1.5 gap-1 overflow-x-auto bg-white">
          {TABS.map((t) => {
            const Icon = t.icon
            const active = activeTab === t.id
            return (
              <button
                key={t.id}
                onClick={() => setActiveTab(t.id)}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap ${
                  active ? 'bg-blue-600 text-white' : 'text-slate-600'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {t.label}
              </button>
            )
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {activeTab === 'segment' && (
          <SegmentWorkspace modelsInfo={modelsInfo} presets={presets} />
        )}
        {activeTab === 'benchmark' && <BenchmarkDashboard resultsData={resultsData} />}
        {activeTab === 'figures' && <FiguresGallery figuresData={figuresData} />}
      </main>

      {/* Academic Footer */}
      <footer className="border-t border-slate-200/80 bg-white mt-6">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3.5 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <span>Final Project • Dias Aubakir (Group IT1-2307, IITU Almaty)</span>
          <span>PyTorch CUDA • FastAPI • React + Tailwind • MLflow SQLite</span>
        </div>
      </footer>
    </div>
  )
}
