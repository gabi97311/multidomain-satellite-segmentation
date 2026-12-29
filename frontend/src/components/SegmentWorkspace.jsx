import { useEffect, useRef, useState } from 'react'
import {
  Upload,
  Sparkles,
  Trophy,
  GitCompareArrows,
  LayoutGrid,
  Cpu,
  Zap,
  Filter,
  RotateCcw,
  Loader2,
  Image as ImageIcon,
  History,
  Trash2,
  Eye,
  Square,
  ClipboardPaste,
} from 'lucide-react'
import SegmentationCanvas from './SegmentationCanvas'

const CLASS_META = [
  { id: 0, name: 'Building', ru: 'Здания', hex: '#3C1098' },
  { id: 1, name: 'Land', ru: 'Грунт', hex: '#8429F6' },
  { id: 2, name: 'Road', ru: 'Дороги', hex: '#6EC1E4' },
  { id: 3, name: 'Vegetation', ru: 'Зелень', hex: '#FEDD3A' },
  { id: 4, name: 'Water', ru: 'Вода', hex: '#E2A929' },
]

const TOP3_CANDIDATE_KEYS = ['dl_resnet34_pro', 'dl_resnet34_roadplus', 'dl_resnet34_omni', 'dl_resnet34_universal']

const AB_QUICK_PAIRS = [
  { label: 'Road+ vs Omni (+Вода 0.5м)', a: 'dl_resnet34_roadplus', b: 'dl_resnet34_omni' },
  { label: 'Pro vs Omni (Здания+Дороги+Вода)', a: 'dl_resnet34_pro', b: 'dl_resnet34_omni' },
  { label: 'Pro vs Road+ (Дороги v4)', a: 'dl_resnet34_pro', b: 'dl_resnet34_roadplus' },
  { label: 'Dubai Only vs Omni (5 доменов)', a: 'dl_resnet34_unet', b: 'dl_resnet34_omni' },
]

function DonutChart({ breakdown, activeClasses, onToggle }) {
  const radius = 50
  const stroke = 15
  const circ = 2 * Math.PI * radius
  let cumulative = 0
  const topClass = breakdown.reduce((best, cur) => (cur.percent > best.percent ? cur : best), breakdown[0])

  return (
    <div className="flex items-center justify-center py-1.5">
      <div className="relative w-32 h-32">
        <svg viewBox="0 0 140 140" className="w-full h-full -rotate-90">
          <circle cx="70" cy="70" r={radius} fill="none" stroke="#f1f5f9" strokeWidth={stroke} />
          {breakdown.map((c) => {
            const pct = Math.max(c.percent, 0)
            const dash = (pct / 100) * circ
            const offset = -((cumulative / 100) * circ)
            cumulative += pct
            const active = activeClasses.includes(c.class_id)
            return (
              <circle
                key={c.class_id}
                cx="70"
                cy="70"
                r={radius}
                fill="none"
                stroke={c.hex}
                strokeWidth={active ? stroke : stroke - 4}
                strokeDasharray={`${dash} ${circ - dash}`}
                strokeDashoffset={offset}
                opacity={active ? 1 : 0.25}
                onClick={() => onToggle(c.class_id)}
                className="transition-all duration-300 cursor-pointer hover:opacity-90"
              />
            )
          })}
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center text-center pointer-events-none">
          <span className="text-[10px] font-medium uppercase tracking-wider text-slate-400">Макс.</span>
          <span className="text-xs font-bold text-slate-900">{topClass?.name}</span>
          <span className="text-sm font-mono font-bold text-blue-600">
            {topClass ? `${topClass.percent.toFixed(0)}%` : '—'}
          </span>
        </div>
      </div>
    </div>
  )
}

export default function SegmentWorkspace({ modelsInfo, presets }) {
  // Modes: 'single' | 'top3' | 'compare' | 'all'
  const [mode, setMode] = useState('single')
  const [selectedUploadId, setSelectedUploadId] = useState(null)
  const [selectedPreset, setSelectedPreset] = useState(null)
  const [savedUploads, setSavedUploads] = useState([])
  const [dragActive, setDragActive] = useState(false)
  const [toast, setToast] = useState('')

  const [modelKey, setModelKey] = useState('dl_resnet34_pro')
  const [modelA, setModelA] = useState('dl_resnet34_universal')
  const [modelB, setModelB] = useState('dl_resnet34_pro')
  const [onlyGpuInAll, setOnlyGpuInAll] = useState(false)

  const [alpha, setAlpha] = useState(0.5)
  const [viewMode, setViewMode] = useState('slider')
  const [activeClasses, setActiveClasses] = useState([0, 1, 2, 3, 4])
  const [peekOriginal, setPeekOriginal] = useState(false)

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [singleResult, setSingleResult] = useState(null)
  const [compareResult, setCompareResult] = useState(null)

  // Shared multi-model map results (used by both 'top3' and 'all')
  const [multiOrigSrc, setMultiOrigSrc] = useState('')
  const [multiResults, setMultiResults] = useState({})
  const [multiProgress, setMultiProgress] = useState({ done: 0, total: 0, current: '' })
  const runTokenRef = useRef(0)

  const models = modelsInfo?.models || []

  const showToast = (msg) => {
    setToast(msg)
    setTimeout(() => setToast(''), 3200)
  }

  const refreshUploads = () => {
    fetch('/api/uploads')
      .then((r) => r.json())
      .then((d) => setSavedUploads(d.uploads || []))
      .catch(() => {})
  }

  useEffect(() => {
    refreshUploads()
  }, [])

  // Keyboard shortcut: Hold Spacebar to peek raw Original RGB across all cards!
  useEffect(() => {
    const onDown = (e) => {
      if (e.code === 'Space' && !['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(e.target?.tagName)) {
        e.preventDefault()
        setPeekOriginal(true)
      }
    }
    const onUp = (e) => {
      if (e.code === 'Space') setPeekOriginal(false)
    }
    window.addEventListener('keydown', onDown)
    window.addEventListener('keyup', onUp)
    return () => {
      window.removeEventListener('keydown', onDown)
      window.removeEventListener('keyup', onUp)
    }
  }, [])

  // Global Ctrl+V clipboard paste support (snip Google Maps with Win+Shift+S -> Ctrl+V!)
  useEffect(() => {
    const onPaste = (e) => {
      const items = e.clipboardData?.items
      if (!items) return
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const blob = item.getAsFile()
          if (blob) {
            const stamp = new Date().toTimeString().slice(0, 8).replace(/:/g, '-')
            const namedFile = new File([blob], `clipboard_${stamp}.png`, { type: blob.type })
            showToast('Скриншот из буфера обмена (Ctrl+V) сохранён и запущен!')
            handleFilePick(namedFile)
            break
          }
        }
      }
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, modelKey, modelA, modelB, onlyGpuInAll])

  // Auto-select newest top model (e.g. Omni) and run first preset on initial page load
  useEffect(() => {
    const bestKey = models.length > 0 ? models[0].key : modelKey
    if (models.length > 0 && modelKey === 'dl_resnet34_pro' && models[0].key !== 'dl_resnet34_pro') {
      setModelKey(models[0].key)
      setModelB(models[0].key)
      setModelA('dl_resnet34_pro')
    }
    if (presets.length > 0 && !selectedUploadId && !selectedPreset && !singleResult) {
      const first = presets[0].sample_id
      setSelectedPreset(first)
      runInference({ presetId: first, uploadId: null, runMode: 'single', mKey: bestKey })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [presets, models])

  const getTargetBatchModels = (runMode, gpuOnly = onlyGpuInAll) => {
    if (runMode === 'top3') {
      const found = TOP3_CANDIDATE_KEYS.map((k) => models.find((m) => m.key === k)).filter(Boolean).slice(0, 3)
      return found.length > 0 ? found : models.slice(0, 3)
    }
    return gpuOnly ? models.filter((m) => m.kind === 'dl') : models
  }

  async function runInference({
    uploadId = selectedUploadId,
    presetId = selectedPreset,
    runMode = mode,
    mKey = modelKey,
    mA = modelA,
    mB = modelB,
    gpuOnly = onlyGpuInAll,
  } = {}) {
    if (!uploadId && !presetId) {
      setError('Загрузите фото (или вставьте Ctrl+V) либо выберите пример.')
      return
    }
    setError('')

    if (runMode === 'top3' || runMode === 'all') {
      const token = ++runTokenRef.current
      const list = getTargetBatchModels(runMode, gpuOnly)
      if (list.length === 0) return

      setLoading(true)
      setMultiResults({})
      setMultiProgress({ done: 0, total: list.length, current: list[0].short_name })

      try {
        for (let i = 0; i < list.length; i++) {
          if (runTokenRef.current !== token) return
          const m = list[i]
          setMultiProgress({ done: i, total: list.length, current: m.short_name })

          const fd = new FormData()
          if (uploadId) fd.append('upload_id', uploadId)
          else if (presetId) fd.append('preset_id', presetId)
          fd.append('model_key', m.key)
          fd.append('alpha', String(alpha))

          const resp = await fetch('/api/segment', { method: 'POST', body: fd })
          const data = await resp.json()
          if (!resp.ok) throw new Error(data.detail || `Ошибка модели ${m.short_name}`)
          if (runTokenRef.current !== token) return

          if (i === 0 && data.orig_png_base64) setMultiOrigSrc(data.orig_png_base64)
          setMultiResults((prev) => ({ ...prev, [m.key]: data }))
          setMultiProgress({ done: i + 1, total: list.length, current: m.short_name })
        }
      } catch (err) {
        if (runTokenRef.current === token) setError(err.message)
      } finally {
        if (runTokenRef.current === token) setLoading(false)
      }
      return
    }

    runTokenRef.current++
    setLoading(true)
    try {
      const fd = new FormData()
      if (uploadId) fd.append('upload_id', uploadId)
      else if (presetId) fd.append('preset_id', presetId)
      fd.append('alpha', String(alpha))

      if (runMode === 'single') {
        fd.append('model_key', mKey)
        const resp = await fetch('/api/segment', { method: 'POST', body: fd })
        const data = await resp.json()
        if (!resp.ok) throw new Error(data.detail || 'Ошибка сегментации')
        setSingleResult(data)
      } else if (runMode === 'compare') {
        fd.append('model_a', mA)
        fd.append('model_b', mB)
        const resp = await fetch('/api/compare', { method: 'POST', body: fd })
        const data = await resp.json()
        if (!resp.ok) throw new Error(data.detail || 'Ошибка A/B сравнения')
        setCompareResult(data)
      }
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const stopBatchRun = () => {
    runTokenRef.current++
    setLoading(false)
  }

  const handleFilePick = async (file) => {
    if (!file) return
    setLoading(true)
    setError('')
    try {
      const fd = new FormData()
      fd.append('file', file)
      const resp = await fetch('/api/uploads', { method: 'POST', body: fd })
      const saved = await resp.json()
      if (!resp.ok) throw new Error(saved.detail || 'Не удалось сохранить фото')

      setSelectedUploadId(saved.upload_id)
      setSelectedPreset(null)
      refreshUploads()
      await runInference({ uploadId: saved.upload_id, presetId: null, runMode: mode })
    } catch (err) {
      setError(err.message)
      setLoading(false)
    }
  }

  const handleSavedUploadClick = (uploadId) => {
    setSelectedUploadId(uploadId)
    setSelectedPreset(null)
    runInference({ uploadId, presetId: null, runMode: mode })
  }

  const handleDeleteUpload = async (e, uploadId) => {
    e.stopPropagation()
    await fetch(`/api/uploads/${uploadId}`, { method: 'DELETE' }).catch(() => {})
    if (selectedUploadId === uploadId) setSelectedUploadId(null)
    refreshUploads()
  }

  const handlePresetClick = (sampleId) => {
    setSelectedUploadId(null)
    setSelectedPreset(sampleId)
    runInference({ uploadId: null, presetId: sampleId, runMode: mode })
  }

  const toggleClassFilter = (classId) => {
    setActiveClasses((prev) => {
      if (prev.length === CLASS_META.length) return [classId]
      if (prev.includes(classId)) {
        const next = prev.filter((id) => id !== classId)
        return next.length === 0 ? [0, 1, 2, 3, 4] : next
      }
      return [...prev, classId]
    })
  }

  const resetClassFilter = () => setActiveClasses([0, 1, 2, 3, 4])

  const renderBreakdownBars = (breakdown) => (
    <div className="space-y-1.5">
      {breakdown.map((c) => {
        const meta = CLASS_META[c.class_id]
        const isActive = activeClasses.includes(c.class_id)
        return (
          <button
            key={c.class_id}
            onClick={() => toggleClassFilter(c.class_id)}
            title="Нажмите, чтобы изолировать этот класс"
            className={`w-full text-left px-2.5 py-1.5 rounded-xl border transition cursor-pointer ${
              isActive
                ? 'bg-slate-50/90 border-slate-200 hover:border-blue-300 hover:bg-blue-50/30'
                : 'bg-slate-50/30 border-slate-100 opacity-45 hover:opacity-85'
            }`}
          >
            <div className="flex items-center justify-between text-xs mb-1">
              <div className="flex items-center gap-2">
                <span
                  className="w-2.5 h-2.5 rounded-sm shrink-0 ring-1 ring-slate-900/15"
                  style={{ backgroundColor: c.hex }}
                />
                <span className="font-semibold text-slate-900">{c.name}</span>
                <span className="text-slate-500">({meta?.ru})</span>
              </div>
              <span className="font-mono font-semibold text-slate-800">{c.percent.toFixed(1)}%</span>
            </div>
            <div className="h-1.5 bg-slate-200/80 rounded-full overflow-hidden">
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{ width: `${Math.max(c.percent, 0.8)}%`, backgroundColor: c.hex }}
              />
            </div>
          </button>
        )
      })}
    </div>
  )

  const activeBatchList = getTargetBatchModels(mode, onlyGpuInAll)

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault()
        setDragActive(true)
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragActive(false)
      }}
      onDrop={(e) => {
        e.preventDefault()
        setDragActive(false)
        if (e.dataTransfer.files?.[0]) handleFilePick(e.dataTransfer.files[0])
      }}
      className="space-y-3.5 relative"
    >
      {/* Toast Notification for Ctrl+V Paste */}
      {toast && (
        <div className="fixed bottom-5 right-5 z-50 flex items-center gap-2 bg-emerald-600 text-white text-xs font-semibold px-4 py-2.5 rounded-xl shadow-lg">
          <ClipboardPaste className="w-4 h-4" />
          {toast}
        </div>
      )}

      {/* ROW 1: Compact Mode Switcher + Model Pickers + Run Action */}
      <div className="bg-white border border-slate-200/90 rounded-2xl p-3 sm:p-3.5 shadow-xs space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          {/* 4-Way Mode Tabs */}
          <div className="inline-flex bg-slate-100 p-1 rounded-xl border border-slate-200/80 flex-wrap gap-0.5">
            {[
              { id: 'single', label: '1 модель', icon: Sparkles, activeCls: 'text-blue-700' },
              { id: 'top3', label: 'Топ-3 лучшие (GPU)', icon: Trophy, activeCls: 'text-amber-700' },
              { id: 'compare', label: 'A/B пара', icon: GitCompareArrows, activeCls: 'text-indigo-700' },
              { id: 'all', label: `Все (${models.length || 10})`, icon: LayoutGrid, activeCls: 'text-emerald-700' },
            ].map((m) => {
              const Icon = m.icon
              const active = mode === m.id
              return (
                <button
                  key={m.id}
                  onClick={() => {
                    setMode(m.id)
                    if (selectedUploadId || selectedPreset) runInference({ runMode: m.id })
                  }}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs sm:text-sm font-semibold transition cursor-pointer ${
                    active ? `bg-white ${m.activeCls} shadow-xs` : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {m.label}
                </button>
              )
            })}
          </div>

          {/* Right Context Controls per Mode */}
          <div className="flex flex-wrap items-center gap-2 flex-1 justify-end">
            {mode === 'single' && (
              <select
                value={modelKey}
                onChange={(e) => {
                  const next = e.target.value
                  setModelKey(next)
                  if (selectedUploadId || selectedPreset) runInference({ mKey: next, runMode: 'single' })
                }}
                className="bg-slate-50 border border-slate-300 rounded-xl px-3 py-2 text-xs sm:text-sm font-medium text-slate-900 focus:outline-none focus:border-blue-500 min-w-[230px]"
              >
                {models.map((m) => (
                  <option key={m.key} value={m.key}>
                    {m.display_name}
                  </option>
                ))}
              </select>
            )}

            {mode === 'compare' && (
              <div className="flex flex-wrap items-center gap-1.5">
                <select
                  value={modelA}
                  onChange={(e) => setModelA(e.target.value)}
                  className="bg-amber-50/50 border border-amber-300 rounded-xl px-2.5 py-2 text-xs font-semibold text-slate-900"
                >
                  {models.map((m) => (
                    <option key={m.key} value={m.key}>
                      A: {m.short_name}
                    </option>
                  ))}
                </select>
                <span className="text-xs text-slate-400 font-bold">vs</span>
                <select
                  value={modelB}
                  onChange={(e) => setModelB(e.target.value)}
                  className="bg-emerald-50/50 border border-emerald-300 rounded-xl px-2.5 py-2 text-xs font-semibold text-slate-900"
                >
                  {models.map((m) => (
                    <option key={m.key} value={m.key}>
                      B: {m.short_name}
                    </option>
                  ))}
                </select>
              </div>
            )}

            {mode === 'all' && (
              <div className="inline-flex bg-slate-100 p-0.5 rounded-xl border border-slate-200 text-xs">
                <button
                  onClick={() => {
                    setOnlyGpuInAll(true)
                    if (selectedUploadId || selectedPreset) runInference({ runMode: 'all', gpuOnly: true })
                  }}
                  className={`px-2.5 py-1.5 rounded-lg font-medium cursor-pointer ${
                    onlyGpuInAll ? 'bg-white text-emerald-700 shadow-2xs' : 'text-slate-600'
                  }`}
                >
                  Только GPU (6 быстрых)
                </button>
                <button
                  onClick={() => {
                    setOnlyGpuInAll(false)
                    if (selectedUploadId || selectedPreset) runInference({ runMode: 'all', gpuOnly: false })
                  }}
                  className={`px-2.5 py-1.5 rounded-lg font-medium cursor-pointer ${
                    !onlyGpuInAll ? 'bg-white text-blue-700 shadow-2xs' : 'text-slate-600'
                  }`}
                >
                  Все {models.length} (+CPU ML)
                </button>
              </div>
            )}

            {loading && (mode === 'top3' || mode === 'all') ? (
              <button
                onClick={stopBatchRun}
                className="h-9 px-3.5 rounded-xl bg-red-50 hover:bg-red-100 border border-red-200 text-red-700 font-semibold text-xs flex items-center gap-1.5 cursor-pointer"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
                Стоп ({multiProgress.done}/{multiProgress.total})
              </button>
            ) : (
              <button
                onClick={() => runInference()}
                disabled={loading}
                className="h-9 px-4 rounded-xl bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white font-semibold text-xs sm:text-sm flex items-center gap-1.5 transition shadow-xs cursor-pointer"
              >
                {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Zap className="w-3.5 h-3.5" />}
                {loading ? 'Расчёт...' : 'Запустить'}
              </button>
            )}
          </div>
        </div>

        {/* Quick A/B preset pills when in compare mode */}
        {mode === 'compare' && (
          <div className="flex flex-wrap items-center gap-1.5 pt-2 border-t border-slate-100">
            <span className="text-[11px] font-medium text-slate-400 mr-1">В 1 клик:</span>
            {AB_QUICK_PAIRS.map((pair, idx) => (
              <button
                key={idx}
                onClick={() => {
                  setModelA(pair.a)
                  setModelB(pair.b)
                  if (selectedUploadId || selectedPreset) {
                    runInference({ runMode: 'compare', mA: pair.a, mB: pair.b })
                  }
                }}
                className={`text-xs px-2.5 py-0.5 rounded-full border transition cursor-pointer ${
                  modelA === pair.a && modelB === pair.b
                    ? 'bg-indigo-50 border-indigo-300 text-indigo-700 font-semibold'
                    : 'bg-slate-50 border-slate-200 text-slate-600 hover:border-slate-300'
                }`}
              >
                {pair.label}
              </button>
            ))}
          </div>
        )}

        {/* Compact Single-Line Photo Selector: Upload / Ctrl+V + Saved Uploads + Test Presets */}
        <div className="pt-2.5 border-t border-slate-100 flex items-center gap-2 overflow-x-auto pb-0.5">
          <label
            className={`shrink-0 flex items-center gap-2 px-3 py-1.5 rounded-xl border-2 border-dashed text-xs font-semibold cursor-pointer transition ${
              dragActive
                ? 'border-blue-500 bg-blue-50 text-blue-700'
                : 'border-blue-300 bg-blue-50/50 hover:bg-blue-50 text-blue-700'
            }`}
          >
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.[0]) handleFilePick(e.target.files[0])
                e.target.value = ''
              }}
            />
            <Upload className="w-3.5 h-3.5" />
            <span>+ Фото или Ctrl+V</span>
          </label>

          {/* Saved Uploads */}
          {savedUploads.map((u) => {
            const isSelected = selectedUploadId === u.upload_id
            return (
              <div
                key={u.upload_id}
                onClick={() => handleSavedUploadClick(u.upload_id)}
                title={`Моё фото: ${u.filename} (${u.width}×${u.height})`}
                className={`shrink-0 flex items-center gap-1.5 pr-1.5 pl-1 py-1 rounded-xl border text-xs font-medium transition cursor-pointer ${
                  isSelected
                    ? 'bg-indigo-50 border-indigo-400 text-indigo-900 shadow-2xs'
                    : 'bg-white border-slate-200 text-slate-700 hover:border-indigo-300'
                }`}
              >
                <img
                  src={u.image_url}
                  alt={u.filename}
                  className="w-6 h-6 rounded-lg object-cover border border-slate-200"
                />
                <History className="w-3 h-3 text-indigo-500 shrink-0" />
                <span className="max-w-[115px] truncate">{u.filename}</span>
                <button
                  onClick={(e) => handleDeleteUpload(e, u.upload_id)}
                  title="Удалить из истории"
                  className="p-0.5 rounded text-slate-400 hover:text-red-600 hover:bg-red-50 cursor-pointer"
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </div>
            )
          })}

          {/* Divider if both savedUploads and presets exist */}
          {savedUploads.length > 0 && presets.length > 0 && (
            <div className="h-5 w-px bg-slate-200 shrink-0 mx-0.5" />
          )}

          {/* Built-in Test Presets */}
          {presets.map((p, idx) => {
            const isSelected = !selectedUploadId && selectedPreset === p.sample_id
            return (
              <button
                key={p.sample_id}
                onClick={() => handlePresetClick(p.sample_id)}
                className={`shrink-0 flex items-center gap-1.5 pr-2.5 pl-1 py-1 rounded-xl border text-xs font-medium transition cursor-pointer ${
                  isSelected
                    ? 'bg-blue-50 border-blue-400 text-blue-800 shadow-2xs'
                    : 'bg-white border-slate-200 text-slate-600 hover:border-slate-300'
                }`}
              >
                <img
                  src={p.image_url}
                  alt={p.label}
                  className="w-6 h-6 rounded-lg object-cover border border-slate-200"
                />
                <ImageIcon className="w-3 h-3 text-slate-400" />
                <span>Пример #{idx + 1}</span>
              </button>
            )
          })}
        </div>
      </div>

      {/* ROW 2: Sticky Unified Visual Map Toolbar (Opacity + Class Isolation + Hold-to-Peek Original) */}
      <div className="sticky top-16 z-20 flex flex-wrap items-center justify-between gap-2.5 bg-white/95 backdrop-blur-md border border-slate-200/90 rounded-2xl px-3.5 py-2.5 shadow-xs">
        {/* Class Filter Pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] font-semibold text-slate-400 flex items-center gap-1 mr-1">
            <Filter className="w-3 h-3 text-blue-600" />
            Классы:
          </span>
          {CLASS_META.map((c) => {
            const active = activeClasses.includes(c.id)
            return (
              <button
                key={c.id}
                onClick={() => toggleClassFilter(c.id)}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold border transition cursor-pointer ${
                  active
                    ? 'bg-slate-50 border-slate-300 text-slate-800'
                    : 'bg-white border-slate-200 text-slate-400 opacity-50 hover:opacity-90'
                }`}
              >
                <span
                  className="w-2.5 h-2.5 rounded-full ring-1 ring-slate-900/15"
                  style={{ backgroundColor: c.hex }}
                />
                {c.ru}
              </button>
            )
          })}
          {activeClasses.length < CLASS_META.length && (
            <button
              onClick={resetClassFilter}
              className="flex items-center gap-1 text-xs font-semibold text-blue-600 hover:text-blue-800 ml-1 cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              Все
            </button>
          )}
        </div>

        {/* Right Visual Controls: View Mode (for multi) + Opacity + Peek Original */}
        <div className="flex flex-wrap items-center gap-2.5">
          {mode !== 'single' && (
            <div className="inline-flex bg-slate-100 p-0.5 rounded-lg text-xs border border-slate-200">
              {['overlay', 'mask'].map((vm) => (
                <button
                  key={vm}
                  onClick={() => setViewMode(vm)}
                  className={`px-2.5 py-1 rounded-md font-medium cursor-pointer ${
                    (viewMode === 'slider' ? 'overlay' : viewMode) === vm
                      ? 'bg-white text-blue-700 shadow-2xs'
                      : 'text-slate-600'
                  }`}
                >
                  {vm === 'overlay' ? 'Наложение' : 'Маска'}
                </button>
              ))}
            </div>
          )}

          <div className="flex items-center gap-2 bg-slate-50 px-2.5 py-1 rounded-xl border border-slate-200">
            <span className="text-[11px] font-medium text-slate-500">Маска</span>
            <input
              type="range"
              min="0.1"
              max="0.95"
              step="0.05"
              value={alpha}
              onChange={(e) => setAlpha(parseFloat(e.target.value))}
              className="w-20 accent-blue-600 cursor-pointer"
            />
            <span className="text-xs font-mono font-bold text-blue-700 w-8 text-right">
              {Math.round(alpha * 100)}%
            </span>
          </div>

          <button
            onPointerDown={() => setPeekOriginal(true)}
            onPointerUp={() => setPeekOriginal(false)}
            onPointerLeave={() => setPeekOriginal(false)}
            title="Удерживайте кнопку или клавишу Пробел, чтобы увидеть чистый исходный снимок"
            className={`flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-xl border transition select-none cursor-pointer ${
              peekOriginal
                ? 'bg-amber-500 border-amber-600 text-white shadow-sm'
                : 'bg-slate-50 hover:bg-slate-100 border-slate-200 text-slate-700'
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            Оригинал (Пробел)
          </button>
        </div>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-2.5 rounded-xl text-sm font-medium">
          {error}
        </div>
      )}

      {/* VIEW 1: SINGLE MODEL */}
      {mode === 'single' && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
          <div className="xl:col-span-8">
            <SegmentationCanvas
              origSrc={singleResult?.orig_png_base64}
              maskSrc={singleResult?.mask_png_base64}
              alpha={alpha}
              activeClasses={activeClasses}
              viewMode={viewMode}
              onViewModeChange={setViewMode}
              loading={loading}
              peekOriginal={peekOriginal}
              title={singleResult ? singleResult.model_short_name : 'Интерактивная карта сегментации'}
              badgeText={singleResult ? `${singleResult.inference_ms} мс • ${singleResult.device}` : ''}
            />
          </div>

          <div className="xl:col-span-4">
            <div className="bg-white border border-slate-200/90 rounded-2xl p-4 shadow-sm">
              <div className="flex items-center justify-between mb-2">
                <h3 className="text-sm font-bold text-slate-900">Аналитика площадей</h3>
                {singleResult && (
                  <span className="text-[11px] font-mono text-slate-500 bg-slate-100 px-2 py-0.5 rounded-md">
                    {singleResult.width}×{singleResult.height} px
                  </span>
                )}
              </div>

              {singleResult ? (
                <>
                  <div className="grid grid-cols-2 gap-2 mb-2">
                    <div className="bg-emerald-50/70 border border-emerald-200/80 rounded-xl p-2">
                      <div className="text-[11px] font-medium text-emerald-700 flex items-center gap-1">
                        <Zap className="w-3 h-3" /> Инференс
                      </div>
                      <div className="text-base font-bold font-mono text-emerald-800">
                        {singleResult.inference_ms} мс
                      </div>
                    </div>
                    <div className="bg-blue-50/70 border border-blue-200/80 rounded-xl p-2">
                      <div className="text-[11px] font-medium text-blue-700 flex items-center gap-1">
                        <Cpu className="w-3 h-3" /> Устройство
                      </div>
                      <div className="text-xs font-bold text-blue-900 mt-0.5 truncate">
                        {singleResult.device}
                      </div>
                    </div>
                  </div>

                  <DonutChart
                    breakdown={singleResult.class_breakdown}
                    activeClasses={activeClasses}
                    onToggle={toggleClassFilter}
                  />

                  <div className="mt-1">{renderBreakdownBars(singleResult.class_breakdown)}</div>
                </>
              ) : (
                <div className="text-xs text-slate-400 py-10 text-center">Загрузка...</div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* VIEW 2: TOP-3 BEST MODELS SIDE-BY-SIDE (INSTANT GPU!) */}
      {mode === 'top3' && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {activeBatchList.map((m, idx) => {
              const res = multiResults[m.key]
              const genTag =
                m.key === 'dl_resnet34_unet'
                  ? 'v1: только Dubai'
                  : m.key === 'dl_resnet34_universal'
                  ? 'v2: +LandCover.ai (Европа)'
                  : m.key === 'dl_resnet34_pro'
                  ? 'v3: +LoveDA Urban (Pro — нетронутая)'
                  : m.key === 'dl_resnet34_pro_tta'
                  ? 'v3+TTA: 8x D4 + калибровка дорог'
                  : m.key === 'dl_resnet34_roadplus'
                  ? 'v4: Road+ (+Massachusetts Roads)'
                  : 'v5: Omni (Здания + Дороги + Вода 0.3–0.5м)'
              return (
                <div key={m.key} className="space-y-2">
                  <div
                    className={`text-xs font-bold px-3 py-1.5 rounded-xl border flex items-center justify-between ${
                      idx === 2
                        ? 'bg-emerald-50 border-emerald-300 text-emerald-800'
                        : idx === 1
                        ? 'bg-blue-50 border-blue-200 text-blue-800'
                        : 'bg-slate-100 border-slate-200 text-slate-700'
                    }`}
                  >
                    <span>{genTag}</span>
                    {idx === 2 && <Trophy className="w-3.5 h-3.5 text-amber-500" />}
                  </div>

                  <SegmentationCanvas
                    origSrc={res?.orig_png_base64 || multiOrigSrc}
                    maskSrc={res?.mask_png_base64}
                    alpha={alpha}
                    activeClasses={activeClasses}
                    viewMode={viewMode === 'slider' ? 'overlay' : viewMode}
                    showModeToggle={false}
                    compact
                    loading={loading && !res}
                    peekOriginal={peekOriginal}
                    title={m.short_name}
                    badgeText={res ? `${res.inference_ms} мс` : ''}
                  />
                </div>
              )
            })}
          </div>

          {/* Live Top-3 Quantitative Comparison Table on Current Image */}
          {Object.keys(multiResults).length > 0 && (
            <div className="bg-white border border-slate-200/90 rounded-2xl overflow-hidden shadow-xs">
              <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 text-xs font-bold text-slate-800">
                Сравнение 3 лучших моделей на текущем снимке (площади классов и скорость)
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-100 text-slate-500 bg-slate-50/40">
                      <th className="px-4 py-2.5 font-semibold">Модель</th>
                      <th className="px-3 py-2.5 font-semibold">Время GPU</th>
                      {CLASS_META.map((c) => (
                        <th key={c.id} className="px-3 py-2.5 font-semibold">
                          <span className="inline-flex items-center gap-1.5">
                            <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: c.hex }} />
                            {c.name}
                          </span>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {activeBatchList.map((m) => {
                      const r = multiResults[m.key]
                      if (!r) return null
                      const isPro = m.key === 'dl_resnet34_roadplus' || m.key === 'dl_resnet34_pro'
                      return (
                        <tr key={m.key} className={isPro ? 'bg-emerald-50/40 font-semibold' : ''}>
                          <td className="px-4 py-2.5 text-slate-900">{m.short_name}</td>
                          <td className="px-3 py-2.5 font-mono text-emerald-700">{r.inference_ms} мс</td>
                          {r.class_breakdown.map((cb) => (
                            <td key={cb.class_id} className="px-3 py-2.5 font-mono text-slate-700">
                              {cb.percent.toFixed(1)}%
                            </td>
                          ))}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* VIEW 3: A/B COMPARE */}
      {mode === 'compare' && (
        <div className="space-y-4">
          {compareResult && (
            <div className="flex flex-wrap items-center justify-between gap-3 bg-white border border-slate-200 rounded-2xl px-4 py-2.5 text-xs shadow-2xs">
              <div className="flex items-center gap-2 text-slate-700">
                <span className="font-bold text-amber-700">{compareResult.model_a.model_short_name}</span>
                <span className="font-mono text-slate-500">({compareResult.model_a.inference_ms} мс)</span>
                <span className="text-slate-400">vs</span>
                <span className="font-bold text-emerald-700">{compareResult.model_b.model_short_name}</span>
                <span className="font-mono text-slate-500">({compareResult.model_b.inference_ms} мс)</span>
              </div>
              {compareResult.model_a.inference_ms > 0 && compareResult.model_b.inference_ms > 0 && (
                <span className="px-3 py-0.5 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-700 font-semibold">
                  {compareResult.model_a.inference_ms > compareResult.model_b.inference_ms
                    ? `${compareResult.model_b.model_short_name} быстрее в ${(
                        compareResult.model_a.inference_ms / compareResult.model_b.inference_ms
                      ).toFixed(1)}×`
                    : `${compareResult.model_a.model_short_name} быстрее в ${(
                        compareResult.model_b.inference_ms / compareResult.model_a.inference_ms
                      ).toFixed(1)}×`}
                </span>
              )}
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {[
              { label: 'Модель A', res: compareResult?.model_a },
              { label: 'Модель B', res: compareResult?.model_b },
            ].map((slot, idx) => (
              <div key={idx} className="space-y-2.5">
                <SegmentationCanvas
                  origSrc={compareResult?.orig_png_base64}
                  maskSrc={slot.res?.mask_png_base64}
                  alpha={alpha}
                  activeClasses={activeClasses}
                  viewMode={viewMode === 'slider' ? 'overlay' : viewMode}
                  showModeToggle={false}
                  compact
                  loading={loading}
                  peekOriginal={peekOriginal}
                  title={slot.res ? slot.res.model_short_name : slot.label}
                  badgeText={slot.res ? `${slot.res.inference_ms} мс • ${slot.res.device}` : ''}
                />
                {slot.res && (
                  <div className="bg-white border border-slate-200/90 rounded-2xl p-3 shadow-2xs">
                    {renderBreakdownBars(slot.res.class_breakdown)}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* VIEW 4: ALL MODELS GRID */}
      {mode === 'all' && (
        <div className="space-y-4">
          {multiProgress.total > 0 && (
            <div className="bg-white border border-slate-200 rounded-2xl px-4 py-2.5 shadow-2xs">
              <div className="flex items-center justify-between text-xs mb-1.5">
                <span className="font-semibold text-slate-800">
                  {loading
                    ? `Обработка: ${multiProgress.current} (${multiProgress.done} из ${multiProgress.total})...`
                    : `Готово: обработано ${multiProgress.done} из ${multiProgress.total} моделей`}
                </span>
                <span className="font-mono font-bold text-blue-700">
                  {Math.round((multiProgress.done / Math.max(multiProgress.total, 1)) * 100)}%
                </span>
              </div>
              <div className="h-1.5 bg-slate-100 rounded-full overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-blue-600 to-emerald-500 rounded-full transition-all duration-300"
                  style={{ width: `${(multiProgress.done / Math.max(multiProgress.total, 1)) * 100}%` }}
                />
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
            {multiOrigSrc && (
              <div className="bg-white border-2 border-blue-200 rounded-2xl overflow-hidden shadow-xs flex flex-col">
                <div className="flex items-center justify-between px-4 py-3 border-b border-slate-200 bg-blue-50/50">
                  <span className="text-sm font-bold text-blue-900">Исходный снимок (RGB)</span>
                  <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-white border border-blue-200 text-blue-700">
                    Эталон
                  </span>
                </div>
                <div className="flex-1 bg-slate-100 flex items-center justify-center min-h-[260px] max-h-[340px] overflow-hidden">
                  <img src={multiOrigSrc} alt="Original" className="w-full h-full max-h-[340px] object-contain" />
                </div>
              </div>
            )}

            {activeBatchList.map((m) => {
              const res = multiResults[m.key]
              return (
                <div key={m.key} className="flex flex-col">
                  <SegmentationCanvas
                    origSrc={res?.orig_png_base64 || multiOrigSrc}
                    maskSrc={res?.mask_png_base64}
                    alpha={alpha}
                    activeClasses={activeClasses}
                    viewMode={viewMode === 'slider' ? 'overlay' : viewMode}
                    showModeToggle={false}
                    compact
                    loading={loading && !res}
                    peekOriginal={peekOriginal}
                    title={m.short_name}
                    badgeText={res ? `${res.inference_ms} мс • ${m.kind.toUpperCase()}` : ''}
                  />
                  {res && (
                    <div className="mt-1.5 bg-white border border-slate-200/80 rounded-xl px-3 py-1.5 flex flex-wrap gap-x-3 gap-y-1 text-[11px]">
                      {res.class_breakdown.map((c) => (
                        <span key={c.class_id} className="inline-flex items-center gap-1 font-mono text-slate-700">
                          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: c.hex }} />
                          {c.name.slice(0, 4)}: <b>{c.percent.toFixed(0)}%</b>
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
