import { useMemo, useState } from 'react'
import { ArrowUpDown, Trophy, Layers, Gauge, Globe } from 'lucide-react'

const COLUMNS = [
  { key: 'display_name', label: 'Модель / Конфиг', numeric: false },
  { key: 'val_mIoU', label: 'Val mIoU', numeric: true },
  { key: 'test_mIoU', label: 'Test mIoU', numeric: true },
  { key: 'test_macro_dice', label: 'Test Dice', numeric: true },
  { key: 'test_pixel_accuracy', label: 'Pixel Acc', numeric: true },
  { key: 'test_iou_Building', label: 'Building', numeric: true },
  { key: 'test_iou_Road', label: 'Road', numeric: true },
  { key: 'test_iou_Water', label: 'Water', numeric: true },
  { key: 'params_count', label: 'Параметры', numeric: true },
  { key: 'latency_ms_per_tile', label: 'мс / тайл', numeric: true },
]

const STAGES_META = [
  {
    key: 'v1',
    badge: 'v1',
    name: 'U-Net ResNet-34 (Baseline)',
    added: 'Dubai MBRSC',
    focusCol: null,
  },
  {
    key: 'v2',
    badge: 'v2',
    name: 'Universal',
    added: '+ LandCover.ai',
    focusCol: 'landcover',
  },
  {
    key: 'v3',
    badge: 'v3',
    name: 'Pro',
    added: '+ LoveDA Urban',
    focusCol: 'loveda',
  },
  {
    key: 'v4',
    badge: 'v4',
    name: 'Road+',
    added: '+ Massachusetts Roads',
    focusCol: 'mass_road_iou',
  },
  {
    key: 'v5',
    badge: 'v5 BEST',
    name: 'Omni (Финальная)',
    added: '+ DeepGlobe & Global Water',
    focusCol: 'water',
  },
]

function formatNum(key, val) {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  if (key === 'params_count') return val === 0 ? 'Tabular' : Number(val).toLocaleString('ru-RU')
  if (key === 'latency_ms_per_tile') return `${Number(val).toFixed(1)}`
  return Number(val).toFixed(4)
}

function mean6(stage) {
  if (!stage) return null
  const vals = [
    stage.dubai?.mIoU,
    stage.landcover?.mIoU,
    stage.loveda?.mIoU,
    stage.mass_road_iou,
    stage.dg_water_iou,
    stage.wb_water_iou,
  ].filter((v) => typeof v === 'number')
  return vals.length === 6 ? vals.reduce((a, b) => a + b, 0) / 6 : null
}

export default function BenchmarkDashboard({ resultsData }) {
  const [filter, setFilter] = useState('main')
  const [sortKey, setSortKey] = useState('test_mIoU')
  const [sortAsc, setSortAsc] = useState(false)

  const rows = resultsData?.rows || []
  const abl = resultsData?.ablation_summary
  const stageMetrics = resultsData?.stage_metrics

  const filteredRows = useMemo(() => {
    let list = rows
    if (filter === 'main') list = rows.filter((r) => r.family === 'ML' || r.family === 'DL')
    else if (filter === 'ablation') list = rows.filter((r) => r.family === 'Ablation')

    return [...list].sort((a, b) => {
      const va = a[sortKey]
      const vb = b[sortKey]
      if (typeof va === 'number' && typeof vb === 'number') {
        return sortAsc ? va - vb : vb - va
      }
      return sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va))
    })
  }, [rows, filter, sortKey, sortAsc])

  const mainRows = rows.filter((r) => r.family === 'ML' || r.family === 'DL')
  const bestMain = mainRows.length
    ? mainRows.reduce((best, r) => (r.test_mIoU > best.test_mIoU ? r : best), mainRows[0])
    : null

  const v1Mean = mean6(stageMetrics?.v1)
  const v5Mean = mean6(stageMetrics?.v5)
  const growthRatio = v1Mean && v5Mean ? v5Mean / v1Mean : null

  const toggleSort = (key) => {
    if (sortKey === key) setSortAsc(!sortAsc)
    else {
      setSortKey(key)
      setSortAsc(key === 'latency_ms_per_tile')
    }
  }

  return (
    <div className="space-y-5">
      {/* 4 Clean KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200/90 rounded-2xl p-4 shadow-xs">
          <div className="text-xs font-medium text-slate-500 flex items-center gap-1.5">
            <Trophy className="w-4 h-4 text-amber-500" /> Финальная модель
          </div>
          <div className="text-lg font-bold text-slate-900 mt-1.5">U-Net (ResNet-34) Omni</div>
          <div className="text-xs text-emerald-700 mt-1 font-mono font-semibold">
            {v5Mean ? `Avg 6 тестов: ${v5Mean.toFixed(3)}` : '5 доменов • 24.4M params'}
          </div>
        </div>

        <div className="bg-white border border-slate-200/90 rounded-2xl p-4 shadow-xs">
          <div className="text-xs font-medium text-slate-500 flex items-center gap-1.5">
            <Globe className="w-4 h-4 text-emerald-600" /> Рост обобщения (v1 → v5)
          </div>
          <div className="text-2xl font-bold font-mono text-emerald-700 mt-1">
            {growthRatio ? `${growthRatio.toFixed(2)}×` : '2.10×'}
          </div>
          <div className="text-xs text-slate-500 mt-1 font-mono">
            {v1Mean && v5Mean ? `${v1Mean.toFixed(3)} → ${v5Mean.toFixed(3)} (6 тестов)` : 'По 6 независимым тестам'}
          </div>
        </div>

        <div className="bg-white border border-slate-200/90 rounded-2xl p-4 shadow-xs">
          <div className="text-xs font-medium text-slate-500 flex items-center gap-1.5">
            <Gauge className="w-4 h-4 text-blue-600" /> Скорость на RTX 4050
          </div>
          <div className="text-2xl font-bold font-mono text-blue-700 mt-1">
            {bestMain ? `${bestMain.latency_ms_per_tile.toFixed(1)} мс` : '98.6 мс'}
          </div>
          <div className="text-xs text-slate-500 mt-1">в 89× быстрее LightGBM (8 773 мс)</div>
        </div>

        <div className="bg-white border border-slate-200/90 rounded-2xl p-4 shadow-xs">
          <div className="text-xs font-medium text-slate-500 flex items-center gap-1.5">
            <Layers className="w-4 h-4 text-violet-600" /> Масштаб экспериментов
          </div>
          <div className="text-xl font-bold text-slate-900 mt-1">
            6 датасетов • {mainRows.length} моделей
          </div>
          <div className="text-xs text-slate-500 mt-1">
            {rows.length} прогонов в results.csv + 12 абляций
          </div>
        </div>
      </div>

      {/* Unified v1 -> v5 Evolution Table across all 6 untouched test benchmarks */}
      {stageMetrics && (
        <div className="bg-white border border-slate-200/90 rounded-2xl overflow-hidden shadow-sm">
          <div className="px-4 py-3 border-b border-slate-200 bg-gradient-to-r from-blue-50/60 via-white to-emerald-50/60 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Globe className="w-4 h-4 text-blue-600" />
              <span className="text-sm font-bold text-slate-900">
                Эволюция ResNet-34 U-Net (v1 → v5) на 6 независимых тестах
              </span>
            </div>
            <span className="text-xs text-slate-500">
              Единый протокол без TTA (у v5 в инференсе дополнительно активен macro-water gate)
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <th className="px-4 py-2.5 font-semibold">Версия</th>
                  <th className="px-3 py-2.5 font-semibold">Что добавлено</th>
                  <th className="px-3 py-2.5 font-semibold">Dubai mIoU</th>
                  <th className="px-3 py-2.5 font-semibold">LandCover mIoU</th>
                  <th className="px-3 py-2.5 font-semibold">LoveDA Urban</th>
                  <th className="px-3 py-2.5 font-semibold">MassRoads IoU</th>
                  <th className="px-3 py-2.5 font-semibold">DeepGlobe Water</th>
                  <th className="px-3 py-2.5 font-semibold">Water Bodies</th>
                  <th className="px-3 py-2.5 font-semibold text-emerald-700">Средний (6)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {STAGES_META.map((st) => {
                  const m = stageMetrics[st.key]
                  if (!m) return null
                  const avg = mean6(m)
                  const isFinal = st.key === 'v5'
                  return (
                    <tr
                      key={st.key}
                      className={isFinal ? 'bg-emerald-50/55 font-semibold' : 'hover:bg-slate-50'}
                    >
                      <td className="px-4 py-2.5 font-sans whitespace-nowrap text-slate-900">
                        <div className="flex items-center gap-2">
                          <span
                            className={`text-[10px] px-2 py-0.5 rounded-full font-bold ${
                              isFinal
                                ? 'bg-emerald-100 text-emerald-800'
                                : st.key === 'v1'
                                ? 'bg-slate-200 text-slate-700'
                                : 'bg-blue-100 text-blue-700'
                            }`}
                          >
                            {st.badge}
                          </span>
                          <span className="font-semibold">{st.name}</span>
                        </div>
                      </td>
                      <td className="px-3 py-2.5 font-sans text-slate-600 whitespace-nowrap">{st.added}</td>
                      <td className="px-3 py-2.5 text-slate-800">{m.dubai.mIoU.toFixed(4)}</td>
                      <td
                        className={`px-3 py-2.5 ${
                          st.focusCol === 'landcover' ? 'text-blue-700 font-bold bg-blue-50/50' : 'text-slate-800'
                        }`}
                      >
                        {m.landcover.mIoU.toFixed(4)}
                      </td>
                      <td
                        className={`px-3 py-2.5 ${
                          st.focusCol === 'loveda' ? 'text-blue-700 font-bold bg-blue-50/50' : 'text-slate-800'
                        }`}
                      >
                        {m.loveda.mIoU.toFixed(4)}
                      </td>
                      <td
                        className={`px-3 py-2.5 ${
                          st.focusCol === 'mass_road_iou' ? 'text-blue-700 font-bold bg-blue-50/50' : 'text-slate-800'
                        }`}
                      >
                        {m.mass_road_iou.toFixed(4)}
                      </td>
                      <td
                        className={`px-3 py-2.5 ${
                          st.focusCol === 'water' ? 'text-emerald-700 font-bold bg-emerald-50/70' : 'text-slate-800'
                        }`}
                      >
                        {m.dg_water_iou.toFixed(4)}
                      </td>
                      <td
                        className={`px-3 py-2.5 ${
                          st.focusCol === 'water' ? 'text-emerald-700 font-bold bg-emerald-50/70' : 'text-slate-800'
                        }`}
                      >
                        {m.wb_water_iou.toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5 font-bold text-emerald-700">{avg ? avg.toFixed(4) : '—'}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Compact Ablation Winners Strip */}
      {abl?.winning_config && (
        <div className="bg-white border border-slate-200/90 rounded-2xl p-4 shadow-xs">
          <div className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-3">
            Победители пофакторных абляций ResNet-34 U-Net (20 эпох, выбор по Validation mIoU)
          </div>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            {[
              { title: '1. Функция потерь', val: abl.winning_config.loss.toUpperCase(), sub: 'CE+Dice > Dice > CE > W-CE' },
              { title: '2. Оптимизатор', val: abl.winning_config.optimizer.toUpperCase(), sub: 'AdamW > Adam > SGD@1e-2' },
              { title: '3. Learning Rate', val: String(abl.winning_config.lr), sub: '3e-4 > 1e-3 > 1e-4' },
              { title: '4. Расписание LR', val: abl.winning_config.scheduler.toUpperCase(), sub: 'Cosine > Plateau > Linear > Const' },
            ].map((item, i) => (
              <div key={i} className="bg-slate-50 border border-slate-200/80 rounded-xl p-3">
                <div className="text-[11px] text-slate-500">{item.title}</div>
                <div className="text-base font-bold text-blue-700 mt-0.5 font-mono">{item.val}</div>
                <div className="text-[11px] text-slate-500 mt-0.5">{item.sub}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Sortable Benchmark Table (results.csv) */}
      <div className="bg-white border border-slate-200/90 rounded-2xl overflow-hidden shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3.5 border-b border-slate-200 bg-slate-50/70">
          <h3 className="text-sm font-bold text-slate-900">
            Таблица экспериментов на Dubai Test ({filteredRows.length} из {rows.length} строк results.csv)
          </h3>

          <div className="inline-flex bg-slate-200/70 p-0.5 rounded-xl text-xs">
            {[
              { id: 'main', label: `Основные (${mainRows.length})` },
              { id: 'ablation', label: 'Абляции (20 эп.)' },
              { id: 'all', label: `Все (${rows.length})` },
            ].map((t) => (
              <button
                key={t.id}
                onClick={() => setFilter(t.id)}
                className={`px-3 py-1.5 rounded-lg font-medium transition cursor-pointer ${
                  filter === t.id ? 'bg-white text-blue-700 shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                {COLUMNS.map((col) => (
                  <th
                    key={col.key}
                    onClick={() => toggleSort(col.key)}
                    className="px-3.5 py-3 font-semibold whitespace-nowrap cursor-pointer hover:text-blue-700 select-none"
                  >
                    <div className="flex items-center gap-1">
                      {col.label}
                      <ArrowUpDown className={`w-3 h-3 ${sortKey === col.key ? 'text-blue-600' : 'opacity-40'}`} />
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredRows.map((row) => {
                const isWinner = bestMain && row.model_key === bestMain.model_key
                return (
                  <tr
                    key={row.model_key}
                    className={`transition ${
                      isWinner ? 'bg-blue-50/60 hover:bg-blue-50' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="px-3.5 py-2.5 font-medium text-slate-900 whitespace-nowrap">
                      <div className="flex items-center gap-2">
                        <span
                          className={`text-[10px] px-1.5 py-0.5 rounded font-bold ${
                            row.family === 'DL'
                              ? 'bg-blue-100 text-blue-700'
                              : row.family === 'ML'
                              ? 'bg-amber-100 text-amber-800'
                              : 'bg-violet-100 text-violet-700'
                          }`}
                        >
                          {row.family}
                        </span>
                        <span>{row.display_name}</span>
                        {isWinner && <Trophy className="w-3.5 h-3.5 text-amber-500" />}
                      </div>
                    </td>
                    {COLUMNS.slice(1).map((col) => {
                      const val = row[col.key]
                      const showBar = (col.key === 'val_mIoU' || col.key === 'test_mIoU') && typeof val === 'number'
                      return (
                        <td
                          key={col.key}
                          className={`px-3.5 py-2.5 font-mono whitespace-nowrap ${
                            col.key === 'test_mIoU' || col.key === 'val_mIoU'
                              ? 'font-bold text-slate-900'
                              : 'text-slate-600'
                          }`}
                        >
                          <div className="flex items-center gap-2">
                            <span>{formatNum(col.key, val)}</span>
                            {showBar && (
                              <div className="w-12 h-1.5 bg-slate-200 rounded-full overflow-hidden hidden sm:block">
                                <div
                                  className={`h-full rounded-full ${
                                    col.key === 'test_mIoU' ? 'bg-blue-600' : 'bg-emerald-500'
                                  }`}
                                  style={{ width: `${Math.min(100, Math.max(2, val * 100))}%` }}
                                />
                              </div>
                            )}
                          </div>
                        </td>
                      )
                    })}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
