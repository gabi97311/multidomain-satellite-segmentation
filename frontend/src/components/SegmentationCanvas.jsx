import { useEffect, useRef, useState } from 'react'
import { Download, Columns2, Layers, Grid2x2, Maximize2, X, Crosshair, Loader2 } from 'lucide-react'

const PALETTE = [
  { id: 0, name: 'Building', ru: 'Здания', rgb: [60, 16, 152], hex: '#3C1098' },
  { id: 1, name: 'Land', ru: 'Грунт / Земля', rgb: [132, 41, 246], hex: '#8429F6' },
  { id: 2, name: 'Road', ru: 'Дороги', rgb: [110, 193, 228], hex: '#6EC1E4' },
  { id: 3, name: 'Vegetation', ru: 'Растительность', rgb: [254, 221, 58], hex: '#FEDD3A' },
  { id: 4, name: 'Water', ru: 'Вода', rgb: [226, 169, 41], hex: '#E2A929' },
]

const COLOR_TO_CLASS = new Map(
  PALETTE.map((c) => [(c.rgb[0] << 16) | (c.rgb[1] << 8) | c.rgb[2], c])
)

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => resolve(img)
    img.onerror = reject
    img.src = src
  })
}

/**
 * Light-mode interactive canvas compositor:
 * - Instant 60fps opacity & class-isolation filtering on client <canvas>
 * - Interactive Before/After split-screen curtain
 * - Live pixel-under-cursor class inspector (hover tooltip!)
 * - Fullscreen projector inspection modal + direct PNG export
 */
export default function SegmentationCanvas({
  origSrc,
  maskSrc,
  alpha = 0.5,
  activeClasses = [0, 1, 2, 3, 4],
  viewMode = 'slider', // 'slider' | 'overlay' | 'mask'
  onViewModeChange,
  showModeToggle = true,
  title = 'Результат сегментации',
  badgeText = '',
  compact = false,
  loading = false,
  peekOriginal = false,
}) {
  const compositeCanvasRef = useRef(null)
  const imgRef = useRef(null)
  const containerRef = useRef(null)
  const [sliderPos, setSliderPos] = useState(50)
  const [dragging, setDragging] = useState(false)
  const [compositeDataUrl, setCompositeDataUrl] = useState('')
  const [hoverInfo, setHoverInfo] = useState(null)
  const [fullscreen, setFullscreen] = useState(false)
  const cachedPixelsRef = useRef({ origSrc: '', maskSrc: '', w: 0, h: 0, origData: null, maskData: null })

  useEffect(() => {
    let cancelled = false
    if (!origSrc || !maskSrc) return

    async function decode() {
      const [oImg, mImg] = await Promise.all([loadImage(origSrc), loadImage(maskSrc)])
      if (cancelled) return
      const w = oImg.naturalWidth
      const h = oImg.naturalHeight

      const offO = document.createElement('canvas')
      offO.width = w
      offO.height = h
      const ctxO = offO.getContext('2d', { willReadFrequently: true })
      ctxO.drawImage(oImg, 0, 0, w, h)

      const offM = document.createElement('canvas')
      offM.width = w
      offM.height = h
      const ctxM = offM.getContext('2d', { willReadFrequently: true })
      ctxM.drawImage(mImg, 0, 0, w, h)

      cachedPixelsRef.current = {
        origSrc,
        maskSrc,
        w,
        h,
        origData: ctxO.getImageData(0, 0, w, h).data,
        maskData: ctxM.getImageData(0, 0, w, h).data,
      }
      renderComposite()
    }

    decode()
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [origSrc, maskSrc])

  const renderComposite = () => {
    const cache = cachedPixelsRef.current
    const canvas = compositeCanvasRef.current
    if (!cache.origData || !cache.maskData || !canvas) return

    const { w, h, origData, maskData } = cache
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d')
    const outImg = ctx.createImageData(w, h)
    const out = outImg.data

    const activeSet = new Set(activeClasses)
    const isFiltered = activeSet.size < PALETTE.length
    const isMaskOnly = viewMode === 'mask'
    const a = isMaskOnly ? 1.0 : alpha
    const invA = 1.0 - a

    const len = origData.length
    for (let i = 0; i < len; i += 4) {
      const mr = maskData[i]
      const mg = maskData[i + 1]
      const mb = maskData[i + 2]
      const clsObj = COLOR_TO_CLASS.get((mr << 16) | (mg << 8) | mb)
      const isSelected = clsObj !== undefined ? activeSet.has(clsObj.id) : !isFiltered

      if (isMaskOnly) {
        if (isSelected) {
          out[i] = mr
          out[i + 1] = mg
          out[i + 2] = mb
        } else {
          // Soft light slate neutral background when isolating classes in mask view
          out[i] = 241
          out[i + 1] = 245
          out[i + 2] = 249
        }
      } else {
        const or = origData[i]
        const og = origData[i + 1]
        const ob = origData[i + 2]
        if (isSelected) {
          out[i] = or * invA + mr * a
          out[i + 1] = og * invA + mg * a
          out[i + 2] = ob * invA + mb * a
        } else {
          // Desaturated muted original so selected classes pop clearly
          const gray = or * 0.299 + og * 0.587 + ob * 0.114
          out[i] = gray * 0.65 + 75
          out[i + 1] = gray * 0.65 + 75
          out[i + 2] = gray * 0.65 + 75
        }
      }
      out[i + 3] = 255
    }

    ctx.putImageData(outImg, 0, 0)
    setCompositeDataUrl(canvas.toDataURL('image/png'))
  }

  useEffect(() => {
    renderComposite()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [alpha, activeClasses, viewMode])

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === 'Escape') setFullscreen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const updateSliderFromClientX = (clientX, el = containerRef.current) => {
    if (!el) return
    const rect = el.getBoundingClientRect()
    const pct = ((clientX - rect.left) / rect.width) * 100
    setSliderPos(Math.max(2, Math.min(98, pct)))
  }

  const handlePointerDown = (e) => {
    if (viewMode !== 'slider') return
    setDragging(true)
    updateSliderFromClientX(e.clientX, e.currentTarget)
  }

  useEffect(() => {
    if (!dragging) return
    const onMove = (e) => updateSliderFromClientX(e.clientX)
    const onUp = () => setDragging(false)
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
    return () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
    }
  }, [dragging])

  // Real-time pixel class inspector on mouse hover!
  const handleMouseMove = (e) => {
    const cache = cachedPixelsRef.current
    const imgEl = imgRef.current
    if (!cache.maskData || !imgEl) return

    const rect = imgEl.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return

    // Account for object-contain letterboxing inside the img element
    const imgAspect = cache.w / cache.h
    const boxAspect = rect.width / rect.height
    let renderW = rect.width
    let renderH = rect.height
    let offsetX = 0
    let offsetY = 0
    if (imgAspect > boxAspect) {
      renderH = rect.width / imgAspect
      offsetY = (rect.height - renderH) / 2
    } else {
      renderW = rect.height * imgAspect
      offsetX = (rect.width - renderW) / 2
    }

    const relX = (e.clientX - rect.left - offsetX) / renderW
    const relY = (e.clientY - rect.top - offsetY) / renderH
    if (relX < 0 || relX > 1 || relY < 0 || relY > 1) {
      setHoverInfo(null)
      return
    }
    const px = Math.min(cache.w - 1, Math.max(0, Math.floor(relX * cache.w)))
    const py = Math.min(cache.h - 1, Math.max(0, Math.floor(relY * cache.h)))
    const idx = (py * cache.w + px) * 4
    const mr = cache.maskData[idx]
    const mg = cache.maskData[idx + 1]
    const mb = cache.maskData[idx + 2]
    const cls = COLOR_TO_CLASS.get((mr << 16) | (mg << 8) | mb)
    if (cls) {
      setHoverInfo({ cls, x: px, y: py })
    } else {
      setHoverInfo(null)
    }
  }

  const handleDownload = () => {
    if (!compositeDataUrl) return
    const a = document.createElement('a')
    a.href = compositeDataUrl
    a.download = `geoseg_${viewMode}.png`
    a.click()
  }

  const renderViewport = (isModal = false) => (
    <div
      ref={isModal ? undefined : containerRef}
      onPointerDown={handlePointerDown}
      onMouseMove={isModal ? undefined : handleMouseMove}
      onMouseLeave={() => setHoverInfo(null)}
      className={`relative w-full bg-slate-100 select-none overflow-hidden flex items-center justify-center ${
        viewMode === 'slider' ? 'cursor-ew-resize' : 'cursor-crosshair'
      } ${
        isModal
          ? 'min-h-[70vh] max-h-[82vh]'
          : compact
          ? 'min-h-[280px] max-h-[430px]'
          : 'min-h-[400px] max-h-[580px]'
      }`}
    >
      {origSrc && compositeDataUrl ? (
        <div className="relative w-full h-full flex items-center justify-center">
          <img
            ref={isModal ? undefined : imgRef}
            src={peekOriginal ? origSrc : compositeDataUrl}
            alt="Segmented output"
            draggable={false}
            className={`w-full object-contain block ${
              isModal ? 'max-h-[80vh]' : compact ? 'max-h-[430px]' : 'max-h-[580px]'
            }`}
          />

          {peekOriginal && (
            <span className="absolute top-3 left-3 text-[11px] font-bold px-2.5 py-1 rounded-lg bg-amber-500 text-white shadow-md pointer-events-none">
              Оригинал RGB (просмотр)
            </span>
          )}

          {!peekOriginal && viewMode === 'slider' && (
            <>
              <img
                src={origSrc}
                alt="Original satellite"
                draggable={false}
                style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
                className="absolute inset-0 w-full h-full object-contain pointer-events-none"
              />
              <div
                style={{ left: `${sliderPos}%` }}
                className="absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_10px_rgba(15,23,42,0.55)] pointer-events-none"
              >
                <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-9 h-9 rounded-full bg-white border-2 border-blue-600 flex items-center justify-center shadow-lg">
                  <Columns2 className="w-4 h-4 text-blue-600" />
                </div>
              </div>

              <span className="absolute top-3 left-3 text-[11px] font-semibold px-2.5 py-1 rounded-lg bg-white/90 text-slate-800 border border-slate-200 shadow-sm backdrop-blur-sm pointer-events-none">
                Оригинал RGB
              </span>
              <span className="absolute top-3 right-3 text-[11px] font-semibold px-2.5 py-1 rounded-lg bg-blue-600/90 text-white shadow-sm backdrop-blur-sm pointer-events-none">
                Сегментация
              </span>
            </>
          )}

          {/* Live Pixel Inspector Floating Pill */}
          {!isModal && hoverInfo && (
            <div className="absolute bottom-3 left-3 flex items-center gap-2 px-3 py-1.5 rounded-xl bg-white/95 border border-slate-200 shadow-md backdrop-blur-sm text-xs pointer-events-none">
              <Crosshair className="w-3.5 h-3.5 text-slate-400" />
              <span
                className="w-3 h-3 rounded-sm ring-1 ring-slate-900/15"
                style={{ backgroundColor: hoverInfo.cls.hex }}
              />
              <span className="font-semibold text-slate-900">{hoverInfo.cls.name}</span>
              <span className="text-slate-500">({hoverInfo.cls.ru})</span>
              <span className="font-mono text-[11px] text-slate-400 pl-1 border-l border-slate-200">
                {hoverInfo.x}, {hoverInfo.y}
              </span>
            </div>
          )}
        </div>
      ) : (
        <div className="text-slate-400 text-sm py-20">
          Загрузите спутниковый снимок или выберите пример выше
        </div>
      )}

      {/* Smooth loading overlay without losing previous image */}
      {loading && (
        <div className="absolute inset-0 bg-white/60 backdrop-blur-[2px] flex items-center justify-center z-10">
          <div className="flex items-center gap-2.5 px-4 py-2.5 rounded-xl bg-white border border-slate-200 shadow-lg text-sm font-medium text-slate-800">
            <Loader2 className="w-4 h-4 animate-spin text-blue-600" />
            Выполняется сегментация...
          </div>
        </div>
      )}
    </div>
  )

  return (
    <>
      <div className="bg-white border border-slate-200/90 rounded-2xl overflow-hidden shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-slate-200/80 bg-slate-50/70">
          <div className="flex items-center gap-2.5">
            <span className="text-sm font-semibold text-slate-900">{title}</span>
            {badgeText && (
              <span className="text-xs px-2.5 py-0.5 rounded-full bg-blue-50 text-blue-700 border border-blue-200 font-medium">
                {badgeText}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            {showModeToggle && onViewModeChange && (
              <div className="inline-flex bg-slate-200/70 p-0.5 rounded-lg text-xs">
                {[
                  { id: 'slider', label: 'Шторка', icon: Columns2 },
                  { id: 'overlay', label: 'Наложение', icon: Layers },
                  { id: 'mask', label: 'Маска', icon: Grid2x2 },
                ].map((m) => {
                  const Icon = m.icon
                  const active = viewMode === m.id
                  return (
                    <button
                      key={m.id}
                      onClick={() => onViewModeChange(m.id)}
                      className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md font-medium transition cursor-pointer ${
                        active
                          ? 'bg-white text-blue-700 shadow-sm'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      <Icon className="w-3.5 h-3.5" />
                      {m.label}
                    </button>
                  )
                })}
              </div>
            )}

            <button
              onClick={() => setFullscreen(true)}
              disabled={!compositeDataUrl}
              title="Развернуть на весь экран"
              className="p-1.5 rounded-lg bg-white hover:bg-slate-100 text-slate-600 border border-slate-200 transition cursor-pointer disabled:opacity-40"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>

            <button
              onClick={handleDownload}
              disabled={!compositeDataUrl}
              title="Скачать текущее изображение в PNG"
              className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg bg-white hover:bg-slate-100 text-slate-700 font-medium border border-slate-200 transition cursor-pointer disabled:opacity-40"
            >
              <Download className="w-3.5 h-3.5" />
              PNG
            </button>
          </div>
        </div>

        <canvas ref={compositeCanvasRef} className="hidden" />
        {renderViewport(false)}
      </div>

      {/* Fullscreen Projection Lightbox */}
      {fullscreen && (
        <div
          onClick={() => setFullscreen(false)}
          className="fixed inset-0 z-50 bg-slate-900/70 backdrop-blur-sm flex items-center justify-center p-4 sm:p-8"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="max-w-6xl w-full bg-white border border-slate-200 rounded-2xl overflow-hidden shadow-2xl"
          >
            <div className="flex items-center justify-between px-5 py-3 border-b border-slate-200 bg-slate-50">
              <div className="flex items-center gap-3">
                <span className="font-semibold text-slate-900">{title}</span>
                {badgeText && (
                  <span className="text-xs px-2.5 py-0.5 rounded-full bg-blue-50 text-blue-700 border border-blue-200">
                    {badgeText}
                  </span>
                )}
              </div>
              <button
                onClick={() => setFullscreen(false)}
                className="p-1.5 rounded-lg bg-white hover:bg-slate-100 border border-slate-200 text-slate-600 cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            {renderViewport(true)}
          </div>
        </div>
      )}
    </>
  )
}
