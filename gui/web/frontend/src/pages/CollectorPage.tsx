import { Link } from 'react-router-dom'
import { useEffect, useMemo, useRef, useState } from 'react'
import { CircleMarker, MapContainer, Polyline, TileLayer, useMap, useMapEvents } from 'react-leaflet'
import type { LeafletMouseEvent } from 'leaflet'
import { api } from '../api/client'
import { useStore } from '../store'
import ModalShell from '../components/dialogs/ModalShell'
import type {
  CollectorProvider,
  CollectorProvidersStatus,
  KartaViewResolution,
  MapillaryResolution,
} from '../types'

type MapPickTarget = 'start' | 'end'
type PanoFilter = 'any' | 'pano' | 'flat'

type CollectedReviewImage = {
  id: number
  filename: string
  relPath: string
  split: string | null
}

type TestPreviewImage = {
  id: string
  url: string
  lat: number
  lon: number
  pitch: number
  fov: number
  heading: number
  provider: CollectorProvider
}

const DEFAULT_COUNTRY = ''
const DEFAULT_CITY = ''
const DEFAULT_MAP_CENTER: [number, number] = [20, 0]
const DEFAULT_MAP_ZOOM = 2
const DEFAULT_FOV = 85
const DEFAULT_PITCH = -50
const DEFAULT_HEADING = 90
const DEFAULT_IMAGE_WIDTH = 640
const DEFAULT_IMAGE_HEIGHT = 640
const DEFAULT_IMAGE_SCALE: 1 | 2 = 1
const TEST_PREVIEW_COUNT = 5

type ProviderMeta = {
  id: CollectorProvider
  label: string
  short: string
  keyLabel: string
  keyPlaceholder: string
  keyRequired: boolean
  keyDocsUrl: string
  blurb: string
}

const PROVIDERS: ProviderMeta[] = [
  {
    id: 'google',
    label: 'Google Street View',
    short: 'Google',
    keyLabel: 'Google Maps API key',
    keyPlaceholder: 'AIza...',
    keyRequired: true,
    keyDocsUrl: 'https://console.cloud.google.com/',
    blurb:
      'Synthesises a virtual street view image from any pitch, FOV and heading you specify. Requires an API key with Street View Static API enabled.',
  },
  {
    id: 'mapillary',
    label: 'Mapillary',
    short: 'Mapillary',
    keyLabel: 'Mapillary access token',
    keyPlaceholder: 'MLY|client_id|client_token',
    keyRequired: true,
    keyDocsUrl: 'https://www.mapillary.com/dashboard/developers',
    blurb:
      'Downloads real, community-captured imagery near each sampled point. Camera pitch/FOV/heading are fixed per upload — you pick a thumbnail size and optional filters instead.',
  },
  {
    id: 'kartaview',
    label: 'KartaView',
    short: 'KartaView',
    keyLabel: 'KartaView access token (optional)',
    keyPlaceholder: 'Leave blank for public access',
    keyRequired: false,
    keyDocsUrl: 'https://kartaview.org/doc/authentication',
    blurb:
      'Downloads openly-licensed KartaView imagery near each sampled point. Public reads work without a token; authentication is only required for user-scoped operations.',
  },
]

function getProviderMeta(provider: CollectorProvider): ProviderMeta {
  return PROVIDERS.find((p) => p.id === provider) ?? PROVIDERS[0]
}

function MapClickCapture({
  onPick,
  onClearTarget,
}: {
  onPick: (lat: number, lon: number) => void
  onClearTarget: () => void
}) {
  useMapEvents({
    click: (event: LeafletMouseEvent) => {
      onPick(event.latlng.lat, event.latlng.lng)
    },
    contextmenu: (event: LeafletMouseEvent) => {
      event.originalEvent.preventDefault()
      onClearTarget()
    },
  })
  return null
}

function MapRecenter({ center, zoom }: { center: [number, number]; zoom: number }) {
  const map = useMap()
  useEffect(() => {
    map.setView(center, zoom, { animate: true })
  }, [center, zoom, map])
  return null
}

/**
 * Web-native multi-provider collector workflow.
 * Supports Google Street View (image synthesis), Mapillary (pre-captured imagery),
 * and KartaView (pre-captured imagery) as interchangeable sources.
 */
export default function CollectorPage() {
  const datasetPath = useStore((s) => s.datasetPath)
  const addToast = useStore((s) => s.addToast)
  const rescanDataset = useStore((s) => s.rescanDataset)
  const [collectorDatasetPath, setCollectorDatasetPath] = useState(() => datasetPath ?? '')

  const [provider, setProvider] = useState<CollectorProvider>('google')
  const [providersStatus, setProvidersStatus] = useState<CollectorProvidersStatus>({
    google: false,
    mapillary: false,
    kartaview: false,
  })
  const [providersStatusLoading, setProvidersStatusLoading] = useState(true)
  const [apiKeyInput, setApiKeyInput] = useState('')
  const [savingApiKey, setSavingApiKey] = useState(false)

  const [country, setCountry] = useState(DEFAULT_COUNTRY)
  const [city, setCity] = useState(DEFAULT_CITY)
  const [startStreet, setStartStreet] = useState('')
  const [endStreet, setEndStreet] = useState('')
  const [lastStreetEdited, setLastStreetEdited] = useState<MapPickTarget>('start')

  const [startLat, setStartLat] = useState('')
  const [startLon, setStartLon] = useState('')
  const [endLat, setEndLat] = useState('')
  const [endLon, setEndLon] = useState('')
  const [startPickedOnMap, setStartPickedOnMap] = useState(false)
  const [endPickedOnMap, setEndPickedOnMap] = useState(false)

  // Shared capture settings
  const [interval, setIntervalM] = useState('10')

  // Google-specific capture settings
  const [pitchMin, setPitchMin] = useState(String(DEFAULT_PITCH))
  const [pitchMax, setPitchMax] = useState(String(DEFAULT_PITCH))
  const [fovMin, setFovMin] = useState(String(DEFAULT_FOV))
  const [fovMax, setFovMax] = useState(String(DEFAULT_FOV))
  const [headingMin, setHeadingMin] = useState(String(DEFAULT_HEADING))
  const [headingMax, setHeadingMax] = useState(String(DEFAULT_HEADING))
  const [imageWidth, setImageWidth] = useState(String(DEFAULT_IMAGE_WIDTH))
  const [imageHeight, setImageHeight] = useState(String(DEFAULT_IMAGE_HEIGHT))
  const [imageScale, setImageScale] = useState<'1' | '2'>(String(DEFAULT_IMAGE_SCALE) as '1' | '2')

  // Mapillary-specific capture settings
  const [mlyRadius, setMlyRadius] = useState('10')
  const [mlyResolution, setMlyResolution] = useState<MapillaryResolution>('1024')
  const [mlyPano, setMlyPano] = useState<PanoFilter>('any')
  const [mlyStartDate, setMlyStartDate] = useState('')
  const [mlyEndDate, setMlyEndDate] = useState('')
  const [mlyMaxImages, setMlyMaxImages] = useState('0')

  // KartaView-specific capture settings
  const [kvRadius, setKvRadius] = useState('25')
  const [kvResolution, setKvResolution] = useState<KartaViewResolution>('large')
  const [kvDate, setKvDate] = useState('')
  const [kvMaxImages, setKvMaxImages] = useState('0')

  const [jobId, setJobId] = useState<string | null>(null)
  const [jobProgress, setJobProgress] = useState(0)
  const [jobMessage, setJobMessage] = useState('')
  const [jobDone, setJobDone] = useState(false)
  const [jobError, setJobError] = useState<string | null>(null)
  const [jobStopped, setJobStopped] = useState(false)
  const [jobImagesAdded, setJobImagesAdded] = useState(0)
  const [stoppingCollector, setStoppingCollector] = useState(false)
  const [testingShot, setTestingShot] = useState(false)
  const [testPreviewImages, setTestPreviewImages] = useState<TestPreviewImage[]>([])
  const [activeTestPreviewIndex, setActiveTestPreviewIndex] = useState(0)
  const [showTestPreviewModal, setShowTestPreviewModal] = useState(false)
  const [showCollectedImagesModal, setShowCollectedImagesModal] = useState(false)
  const [collectedImages, setCollectedImages] = useState<CollectedReviewImage[]>([])
  const [collectedRelPaths, setCollectedRelPaths] = useState<string[]>([])
  const [collectedImageIndex, setCollectedImageIndex] = useState(0)
  const [loadingCollectedImages, setLoadingCollectedImages] = useState(false)
  const [removingCollectedImage, setRemovingCollectedImage] = useState(false)
  const [confirmRemoveLastSplit, setConfirmRemoveLastSplit] = useState<string | null>(null)
  const [showTipsModal, setShowTipsModal] = useState(false)
  const [showApiKeyHelpModal, setShowApiKeyHelpModal] = useState(false)

  const [geocoding, setGeocoding] = useState(false)
  const [mapPickTarget, setMapPickTarget] = useState<MapPickTarget>('start')
  const [mapCenter, setMapCenter] = useState<[number, number]>(DEFAULT_MAP_CENTER)
  const [mapZoom, setMapZoom] = useState(DEFAULT_MAP_ZOOM)
  const [showRefresh, setShowRefresh] = useState(false)
  const doneNotifiedRef = useRef(false)
  const focusRequestSeqRef = useRef(0)

  const providerMeta = getProviderMeta(provider)

  const browseDatasetPath = useMemo(
    () => (typeof window !== 'undefined' ? window.ctl?.browseDatasetPath : undefined),
    [],
  )
  const canBrowse = Boolean(browseDatasetPath)

  const toNum = (v: string): number | null => {
    const n = Number(v)
    if (!Number.isFinite(n)) return null
    return n
  }

  const inRange = (value: number | null, min: number, max: number) =>
    value !== null && value >= min && value <= max

  const rangeClass = (ok: boolean) =>
    `input ${ok ? 'border-blue-500 focus:border-blue-500 focus:ring-blue-500' : 'border-red-500 focus:border-red-500 focus:ring-red-500'}`

  const startPoint = useMemo<[number, number] | null>(() => {
    const lat = toNum(startLat)
    const lon = toNum(startLon)
    if (lat === null || lon === null) return null
    return [lat, lon]
  }, [startLat, startLon])

  const endPoint = useMemo<[number, number] | null>(() => {
    const lat = toNum(endLat)
    const lon = toNum(endLon)
    if (lat === null || lon === null) return null
    return [lat, lon]
  }, [endLat, endLon])

  const pitchMinNum = toNum(pitchMin)
  const pitchMaxNum = toNum(pitchMax)
  const fovMinNum = toNum(fovMin)
  const fovMaxNum = toNum(fovMax)
  const headingMinNum = toNum(headingMin)
  const headingMaxNum = toNum(headingMax)
  const imageWidthNum = toNum(imageWidth)
  const imageHeightNum = toNum(imageHeight)
  const imageScaleNum = Number(imageScale)
  const imageScaleValue: 1 | 2 = imageScaleNum === 2 ? 2 : 1
  const intervalNum = toNum(interval)

  const isWholeInRange = (value: number | null, min: number, max: number) =>
    value !== null && Number.isInteger(value) && value >= min && value <= max

  // Google validation
  const pitchMinValid = inRange(pitchMinNum, -90, 90)
  const pitchMaxValid = inRange(pitchMaxNum, -90, 90)
  const fovMinValid = inRange(fovMinNum, 10, 120)
  const fovMaxValid = inRange(fovMaxNum, 10, 120)
  const headingMinValid = inRange(headingMinNum, 0, 360)
  const headingMaxValid = inRange(headingMaxNum, 0, 360)
  const imageWidthValid = isWholeInRange(imageWidthNum, 1, 640)
  const imageHeightValid = isWholeInRange(imageHeightNum, 1, 640)
  const imageScaleValid = imageScaleNum === 1 || imageScaleNum === 2
  const intervalValid = intervalNum !== null && intervalNum > 0
  const googleCaptureValid =
    pitchMinValid &&
    pitchMaxValid &&
    fovMinValid &&
    fovMaxValid &&
    headingMinValid &&
    headingMaxValid &&
    imageWidthValid &&
    imageHeightValid &&
    imageScaleValid &&
    intervalValid

  // Mapillary validation
  const mlyRadiusNum = toNum(mlyRadius)
  const mlyMaxImagesNum = toNum(mlyMaxImages)
  const mlyRadiusValid = inRange(mlyRadiusNum, 1, 25)
  const mlyMaxImagesValid = mlyMaxImagesNum !== null && mlyMaxImagesNum >= 0
  const mapillaryCaptureValid = mlyRadiusValid && mlyMaxImagesValid && intervalValid

  // KartaView validation
  const kvRadiusNum = toNum(kvRadius)
  const kvMaxImagesNum = toNum(kvMaxImages)
  const kvRadiusValid = inRange(kvRadiusNum, 1, 5000)
  const kvMaxImagesValid = kvMaxImagesNum !== null && kvMaxImagesNum >= 0
  const kartaviewCaptureValid = kvRadiusValid && kvMaxImagesValid && intervalValid

  const captureSettingsValid =
    provider === 'google'
      ? googleCaptureValid
      : provider === 'mapillary'
      ? mapillaryCaptureValid
      : kartaviewCaptureValid

  const coordsReady = Boolean(startPoint && endPoint)

  const collectorRunning = jobId !== null && !jobDone
  const targetPath = collectorDatasetPath.trim()

  const normalizePath = (p: string): string =>
    p
      .trim()
      .replace(/\\+/g, '/')
      .replace(/\/+$/g, '')
      .toLowerCase()

  const targetMatchesLoadedDataset = Boolean(
    targetPath && datasetPath && normalizePath(targetPath) === normalizePath(datasetPath),
  )

  const providerKeyPresent =
    provider === 'google'
      ? providersStatus.google
      : provider === 'mapillary'
      ? providersStatus.mapillary
      : providersStatus.kartaview
  const providerReady = providerMeta.keyRequired ? providerKeyPresent : true

  const canStart =
    Boolean(targetPath) &&
    providerReady &&
    coordsReady &&
    captureSettingsValid &&
    !collectorRunning

  const activeTestPreviewImage =
    testPreviewImages.length > 0
      ? testPreviewImages[Math.max(0, Math.min(activeTestPreviewIndex, testPreviewImages.length - 1))]
      : null

  const currentCollectedImage =
    collectedImages.length > 0
      ? collectedImages[Math.max(0, Math.min(collectedImageIndex, collectedImages.length - 1))]
      : null

  const collectedSplitCounts = useMemo(() => {
    const counts = new Map<string, number>()
    for (const item of collectedImages) {
      if (!item.split) continue
      counts.set(item.split, (counts.get(item.split) ?? 0) + 1)
    }
    return counts
  }, [collectedImages])

  const distinctCollectedSplits = collectedSplitCounts.size

  const datasetHint = useMemo(() => {
    if (targetPath) return targetPath
    return 'No dataset target selected yet.'
  }, [targetPath])

  useEffect(() => {
    setProvidersStatusLoading(true)
    void api
      .getCollectorProvidersStatus()
      .then((s) => setProvidersStatus(s))
      .catch((e: unknown) => {
        addToast(
          (e as { friendlyMessage?: string })?.friendlyMessage ??
            'Failed to read collector provider status.',
          'error',
        )
      })
      .finally(() => setProvidersStatusLoading(false))
  }, [addToast])

  // Reset the input whenever the active provider changes so the user
  // doesn't accidentally paste a Google key while editing the Mapillary one.
  useEffect(() => {
    setApiKeyInput('')
  }, [provider])

  useEffect(() => {
    if (!jobId || jobDone) return
    const timer = window.setInterval(() => {
      void api.getCollectorJobStatus(jobId)
        .then((s) => {
          setJobProgress(Math.max(0, Math.min(1, Number(s.progress) || 0)))
          setJobMessage(s.message || '')
          setJobImagesAdded(Math.max(0, Number(s.images_added) || 0))
          setCollectedRelPaths(Array.isArray(s.collected_rel_paths) ? s.collected_rel_paths : [])
          if (s.done) {
            setJobDone(true)
            setJobError(s.error ?? null)
            setJobStopped(Boolean(s.stopped))
            setStoppingCollector(false)
            if (!doneNotifiedRef.current) {
              doneNotifiedRef.current = true
              if (s.stopped) {
                addToast('Collector stopped by user.', 'warning', 4000)
              } else if (s.error) {
                addToast(s.error || 'Collector failed.', 'error', 9000)
              } else if ((Number(s.images_added) || 0) > 0) {
                addToast(`${s.images_added} new image(s) collected.`, 'success', 5000)
                setShowRefresh(true)
              } else {
                addToast('Collector completed with no new images.', 'warning', 4500)
              }
            }
          }
        })
        .catch((e: unknown) => {
          setJobDone(true)
          setJobError((e as { friendlyMessage?: string })?.friendlyMessage ?? String(e))
          setStoppingCollector(false)
          if (!doneNotifiedRef.current) {
            doneNotifiedRef.current = true
            addToast((e as { friendlyMessage?: string })?.friendlyMessage ?? 'Collector status polling failed.', 'error')
          }
        })
    }, 900)

    return () => window.clearInterval(timer)
  }, [addToast, jobDone, jobId])

  useEffect(() => {
    return () => {
      testPreviewImages.forEach((item) => URL.revokeObjectURL(item.url))
    }
  }, [testPreviewImages])

  useEffect(() => {
    if (!showCollectedImagesModal) return

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'ArrowRight') {
        event.preventDefault()
        setCollectedImageIndex((prev) => {
          if (collectedImages.length <= 1) return 0
          return prev >= collectedImages.length - 1 ? 0 : prev + 1
        })
      } else if (event.key === 'ArrowLeft') {
        event.preventDefault()
        setCollectedImageIndex((prev) => {
          if (collectedImages.length <= 1) return 0
          return prev <= 0 ? collectedImages.length - 1 : prev - 1
        })
      }
    }

    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [showCollectedImagesModal, collectedImages.length])

  const applyPickedMapPoint = (lat: number, lon: number) => {
    const latText = lat.toFixed(6)
    const lonText = lon.toFixed(6)
    setMapCenter([lat, lon])
    setMapZoom(15)
    if (mapPickTarget === 'start') {
      setStartLat(latText)
      setStartLon(lonText)
      setStartPickedOnMap(true)
      addToast('Start point selected.', 'success', 1700)
      return
    }
    setEndLat(latText)
    setEndLon(lonText)
    setEndPickedOnMap(true)
    addToast('End point selected.', 'success', 1600)
  }

  const clearPickedMapTarget = () => {
    if (mapPickTarget === 'start') {
      setStartLat('')
      setStartLon('')
      setStartPickedOnMap(false)
      addToast('Start point cleared.', 'warning', 1400)
      return
    }

    setEndLat('')
    setEndLon('')
    setEndPickedOnMap(false)
    addToast('End point cleared.', 'warning', 1400)
  }

  useEffect(() => {
    const countryText = country.trim()
    const cityText = city.trim()
    const startStreetText = startStreet.trim()
    const endStreetText = endStreet.trim()
    const streetText =
      lastStreetEdited === 'start'
        ? (startStreetText || endStreetText)
        : (endStreetText || startStreetText)

    if (!countryText && !cityText && !streetText) {
      setMapCenter(DEFAULT_MAP_CENTER)
      setMapZoom(DEFAULT_MAP_ZOOM)
      return
    }

    let nextZoom = 13
    const payload: { country?: string; city?: string; street?: string } = {}
    if (countryText) payload.country = countryText
    if (cityText) payload.city = cityText
    if (streetText) payload.street = streetText

    if (streetText) {
      nextZoom = 15
    } else if (cityText) {
      nextZoom = 12
    } else {
      nextZoom = 6
    }

    const requestId = ++focusRequestSeqRef.current
    const timer = window.setTimeout(() => {
      void api
        .focusCollectorCity(payload)
        .then((centered) => {
          if (focusRequestSeqRef.current !== requestId) return
          setMapCenter([centered.lat, centered.lon])
          setMapZoom(nextZoom)
        })
        .catch(() => {
          // Ignore live-focus failures while user is still typing.
        })
    }, 450)

    return () => window.clearTimeout(timer)
  }, [country, city, startStreet, endStreet, lastStreetEdited])

  const fillCoordinatesFromStreetNames = async () => {
    if (!startStreet.trim() || !endStreet.trim()) {
      addToast('Enter both start and end street names first.', 'warning')
      return
    }

    try {
      setGeocoding(true)
      const g = await api.geocodeCollectorRoute({
        country,
        city,
        start_street: startStreet,
        end_street: endStreet,
      })
      setStartLat(g.start_lat.toFixed(6))
      setStartLon(g.start_lon.toFixed(6))
      setEndLat(g.end_lat.toFixed(6))
      setEndLon(g.end_lon.toFixed(6))
      setStartPickedOnMap(false)
      setEndPickedOnMap(false)
      setMapCenter([(g.start_lat + g.end_lat) / 2, (g.start_lon + g.end_lon) / 2])
      setMapZoom(14)
      addToast('Street names converted to coordinates.', 'success', 1800)
    } catch (e: unknown) {
      addToast((e as { friendlyMessage?: string })?.friendlyMessage ?? String(e), 'error')
    } finally {
      setGeocoding(false)
    }
  }

  const buildProviderTestPayload = (lat: number, lon: number, pitch: number, fov: number, heading: number) => {
    const base = {
      provider,
      lat,
      lon,
      image_width: imageWidthNum ?? DEFAULT_IMAGE_WIDTH,
      image_height: imageHeightNum ?? DEFAULT_IMAGE_HEIGHT,
      scale: imageScaleValue,
      pitch_min: pitch,
      pitch_max: pitch,
      fov_min: fov,
      fov_max: fov,
      heading_min: heading,
      heading_max: heading,
    }
    if (provider === 'mapillary') {
      return {
        ...base,
        mapillary: {
          radius: mlyRadiusNum ?? 10,
          resolution: mlyResolution,
          is_pano: mlyPano === 'any' ? null : mlyPano === 'pano',
          start_captured_at: mlyStartDate.trim() || null,
          end_captured_at: mlyEndDate.trim() || null,
          max_images: mlyMaxImagesNum ?? 0,
        },
      }
    }
    if (provider === 'kartaview') {
      return {
        ...base,
        kartaview: {
          radius: kvRadiusNum ?? 25,
          resolution: kvResolution,
          date: kvDate.trim() || null,
          max_images: kvMaxImagesNum ?? 0,
        },
      }
    }
    return base
  }

  const testSingleImage = async () => {
    if (providerMeta.keyRequired && !providerKeyPresent) {
      addToast(`Save your ${providerMeta.keyLabel} first.`, 'warning')
      return
    }
    if (!captureSettingsValid) {
      addToast('Fix invalid capture settings before testing.', 'warning')
      return
    }
    if (!coordsReady || !startPoint || !endPoint) {
      addToast('Set both start and end coordinates first, then run test preview.', 'warning')
      return
    }

    const randomIntBetween = (a: number, b: number): number => {
      const low = Math.min(a, b)
      const high = Math.max(a, b)
      if (low === high) return Math.round(low)
      return Math.round(low + Math.random() * (high - low))
    }

    try {
      setTestingShot(true)
      const [startLatNum, startLonNum] = startPoint
      const [endLatNum, endLonNum] = endPoint

      const previewCount = provider === 'google' ? TEST_PREVIEW_COUNT : 3

      const requests = Array.from({ length: previewCount }, async (_unused, index) => {
        const t = Math.random()
        const lat = startLatNum + (endLatNum - startLatNum) * t
        const lon = startLonNum + (endLonNum - startLonNum) * t
        const pitch = randomIntBetween(pitchMinNum ?? DEFAULT_PITCH, pitchMaxNum ?? DEFAULT_PITCH)
        const fov = randomIntBetween(fovMinNum ?? DEFAULT_FOV, fovMaxNum ?? DEFAULT_FOV)
        const heading = randomIntBetween(headingMinNum ?? DEFAULT_HEADING, headingMaxNum ?? DEFAULT_HEADING)

        const blob = await api.testCollectorShot(
          buildProviderTestPayload(lat, lon, pitch, fov, heading),
        )

        return {
          id: `${Date.now()}-${index}-${Math.random().toString(36).slice(2, 8)}`,
          url: URL.createObjectURL(blob),
          lat,
          lon,
          pitch,
          fov,
          heading,
          provider,
        } as TestPreviewImage
      })

      const results = await Promise.allSettled(requests)
      const successItems: TestPreviewImage[] = []
      for (const result of results) {
        if (result.status === 'fulfilled') {
          successItems.push(result.value)
        }
      }

      if (!successItems.length) {
        addToast('Test preview failed for all images.', 'error')
        return
      }

      setTestPreviewImages((prev) => {
        prev.forEach((item) => URL.revokeObjectURL(item.url))
        return successItems
      })
      setActiveTestPreviewIndex(0)

      const failedCount = results.length - successItems.length
      if (failedCount > 0) {
        addToast(`Loaded ${successItems.length} preview image(s), ${failedCount} failed.`, 'warning', 2400)
      } else {
        addToast(`Loaded ${successItems.length} test preview image(s).`, 'success', 1800)
      }
    } catch (e: unknown) {
      addToast((e as { friendlyMessage?: string })?.friendlyMessage ?? String(e), 'error')
    } finally {
      setTestingShot(false)
    }
  }

  const openCollectedImagesViewer = async () => {
    if (!targetMatchesLoadedDataset) {
      addToast('Load this target dataset in annotator first to review collected images.', 'warning')
      return
    }
    if (!jobDone || jobError || jobImagesAdded <= 0) {
      addToast('No collected images available to review yet.', 'warning')
      return
    }

    const normalizeRelPath = (p: string): string =>
      p.replace(/\\+/g, '/').replace(/^\.\//, '').toLowerCase()

    const inferSplitFromRelPath = (relPath: string): string | null => {
      const normalized = normalizeRelPath(relPath)
      const first = normalized.split('/')[0]
      if (first === 'train' || first === 'test' || first === 'val' || first === 'validation') {
        return first
      }
      return null
    }

    const requestedPaths = Array.from(
      new Set((collectedRelPaths || []).map((p) => normalizeRelPath(String(p || ''))).filter(Boolean)),
    )
    if (!requestedPaths.length) {
      addToast('Collector did not return tracked collected image paths for this run.', 'warning')
      return
    }

    try {
      setLoadingCollectedImages(true)

      const rescan = await api.rescanDataset()
      if (!rescan.success) {
        addToast(rescan.message || 'Failed to refresh dataset before opening collected images.', 'error')
        return
      }

      const images = await api.listImages()
      if (!images.length) {
        addToast('No images found in dataset.', 'warning')
        return
      }

      const imageByRelPath = new Map(
        images.map((img) => [normalizeRelPath(img.rel_path), img] as const),
      )
      const selected: CollectedReviewImage[] = []
      for (const relPath of requestedPaths) {
        const img = imageByRelPath.get(relPath)
        if (!img) continue
        selected.push({
          id: img.id,
          filename: img.filename,
          relPath: img.rel_path,
          split: inferSplitFromRelPath(img.rel_path),
        })
      }

      if (!selected.length) {
        addToast('No tracked collected images found in currently loaded dataset.', 'warning')
        return
      }

      setCollectedImages(selected)
      setCollectedImageIndex(0)
      setConfirmRemoveLastSplit(null)
      setShowCollectedImagesModal(true)
    } catch (e: unknown) {
      addToast((e as { friendlyMessage?: string })?.friendlyMessage ?? String(e), 'error')
    } finally {
      setLoadingCollectedImages(false)
    }
  }

  const removeCurrentCollectedImage = async () => {
    if (!currentCollectedImage) return

    const normalizeRelPath = (p: string): string =>
      p.replace(/\\+/g, '/').replace(/^\.\//, '').toLowerCase()

    const currentSplit = currentCollectedImage.split
    if (currentSplit && distinctCollectedSplits >= 2) {
      const remainingInSplit = collectedSplitCounts.get(currentSplit) ?? 0
      const alreadyConfirmed = confirmRemoveLastSplit === currentSplit
      if (remainingInSplit <= 1 && !alreadyConfirmed) {
        setConfirmRemoveLastSplit(currentSplit)
        addToast(
          `This is the last image in split "${currentSplit}". Click remove again to confirm this deletion.`,
          'warning',
          4500,
        )
        return
      }
    }

    try {
      setRemovingCollectedImage(true)
      setConfirmRemoveLastSplit(null)
      const removingRelPath = currentCollectedImage.relPath
      const removingName = currentCollectedImage.filename

      const response = await api.deleteImage(currentCollectedImage.id)
      addToast(response.message || `Removed ${removingName}.`, 'success', 1800)
      setCollectedRelPaths((prev) =>
        prev.filter((p) => normalizeRelPath(p) !== normalizeRelPath(removingRelPath)),
      )

      const remainingRelPaths = collectedImages
        .filter((item) => item.relPath !== removingRelPath)
        .map((item) => item.relPath)

      if (!remainingRelPaths.length) {
        setCollectedImages([])
        setCollectedImageIndex(0)
        setShowCollectedImagesModal(false)
        await rescanDataset()
        return
      }

      const refreshed = await api.listImages()
      const remapped: CollectedReviewImage[] = []
      for (const relPath of remainingRelPaths) {
        const found = refreshed.find((item) => item.rel_path === relPath)
        if (!found) continue
        remapped.push({
          id: found.id,
          filename: found.filename,
          relPath: found.rel_path,
          split: (() => {
            const normalized = normalizeRelPath(found.rel_path)
            const first = normalized.split('/')[0]
            if (first === 'train' || first === 'test' || first === 'val' || first === 'validation') {
              return first
            }
            return null
          })(),
        })
      }

      if (!remapped.length) {
        setCollectedImages([])
        setCollectedImageIndex(0)
        setShowCollectedImagesModal(false)
      } else {
        setCollectedImages(remapped)
        setCollectedImageIndex((prev) => Math.min(prev, remapped.length - 1))
      }

      await rescanDataset()
    } catch (e: unknown) {
      addToast((e as { friendlyMessage?: string })?.friendlyMessage ?? String(e), 'error')
    } finally {
      setRemovingCollectedImage(false)
    }
  }

  const saveCurrentApiKey = async () => {
    const trimmed = apiKeyInput.trim()
    if (!trimmed && providerMeta.keyRequired) {
      addToast(`Paste a ${providerMeta.keyLabel} first.`, 'warning')
      return
    }
    try {
      setSavingApiKey(true)
      const res = await api.setCollectorApiKey(trimmed, provider)
      if (!res.success) {
        addToast(res.message || 'Failed to save API key.', 'error')
        return
      }
      setProvidersStatus((prev) => ({ ...prev, [provider]: Boolean(trimmed) }))
      setApiKeyInput('')
      addToast(
        trimmed
          ? `${providerMeta.short} API key saved.`
          : `${providerMeta.short} API key cleared.`,
        'success',
        2000,
      )
    } catch (e: unknown) {
      addToast((e as { friendlyMessage?: string })?.friendlyMessage ?? String(e), 'error')
    } finally {
      setSavingApiKey(false)
    }
  }

  const startCollection = async () => {
    if (!targetPath) {
      addToast('Select a dataset target path first.', 'warning')
      return
    }
    if (providerMeta.keyRequired && !providerKeyPresent) {
      addToast(`Save your ${providerMeta.keyLabel} first.`, 'warning')
      return
    }
    if (!captureSettingsValid) {
      addToast('Fix invalid capture/image settings before starting.', 'warning')
      return
    }

    const common = {
      provider,
      dataset_path: targetPath,
      start_lat: toNum(startLat)!,
      start_lon: toNum(startLon)!,
      end_lat: toNum(endLat)!,
      end_lon: toNum(endLon)!,
      interval: intervalNum ?? 10,
    }

    const payload =
      provider === 'google'
        ? {
            ...common,
            pitch_min: toNum(pitchMin) ?? DEFAULT_PITCH,
            pitch_max: toNum(pitchMax) ?? DEFAULT_PITCH,
            fov_min: toNum(fovMin) ?? DEFAULT_FOV,
            fov_max: toNum(fovMax) ?? DEFAULT_FOV,
            heading_min: toNum(headingMin) ?? DEFAULT_HEADING,
            heading_max: toNum(headingMax) ?? DEFAULT_HEADING,
            image_width: imageWidthNum ?? DEFAULT_IMAGE_WIDTH,
            image_height: imageHeightNum ?? DEFAULT_IMAGE_HEIGHT,
            scale: imageScaleValue,
          }
        : provider === 'mapillary'
        ? {
            ...common,
            mapillary: {
              radius: mlyRadiusNum ?? 10,
              resolution: mlyResolution,
              is_pano: mlyPano === 'any' ? null : mlyPano === 'pano',
              start_captured_at: mlyStartDate.trim() || null,
              end_captured_at: mlyEndDate.trim() || null,
              max_images: mlyMaxImagesNum ?? 0,
            },
          }
        : {
            ...common,
            kartaview: {
              radius: kvRadiusNum ?? 25,
              resolution: kvResolution,
              date: kvDate.trim() || null,
              max_images: kvMaxImagesNum ?? 0,
            },
          }

    try {
      doneNotifiedRef.current = false
      setShowRefresh(false)
      setJobDone(false)
      setJobError(null)
      setJobStopped(false)
      setJobProgress(0)
      setJobMessage('Queued…')
      setJobImagesAdded(0)
      setCollectedRelPaths([])
      setStoppingCollector(false)
      const r = await api.startCollectorJob(payload)
      setJobId(r.job_id)
      addToast(`${providerMeta.short} collector job started.`, 'success', 1800)
    } catch (e: unknown) {
      addToast((e as { friendlyMessage?: string })?.friendlyMessage ?? String(e), 'error')
    }
  }

  // -------------------------------------------------------------- UI helpers

  const ProviderTab = ({ p }: { p: ProviderMeta }) => {
    const active = p.id === provider
    const configured =
      p.id === 'google'
        ? providersStatus.google
        : p.id === 'mapillary'
        ? providersStatus.mapillary
        : providersStatus.kartaview
    const dotColor = configured
      ? 'bg-green-400'
      : p.keyRequired
      ? 'bg-amber-400'
      : 'bg-gray-400'
    const dotRing = configured
      ? 'ring-green-400/40'
      : p.keyRequired
      ? 'ring-amber-400/40'
      : 'ring-gray-400/40'
    const statusLabel = configured
      ? 'configured'
      : p.keyRequired
      ? 'key needed'
      : 'public access'
    return (
      <button
        type="button"
        onClick={() => setProvider(p.id)}
        disabled={collectorRunning}
        className={`relative flex-1 px-3 py-2 text-xs font-medium rounded-md transition-colors border ${
          active
            ? 'bg-blue-600/80 border-blue-400 text-white shadow-sm'
            : 'bg-gray-800/40 border-gray-700 text-gray-300 hover:bg-gray-700/60 hover:text-white'
        } ${collectorRunning ? 'opacity-60 cursor-not-allowed' : ''}`}
        title={`${p.label} — ${statusLabel}. ${p.blurb}`}
        aria-label={`${p.label}, ${statusLabel}`}
      >
        <span className="inline-flex items-center gap-1.5">
          <span
            className={`h-2 w-2 rounded-full ring-2 ${dotColor} ${dotRing}`}
            aria-hidden="true"
          />
          <span>{p.label}</span>
        </span>
      </button>
    )
  }

  return (
    <div className="h-full overflow-y-auto bg-gray-900 text-gray-200">
      <div className="max-w-6xl mx-auto px-4 py-6 space-y-4">
        <div className="flex items-center gap-3">
          <Link to="/annotate" className="btn-secondary text-sm py-1.5 px-3">
            ← Annotator
          </Link>
          <Link to="/setup" className="btn-ghost text-sm text-gray-500 py-1.5 px-2">
            Setup
          </Link>
        </div>

        <div>
          <h1 className="text-2xl font-bold text-gray-50">Street-view collector</h1>
          <div className="flex items-start gap-4 mt-1.5">
            <p className="flex-1 text-sm text-gray-400 leading-relaxed">
              Capture street-level imagery on your route and enrich your dataset. Choose between
              Google Street View, Mapillary, and KartaView — the workflow adapts to the selected source.
            </p>
            <button
              type="button"
              className="btn-ghost h-7 px-2 rounded border border-gray-600 text-xs text-gray-300 whitespace-nowrap"
              onClick={() => setShowTipsModal(true)}
              title="Collection tips"
              aria-label="Show collection tips"
            >
              💡 Tips
            </button>
          </div>
        </div>

        {providersStatusLoading ? (
          <div className="rounded-lg border border-gray-700 bg-gray-800/60 p-5 space-y-2 text-sm">
            <h2 className="font-semibold text-gray-200">Checking collector setup</h2>
            <p className="text-gray-400">Verifying API credentials for each supported provider.</p>
          </div>
        ) : (
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-4 items-stretch">
            {/* ───── Collector setup ──────────────────────────────── */}
            <div className="rounded-lg border border-gray-700 bg-gray-800/60 p-4 space-y-3 text-sm h-full min-h-[320px]">
              <div className="flex items-center justify-between gap-3">
                <h2 className="font-semibold text-gray-200">Collector setup</h2>
                <button
                  type="button"
                  className="btn-ghost h-7 w-7 rounded-full border border-gray-600 text-xs text-gray-300"
                  onClick={() => setShowApiKeyHelpModal(true)}
                  title={`How to get a ${providerMeta.short} key`}
                  aria-label="Show API key help"
                >
                  i
                </button>
              </div>
              <p className="text-gray-400">
                Pick an image source, configure its credentials, and choose a dataset target.
              </p>

              {/* Provider selector */}
              <div className="rounded-md border border-gray-700 bg-gray-900/50 p-3 space-y-2">
                <p className="text-xs text-gray-300 font-semibold">Image source</p>
                <div className="flex flex-wrap gap-1.5">
                  {PROVIDERS.map((p) => (
                    <ProviderTab key={p.id} p={p} />
                  ))}
                </div>
                <p className="text-[11px] text-gray-400 leading-relaxed">{providerMeta.blurb}</p>
              </div>

              {/* API key panel (per provider) */}
              <div className="rounded-md border border-gray-700 bg-gray-900/50 p-3 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <p className="text-xs text-gray-300 font-semibold">
                    {providerMeta.keyLabel}{' '}
                    <span
                      className={`ml-1 inline-flex items-center rounded-full px-1.5 py-0.5 text-[10px] ${
                        providerKeyPresent
                          ? 'bg-green-500/20 text-green-300 border border-green-600/50'
                          : providerMeta.keyRequired
                          ? 'bg-amber-500/20 text-amber-300 border border-amber-600/50'
                          : 'bg-gray-500/20 text-gray-300 border border-gray-600/60'
                      }`}
                    >
                      {providerKeyPresent
                        ? 'configured'
                        : providerMeta.keyRequired
                        ? 'missing'
                        : 'optional'}
                    </span>
                  </p>
                  <a
                    href={providerMeta.keyDocsUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-[11px] text-blue-400 hover:text-blue-300 underline"
                  >
                    Get a key ↗
                  </a>
                </div>
                <p className="text-xs text-gray-400">
                  {providerMeta.keyRequired
                    ? 'Required to contact the provider. Change only if you need a different project key.'
                    : 'Optional – required for authenticated endpoints only. Leave blank for public access.'}
                </p>
                <div className="flex flex-wrap items-center gap-2">
                  <input
                    type="password"
                    className="input flex-1 min-w-[230px] font-mono text-xs"
                    value={apiKeyInput}
                    onChange={(e) => setApiKeyInput(e.target.value)}
                    placeholder={providerMeta.keyPlaceholder}
                  />
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={savingApiKey || (providerMeta.keyRequired && !apiKeyInput.trim())}
                    onClick={() => void saveCurrentApiKey()}
                  >
                    {savingApiKey ? 'Saving…' : apiKeyInput.trim() ? 'Save key' : 'Clear key'}
                  </button>
                </div>
                {providerMeta.keyRequired && !providerKeyPresent && (
                  <p className="text-[11px] text-amber-300">
                    {providerMeta.short} requests will be rejected until a key is saved.
                  </p>
                )}
              </div>

              {/* Dataset target */}
              <div className="rounded-md border border-gray-700 bg-gray-900/50 p-3 space-y-2.5">
                <p className="text-xs text-gray-300 font-semibold">Dataset target settings</p>
                <p className="text-gray-400 text-xs">Choose where new collected images will be written.</p>
                <div className="grid grid-cols-[minmax(0,1fr)_auto] gap-2">
                  <div className="space-y-2 flex flex-col">
                    <input
                      type="text"
                      className="input w-full min-w-0 font-mono text-xs"
                      placeholder="Absolute dataset path"
                      value={collectorDatasetPath}
                      onChange={(e) => setCollectorDatasetPath(e.target.value)}
                      spellCheck={false}
                      autoComplete="off"
                    />
                    <p className="text-xs text-gray-500 break-all">Target: {datasetHint}</p>
                    <p className="text-xs text-gray-500 break-all">Loaded in annotator: {datasetPath ?? 'none'}</p>
                  </div>
                  <div className="space-y-2 flex flex-col">
                    <button
                      type="button"
                      className={`btn-secondary ${canBrowse ? '' : 'cursor-not-allowed opacity-50'}`}
                      disabled={!canBrowse}
                      onClick={async () => {
                        if (!browseDatasetPath) return
                        try {
                          const picked = await browseDatasetPath()
                          if (picked) setCollectorDatasetPath(picked)
                        } catch {
                          addToast('Could not open dataset folder picker.', 'error')
                        }
                      }}
                      title={canBrowse ? 'Open folder picker' : 'Folder picker available in desktop mode'}
                    >
                      📁 Browse
                    </button>
                    <button
                      type="button"
                      className="btn-ghost text-xs"
                      disabled={!datasetPath}
                      onClick={() => {
                        if (datasetPath) setCollectorDatasetPath(datasetPath)
                      }}
                    >
                      Use loaded dataset
                    </button>
                  </div>
                </div>
              </div>
            </div>

            {/* ───── Capture settings (adapts per provider) ───────── */}
            <div className="rounded-lg border border-gray-700 bg-gray-800/60 p-4 space-y-3 text-sm h-full min-h-[320px]">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-semibold text-gray-200">Capture settings</h2>
                <span className="rounded border border-gray-600 bg-gray-900/60 px-2 py-0.5 text-[11px] text-gray-300">
                  {providerMeta.short}
                </span>
              </div>

              {/* Shared: Interval */}
              <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                <p className="text-xs font-semibold text-gray-200">Sampling interval (meters)</p>
                <p className="text-[11px] text-gray-400">
                  Distance between consecutive sampling points along the route.
                </p>
                <input
                  className={rangeClass(intervalValid)}
                  type="number"
                  min={1}
                  value={interval}
                  onChange={(e) => setIntervalM(e.target.value)}
                  placeholder="e.g. 10"
                />
              </div>

              {provider === 'google' && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                    <p className="text-xs font-semibold text-gray-200">Pitch range (degrees)</p>
                    <p className="text-[11px] text-gray-400">Camera up/down angle. Bounds: -90 to 90.</p>
                    <div className="grid grid-cols-2 gap-2">
                      <input className={rangeClass(pitchMinValid)} type="number" value={pitchMin} onChange={(e) => setPitchMin(e.target.value)} placeholder="Lower" />
                      <input className={rangeClass(pitchMaxValid)} type="number" value={pitchMax} onChange={(e) => setPitchMax(e.target.value)} placeholder="Upper" />
                    </div>
                  </div>

                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                    <p className="text-xs font-semibold text-gray-200">FOV range (degrees)</p>
                    <p className="text-[11px] text-gray-400">Field of view bounds: 10 to 120.</p>
                    <div className="grid grid-cols-2 gap-2">
                      <input className={rangeClass(fovMinValid)} type="number" value={fovMin} onChange={(e) => setFovMin(e.target.value)} placeholder="Lower" />
                      <input className={rangeClass(fovMaxValid)} type="number" value={fovMax} onChange={(e) => setFovMax(e.target.value)} placeholder="Upper" />
                    </div>
                  </div>

                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                    <p className="text-xs font-semibold text-gray-200">Heading range (degrees)</p>
                    <p className="text-[11px] text-gray-400">Direction bounds: 0 to 360.</p>
                    <div className="grid grid-cols-2 gap-2">
                      <input className={rangeClass(headingMinValid)} type="number" value={headingMin} onChange={(e) => setHeadingMin(e.target.value)} placeholder="Lower" />
                      <input className={rangeClass(headingMaxValid)} type="number" value={headingMax} onChange={(e) => setHeadingMax(e.target.value)} placeholder="Upper" />
                    </div>
                  </div>

                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                    <p className="text-xs font-semibold text-gray-200">Image size and scale</p>
                    <p className="text-[11px] text-gray-400">Max 640 x 640. Scale 2 doubles the effective output.</p>
                    <div className="grid grid-cols-3 gap-2">
                      <input
                        className={rangeClass(imageWidthValid)}
                        type="number"
                        min={1}
                        max={640}
                        step={1}
                        value={imageWidth}
                        onChange={(e) => setImageWidth(e.target.value)}
                        placeholder="Width"
                      />
                      <input
                        className={rangeClass(imageHeightValid)}
                        type="number"
                        min={1}
                        max={640}
                        step={1}
                        value={imageHeight}
                        onChange={(e) => setImageHeight(e.target.value)}
                        placeholder="Height"
                      />
                      <select
                        className={rangeClass(imageScaleValid)}
                        value={imageScale}
                        onChange={(e) => setImageScale(e.target.value as '1' | '2')}
                      >
                        <option value="1">Scale 1</option>
                        <option value="2">Scale 2</option>
                      </select>
                    </div>
                  </div>
                </div>
              )}

              {provider === 'mapillary' && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                    <p className="text-xs font-semibold text-gray-200">Search radius (meters)</p>
                    <p className="text-[11px] text-gray-400">
                      Max accepted by Mapillary is 25. Larger values are clamped server-side.
                    </p>
                    <input
                      className={rangeClass(mlyRadiusValid)}
                      type="number"
                      min={1}
                      max={25}
                      step={1}
                      value={mlyRadius}
                      onChange={(e) => setMlyRadius(e.target.value)}
                      placeholder="e.g. 10"
                    />
                  </div>

                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                    <p className="text-xs font-semibold text-gray-200">Thumbnail resolution</p>
                    <p className="text-[11px] text-gray-400">
                      Larger thumbnails consume more quota and take longer to download.
                    </p>
                    <select
                      className="input"
                      value={mlyResolution}
                      onChange={(e) => setMlyResolution(e.target.value as MapillaryResolution)}
                    >
                      <option value="256">256 px</option>
                      <option value="1024">1024 px</option>
                      <option value="2048">2048 px</option>
                      <option value="original">Original</option>
                    </select>
                  </div>

                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                    <p className="text-xs font-semibold text-gray-200">Panorama filter</p>
                    <p className="text-[11px] text-gray-400">Restrict to panoramic or flat imagery.</p>
                    <select
                      className="input"
                      value={mlyPano}
                      onChange={(e) => setMlyPano(e.target.value as PanoFilter)}
                    >
                      <option value="any">Any (panoramas + flat)</option>
                      <option value="flat">Flat only</option>
                      <option value="pano">Panoramic only</option>
                    </select>
                  </div>

                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                    <p className="text-xs font-semibold text-gray-200">Max images (0 = unlimited)</p>
                    <p className="text-[11px] text-gray-400">Stop after this many collected images.</p>
                    <input
                      className={rangeClass(mlyMaxImagesValid)}
                      type="number"
                      min={0}
                      step={1}
                      value={mlyMaxImages}
                      onChange={(e) => setMlyMaxImages(e.target.value)}
                      placeholder="e.g. 50"
                    />
                  </div>

                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1 md:col-span-2">
                    <p className="text-xs font-semibold text-gray-200">Capture date range (optional)</p>
                    <p className="text-[11px] text-gray-400">
                      ISO-8601 timestamps, e.g. 2022-08-16T16:42:46Z. Leave blank to accept any date.
                    </p>
                    <div className="grid grid-cols-2 gap-2">
                      <input
                        className="input font-mono text-xs"
                        type="text"
                        value={mlyStartDate}
                        onChange={(e) => setMlyStartDate(e.target.value)}
                        placeholder="Start (start_captured_at)"
                      />
                      <input
                        className="input font-mono text-xs"
                        type="text"
                        value={mlyEndDate}
                        onChange={(e) => setMlyEndDate(e.target.value)}
                        placeholder="End (end_captured_at)"
                      />
                    </div>
                  </div>
                </div>
              )}

              {provider === 'kartaview' && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                    <p className="text-xs font-semibold text-gray-200">Search radius (meters)</p>
                    <p className="text-[11px] text-gray-400">
                      How far from each sampled point to look for KartaView imagery.
                    </p>
                    <input
                      className={rangeClass(kvRadiusValid)}
                      type="number"
                      min={1}
                      max={5000}
                      step={1}
                      value={kvRadius}
                      onChange={(e) => setKvRadius(e.target.value)}
                      placeholder="e.g. 25"
                    />
                  </div>

                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                    <p className="text-xs font-semibold text-gray-200">Image size</p>
                    <p className="text-[11px] text-gray-400">
                      KartaView serves multiple thumbnail sizes – pick the one you want to keep.
                    </p>
                    <select
                      className="input"
                      value={kvResolution}
                      onChange={(e) => setKvResolution(e.target.value as KartaViewResolution)}
                    >
                      <option value="thumbnail">Thumbnail</option>
                      <option value="large">Large</option>
                      <option value="original">Original</option>
                    </select>
                  </div>

                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                    <p className="text-xs font-semibold text-gray-200">Max images (0 = unlimited)</p>
                    <p className="text-[11px] text-gray-400">Stop after this many collected images.</p>
                    <input
                      className={rangeClass(kvMaxImagesValid)}
                      type="number"
                      min={0}
                      step={1}
                      value={kvMaxImages}
                      onChange={(e) => setKvMaxImages(e.target.value)}
                      placeholder="e.g. 50"
                    />
                  </div>

                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-1">
                    <p className="text-xs font-semibold text-gray-200">Date filter (optional)</p>
                    <p className="text-[11px] text-gray-400">
                      Restrict to photos taken on/after this date (YYYY-MM-DD).
                    </p>
                    <input
                      className="input font-mono text-xs"
                      type="text"
                      value={kvDate}
                      onChange={(e) => setKvDate(e.target.value)}
                      placeholder="YYYY-MM-DD"
                    />
                  </div>
                </div>
              )}

              <p className="text-[11px] text-gray-500">
                Inputs in range are highlighted blue; out-of-range values are highlighted red.
              </p>
            </div>

            {/* ───── Route (shared) ───────────────────────────────── */}
            <div className="rounded-lg border border-gray-700 bg-gray-800/60 p-4 space-y-3 text-sm xl:col-span-2 min-h-[620px]">
              <h2 className="font-semibold text-gray-200">Route</h2>
              <p className="text-xs text-gray-400">
                Country, city, and street inputs focus the map in real time. Works for every provider.
              </p>

              <div className="grid grid-cols-1 xl:grid-cols-[0.95fr_1.25fr] gap-4 items-stretch">
                <div className="space-y-3">
                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-2">
                    <p className="text-xs font-semibold text-gray-200">Country and city</p>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                      <input
                        className="input"
                        placeholder="Country"
                        value={country}
                        onChange={(e) => setCountry(e.target.value)}
                      />
                      <input
                        className="input"
                        placeholder="City"
                        value={city}
                        onChange={(e) => setCity(e.target.value)}
                      />
                    </div>
                  </div>

                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-2">
                    <p className="text-xs font-semibold text-gray-200">Start and end streets</p>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                      <input
                        className="input"
                        placeholder="Start street or address"
                        value={startStreet}
                        onChange={(e) => {
                          setStartStreet(e.target.value)
                          setLastStreetEdited('start')
                        }}
                      />
                      <input
                        className="input"
                        placeholder="End street or address"
                        value={endStreet}
                        onChange={(e) => {
                          setEndStreet(e.target.value)
                          setLastStreetEdited('end')
                        }}
                      />
                    </div>

                    <div className="flex justify-end">
                      <button
                        type="button"
                        className="btn-secondary"
                        disabled={geocoding || !startStreet.trim() || !endStreet.trim()}
                        onClick={() => {
                          void fillCoordinatesFromStreetNames()
                        }}
                      >
                        {geocoding ? 'Converting…' : 'Use street names to fill coordinates'}
                      </button>
                    </div>
                  </div>

                  <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-2">
                    <p className="text-xs font-semibold text-gray-200">Start and end coordinates</p>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                      <div className="space-y-2">
                        <p className="text-[11px] text-gray-400">Start</p>
                        <input
                          className="input font-mono text-xs"
                          placeholder="Latitude"
                          value={startLat}
                          onChange={(e) => {
                            setStartLat(e.target.value)
                            setStartPickedOnMap(false)
                          }}
                        />
                        <input
                          className="input font-mono text-xs"
                          placeholder="Longitude"
                          value={startLon}
                          onChange={(e) => {
                            setStartLon(e.target.value)
                            setStartPickedOnMap(false)
                          }}
                        />
                      </div>
                      <div className="space-y-2">
                        <p className="text-[11px] text-gray-400">End</p>
                        <input
                          className="input font-mono text-xs"
                          placeholder="Latitude"
                          value={endLat}
                          onChange={(e) => {
                            setEndLat(e.target.value)
                            setEndPickedOnMap(false)
                          }}
                        />
                        <input
                          className="input font-mono text-xs"
                          placeholder="Longitude"
                          value={endLon}
                          onChange={(e) => {
                            setEndLon(e.target.value)
                            setEndPickedOnMap(false)
                          }}
                        />
                      </div>
                    </div>
                  </div>
                </div>

                <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-2 min-h-[500px] flex flex-col">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="text-xs text-gray-300">
                      Click map to place points. Active target: <span className="font-semibold">{mapPickTarget.toUpperCase()}</span>
                    </p>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        className={`btn-ghost text-xs ${mapPickTarget === 'start' ? 'text-blue-300' : 'text-gray-400'}`}
                        onClick={() => setMapPickTarget('start')}
                      >
                        Pick start
                      </button>
                      <button
                        type="button"
                        className={`btn-ghost text-xs ${mapPickTarget === 'end' ? 'text-blue-300' : 'text-gray-400'}`}
                        onClick={() => setMapPickTarget('end')}
                      >
                        Pick end
                      </button>
                    </div>
                  </div>

                  <div className="rounded-md overflow-hidden border border-gray-700/70">
                    <MapContainer center={mapCenter} zoom={mapZoom} style={{ height: 430, width: '100%' }}>
                      <TileLayer
                        attribution='&copy; OpenStreetMap contributors'
                        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
                      />
                      <MapRecenter center={mapCenter} zoom={mapZoom} />
                      <MapClickCapture onPick={applyPickedMapPoint} onClearTarget={clearPickedMapTarget} />

                      {startPoint && startPickedOnMap && (
                        <CircleMarker center={startPoint} radius={8} pathOptions={{ color: '#22c55e', fillOpacity: 0.8 }} />
                      )}
                      {endPoint && endPickedOnMap && (
                        <CircleMarker center={endPoint} radius={8} pathOptions={{ color: '#ef4444', fillOpacity: 0.8 }} />
                      )}
                      {startPoint && startPickedOnMap && endPoint && endPickedOnMap && (
                        <Polyline positions={[startPoint, endPoint]} pathOptions={{ color: '#60a5fa', weight: 3 }} />
                      )}
                    </MapContainer>
                  </div>

                  <div className="text-[11px] text-gray-500 flex flex-wrap gap-3 items-center">
                    <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-full bg-green-500" /> Start</span>
                    <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-full bg-red-500" /> End</span>
                    <span className="ml-auto font-mono text-gray-400">
                      Center: {mapCenter[0].toFixed(5)}, {mapCenter[1].toFixed(5)}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* ───── Test + Run (shared) ──────────────────────────── */}
            <div className="rounded-lg border border-gray-700 bg-gray-800/60 p-4 space-y-4 text-sm xl:col-span-2">
              <h2 className="font-semibold text-gray-200">Test and run collector</h2>

              <div className="rounded border border-gray-700 bg-gray-900/40 p-2.5 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="text-xs font-semibold text-gray-200">
                    Test preview ({providerMeta.short})
                  </p>
                  <button
                    type="button"
                    className="btn-secondary text-xs"
                    disabled={
                      testingShot ||
                      (providerMeta.keyRequired && !providerKeyPresent) ||
                      !captureSettingsValid ||
                      !coordsReady
                    }
                    onClick={() => {
                      void testSingleImage()
                    }}
                  >
                    {testingShot ? 'Testing…' : 'Test requests'}
                  </button>
                </div>
                <p className="text-[11px] text-gray-400">
                  {provider === 'google'
                    ? 'Sends random test requests between start/end points using random values from your configured ranges.'
                    : 'Samples random points between start/end and downloads the first nearby image found at each one.'}
                </p>
                {testPreviewImages.length > 0 ? (
                  <div className="space-y-2">
                    <div className="rounded border border-gray-700 bg-gray-950/60 p-2 overflow-x-auto">
                      <div className="flex items-start gap-2 min-w-max">
                        {testPreviewImages.map((item, index) => (
                          <button
                            key={item.id}
                            type="button"
                            className={`rounded border ${index === activeTestPreviewIndex ? 'border-blue-400' : 'border-gray-700'} bg-gray-900/50 p-1 text-left`}
                            onClick={() => {
                              setActiveTestPreviewIndex(index)
                              setShowTestPreviewModal(true)
                            }}
                            title={`Lat ${item.lat.toFixed(5)}, Lon ${item.lon.toFixed(5)}`}
                          >
                            <img
                              src={item.url}
                              alt={`${item.provider} test preview ${index + 1}`}
                              className="h-44 w-56 object-cover rounded"
                            />
                            <p className="mt-1 text-[10px] text-gray-400">
                              #{index + 1} · {item.provider}
                              {item.provider === 'google' &&
                                ` · p:${item.pitch} f:${item.fov} h:${item.heading}`}
                            </p>
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                ) : (
                  <p className="text-[11px] text-gray-500">No test preview yet.</p>
                )}
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                <button
                  type="button"
                  className="btn-primary w-full"
                  disabled={!canStart}
                  onClick={() => {
                    void startCollection()
                  }}
                >
                  {collectorRunning
                    ? 'Collector running…'
                    : `Start ${providerMeta.short} collection`}
                </button>

                <button
                  type="button"
                  className="btn-secondary w-full border border-amber-700/60 bg-amber-900/30 text-amber-200 hover:bg-amber-900/50"
                  disabled={!collectorRunning || !jobId || stoppingCollector}
                  onClick={async () => {
                    if (!jobId) return
                    try {
                      setStoppingCollector(true)
                      const res = await api.stopCollectorJob(jobId)
                      setJobMessage('Stopping collector…')
                      addToast(res.message || 'Stop requested. Collector will stop shortly.', 'warning', 2600)
                    } catch (e: unknown) {
                      addToast((e as { friendlyMessage?: string })?.friendlyMessage ?? String(e), 'error')
                      setStoppingCollector(false)
                    }
                  }}
                >
                  {stoppingCollector ? 'Stopping…' : 'Stop collection'}
                </button>
              </div>

              {jobId && (
                <div className="rounded-md border border-gray-700 bg-gray-900/50 p-3 space-y-2">
                  <div className="flex justify-between text-xs text-gray-400">
                    <span className="font-mono">job: {jobId}</span>
                    <span>{Math.round(jobProgress * 100)}%</span>
                  </div>
                  <div className="w-full h-2 bg-gray-800 rounded overflow-hidden">
                    <div className="h-full bg-blue-600 transition-[width] duration-200" style={{ width: `${Math.round(jobProgress * 100)}%` }} />
                  </div>
                  <p className="text-xs text-gray-400">{jobMessage || 'Running…'}</p>
                  {jobDone && (
                    <p className={`text-xs ${jobError ? 'text-red-300' : 'text-green-300'}`}>
                      {jobStopped
                        ? `Stopped by user. ${jobImagesAdded} image(s) added before stop.`
                        : jobError
                        ? `Failed: ${jobError}`
                        : `Completed. ${jobImagesAdded} new image(s) added.`}
                    </p>
                  )}
                </div>
              )}

              {jobDone && !jobError && jobImagesAdded > 0 && targetMatchesLoadedDataset && (
                <div className="pt-1 flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    className="btn-secondary text-sm py-1.5 px-3"
                    disabled={loadingCollectedImages}
                    onClick={() => {
                      void openCollectedImagesViewer()
                    }}
                  >
                    {loadingCollectedImages ? 'Loading…' : 'See images'}
                  </button>
                  <span className="text-xs text-gray-400">
                    Review newly collected images and remove unwanted ones.
                  </span>
                </div>
              )}

              {showRefresh && targetMatchesLoadedDataset && (
                <div className="pt-1 flex flex-wrap items-center gap-2">
                  <span className="text-xs text-gray-400">
                    New images were collected into the loaded dataset.
                  </span>
                  <button
                    type="button"
                    className="btn-secondary text-sm py-1.5 px-3"
                    onClick={async () => {
                      try {
                        await rescanDataset()
                        setShowRefresh(false)
                      } catch (e) {
                        addToast(String(e), 'error')
                      }
                    }}
                  >
                    Rescan dataset
                  </button>
                </div>
              )}

              {showRefresh && !targetMatchesLoadedDataset && (
                <p className="text-xs text-amber-300">
                  Images were added to a different target path. Load that dataset in Setup to view new files.
                </p>
              )}
            </div>

            {showTestPreviewModal && activeTestPreviewImage && (
              <ModalShell
                title={`${getProviderMeta(activeTestPreviewImage.provider).short} test preview image`}
                onClose={() => setShowTestPreviewModal(false)}
                widthClass="max-w-6xl"
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between text-xs text-gray-400">
                    <span>
                      {activeTestPreviewIndex + 1} / {testPreviewImages.length}
                    </span>
                    <span className="font-mono">
                      {activeTestPreviewImage.lat.toFixed(5)}, {activeTestPreviewImage.lon.toFixed(5)}
                      {activeTestPreviewImage.provider === 'google' &&
                        ` | p:${activeTestPreviewImage.pitch} f:${activeTestPreviewImage.fov} h:${activeTestPreviewImage.heading}`}
                    </span>
                  </div>
                  <div className="rounded border border-gray-700 bg-gray-950/60 p-2">
                    <img
                      src={activeTestPreviewImage.url}
                      alt="Full test preview"
                      className="w-full max-h-[78vh] object-contain rounded"
                    />
                  </div>
                  <div className="flex justify-end">
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => setShowTestPreviewModal(false)}
                    >
                      Close image
                    </button>
                  </div>
                </div>
              </ModalShell>
            )}

            {showCollectedImagesModal && (
              <ModalShell
                title="Collected images"
                onClose={() => setShowCollectedImagesModal(false)}
                widthClass="max-w-6xl"
              >
                {currentCollectedImage ? (
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-gray-400">
                      <span>
                        {collectedImageIndex + 1} / {collectedImages.length}
                      </span>
                      <div className="flex items-center gap-2 min-w-0">
                        {currentCollectedImage.split && (
                          <span className="rounded border border-blue-700/70 bg-blue-900/40 px-2 py-0.5 text-[11px] uppercase tracking-wide text-blue-200">
                            {currentCollectedImage.split}
                          </span>
                        )}
                        <span className="font-mono break-all">{currentCollectedImage.filename}</span>
                      </div>
                    </div>

                    {collectedSplitCounts.size > 0 && (
                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-gray-400">
                        {Array.from(collectedSplitCounts.entries()).map(([split, count]) => (
                          <span key={split} className="rounded border border-gray-700 bg-gray-900/60 px-2 py-0.5">
                            {split}: {count}
                          </span>
                        ))}
                      </div>
                    )}

                    <div className="rounded border border-gray-700 bg-gray-950/60 p-2">
                      <img
                        src={api.getImageUrl(currentCollectedImage.id)}
                        alt={currentCollectedImage.filename}
                        className="w-full max-h-[72vh] object-contain rounded"
                      />
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled={collectedImages.length <= 1}
                          onClick={() => {
                            setConfirmRemoveLastSplit(null)
                            setCollectedImageIndex((prev) => {
                              if (collectedImages.length <= 1) return 0
                              return prev <= 0 ? collectedImages.length - 1 : prev - 1
                            })
                          }}
                        >
                          Prev
                        </button>
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled={collectedImages.length <= 1}
                          onClick={() => {
                            setConfirmRemoveLastSplit(null)
                            setCollectedImageIndex((prev) => {
                              if (collectedImages.length <= 1) return 0
                              return prev >= collectedImages.length - 1 ? 0 : prev + 1
                            })
                          }}
                        >
                          Next
                        </button>
                        <span className="text-xs text-gray-500">Use keyboard arrows too</span>
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          className="btn-secondary border border-red-700/70 bg-red-900/40 text-red-200 hover:bg-red-900/60"
                          disabled={removingCollectedImage}
                          onClick={() => {
                            void removeCurrentCollectedImage()
                          }}
                        >
                          {removingCollectedImage
                            ? 'Removing…'
                            : confirmRemoveLastSplit && currentCollectedImage.split === confirmRemoveLastSplit
                            ? `Confirm remove last ${confirmRemoveLastSplit} image`
                            : 'Remove image'}
                        </button>
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => {
                            setConfirmRemoveLastSplit(null)
                            setShowCollectedImagesModal(false)
                          }}
                        >
                          Close
                        </button>
                      </div>
                    </div>
                  </div>
                ) : (
                  <p className="text-sm text-gray-400">No images available to review.</p>
                )}
              </ModalShell>
            )}

            {showTipsModal && (
              <ModalShell
                title="Collection tips"
                onClose={() => setShowTipsModal(false)}
                widthClass="max-w-lg"
              >
                <div className="space-y-2 text-sm text-gray-300">
                  <p>1) Pick an image source at the top of "Collector setup". The capture options update to match.</p>
                  <p>2) Save a key for each provider you plan to use — they are stored independently.</p>
                  <p>3) Google synthesises images from your angles; Mapillary and KartaView download real imagery near the route.</p>
                  <p>4) Keep interval around 10-15 m for balanced coverage and speed.</p>
                  <p>5) Use Stop collection to end a long run early.</p>
                </div>
              </ModalShell>
            )}
            {showApiKeyHelpModal && (
              <ModalShell
                title={`${providerMeta.short} API key`}
                onClose={() => setShowApiKeyHelpModal(false)}
                widthClass="max-w-md"
              >
                <div className="space-y-3 text-sm text-gray-300">
                  {provider === 'google' && (
                    <>
                      <p><strong>How to obtain a Google Maps API key:</strong></p>
                      <ol className="space-y-2 ml-4 list-decimal">
                        <li>Go to <a href="https://console.cloud.google.com/" target="_blank" rel="noopener noreferrer" className="text-blue-400 hover:text-blue-300 underline">Google Cloud Console</a></li>
                        <li>Create a new project or select an existing one.</li>
                        <li>Enable the <strong>Street View Static API</strong> and <strong>Maps Static API</strong>.</li>
                        <li>Open Credentials and create an API key (restrict it to IP addresses for security).</li>
                        <li>Paste the key above and save.</li>
                      </ol>
                    </>
                  )}
                  {provider === 'mapillary' && (
                    <>
                      <p><strong>How to obtain a Mapillary access token:</strong></p>
                      <ol className="space-y-2 ml-4 list-decimal">
                        <li>Sign in at <a href="https://www.mapillary.com/dashboard/developers" target="_blank" rel="noopener noreferrer" className="text-blue-400 hover:text-blue-300 underline">mapillary.com/dashboard/developers</a>.</li>
                        <li>Create an application. Choose at minimum the <strong>read</strong> scope.</li>
                        <li>Copy the <strong>Client token</strong> (format: <code className="text-[11px]">MLY|client_id|client_token</code>).</li>
                        <li>Paste it above and save. Tile and image read operations should now work immediately.</li>
                      </ol>
                    </>
                  )}
                  {provider === 'kartaview' && (
                    <>
                      <p><strong>About KartaView authentication:</strong></p>
                      <p>
                        KartaView's public imagery endpoints (photo search, sequence listing, imagery
                        download) do <em>not</em> require authentication. You can use the collector
                        without saving any token.
                      </p>
                      <p>
                        An access token is only needed for user-scoped operations. To obtain one,
                        authenticate through OSM/Google/Facebook OAuth following the instructions in
                        the <a href="https://kartaview.org/doc/authentication" target="_blank" rel="noopener noreferrer" className="text-blue-400 hover:text-blue-300 underline">KartaView authentication docs</a>.
                      </p>
                    </>
                  )}
                </div>
              </ModalShell>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
