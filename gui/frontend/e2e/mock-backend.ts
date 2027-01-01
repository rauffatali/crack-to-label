import fs from 'fs'
import path from 'path'
import { fileURLToPath } from 'url'
import type { Page } from '@playwright/test'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

const defaultSettings = {
  mask: {
    polygon_detail: 3,
    polygon_min_area: 50,
    use_connected_components: false,
    connectivity: 8,
    min_area_px: 100,
    gap_closing: 2,
  },
  ai: {
    min_area: 500,
    confidence: 0.25,
    iou_threshold: 0.45,
  },
} as const

const emptyAnnotations = {
  boxes: [] as [number, number, number, number][],
  box_labels: [] as string[],
  polygons: [] as [number, number][][],
  polygon_labels: [] as string[],
}

const stats = {
  total_images: 1,
  annotated_images: 0,
  formats: [] as string[],
}

function readTinyPng(): Buffer {
  return fs.readFileSync(path.join(__dirname, 'fixtures', 'tiny.png'))
}

/**
 * Intercept `/api/*` so the Vite dev server never forwards to a real backend.
 * Keeps CI deterministic while still exercising the full SPA + canvas image load.
 */
export async function installMockBackend(
  page: Page,
  statsOverride: Record<string, unknown> = {},
): Promise<void> {
  const tinyPng = readTinyPng()
  const validateJobId = 'e2e-validate-job'
  const responseStats = { ...stats, ...statsOverride }

  await page.route(
    (url) => url.pathname.startsWith('/api/'),
    async (route) => {
      const req = route.request()
      const method = req.method()
      const url = new URL(req.url())
      const p = url.pathname

      const json = (body: unknown, status = 200) =>
        route.fulfill({
          status,
          contentType: 'application/json',
          body: JSON.stringify(body),
        })

      const bytes = (buf: Buffer, contentType: string, status = 200) =>
        route.fulfill({ status, contentType, body: buf })

      try {
        if (p === '/api/trainer/history-archive' && method === 'GET') {
          return json({project_scope:url.searchParams.get('project_scope'),revision:0,entries:[]})
        }
        if (p === '/api/trainer/model-library' && method === 'GET') {
          return json({project_scope:url.searchParams.get('project_scope'),items:[],test_results:[],unavailable_tests:[],next_after_run_id:null})
        }

        if (p === '/api/health' && method === 'GET') {
          return json({ status: 'ok', version: 'e2e-mock' })
        }

        if (p === '/api/settings' && method === 'GET') {
          return json(defaultSettings)
        }

        if (p === '/api/settings' && method === 'PUT') {
          const raw = req.postDataJSON() as typeof defaultSettings
          return json(raw ?? defaultSettings)
        }

        if (p === '/api/ai/devices' && method === 'GET') {
          return json({ available: ['cpu'], cuda_name: null })
        }

        if (p === '/api/ai/config' && method === 'GET') {
          return json({ config: null })
        }

        if (p === '/api/ai/status' && method === 'GET') {
          return json({
            loaded: false,
            loading: false,
            model: null,
            progress: 0,
            message: '',
            prompt_family: 'none',
            supports_prompt: false,
            supports_box_prompt: false,
            supports_text_prompt: false,
            supports_point_prompt: false,
            supports_mask_prompt: false,
            supports_interactive_prompt: false,
          })
        }

        if (p === '/api/export/formats' && method === 'GET') {
          return json({ formats: ['yolo_bbox', 'coco'] })
        }

        if (p === '/api/dataset/validate' && method === 'POST') {
          return json({
            valid: true,
            message: 'Dataset structure is valid (mock).',
            stats: responseStats,
          })
        }

        if (p === '/api/dataset/validate-async' && method === 'POST') {
          return json({ job_id: validateJobId })
        }

        if (p === `/api/dataset/validate-status/${validateJobId}` && method === 'GET') {
          return json({
            progress: 1,
            message: 'Dataset structure is valid (mock).',
            done: true,
            error: null,
            stats: responseStats,
          })
        }

        if (p === '/api/dataset/load' && method === 'POST') {
          return json({
            success: true,
            message: 'Dataset loaded (mock).',
            images: [
              {
                id: 1,
                filename: 'tiny.png',
                rel_path: 'images/tiny.png',
              },
            ],
            labels: ['crack'],
            stats: responseStats,
          })
        }

        const imageDetail = {
          id: 1,
          filename: 'tiny.png',
          rel_path: 'images/tiny.png',
          width: 1,
          height: 1,
          has_mask: false,
        }

        if (p === '/api/images/1' && method === 'GET') {
          return json(imageDetail)
        }

        const annotationsRe = /^\/api\/images\/(\d+)\/annotations$/
        const annMatch = p.match(annotationsRe)
        if (annMatch && method === 'GET') {
          return json(emptyAnnotations)
        }
        if (annMatch && method === 'PUT') {
          return json({ success: true })
        }

        if (p === '/api/images/1/content' && method === 'GET') {
          return bytes(tinyPng, 'image/png')
        }

        // Optional: mask / thumbnail (not always requested for 1×1 + mask overlay off)
        if ((p === '/api/images/1/mask' || p === '/api/images/1/thumbnail') && method === 'GET') {
          return bytes(tinyPng, 'image/png')
        }

        console.warn(`[e2e mock] unhandled ${method} ${p}`)
        return route.fulfill({ status: 501, body: `E2E mock: unhandled ${method} ${p}` })
      } catch (e) {
        console.error('[e2e mock] error', e)
        return route.fulfill({ status: 500, body: String(e) })
      }
    },
  )
}
