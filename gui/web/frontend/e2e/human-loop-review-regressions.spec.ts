import { expect, test, type Page } from '@playwright/test'

import { installMockBackend } from './mock-backend'

const DATASET_PATH = 'D:\\e2e\\fixture\\dataset'
const MODEL_VERSION = 'trainer-e2e-v0'
const CHECKPOINT_PATH = 'D:\\e2e\\models\\trainer-e2e-v0.pt'
const CAMPAIGN_ID = 'campaign-e2e-review'

function workflowState() {
  return {
    schema_version: 2,
    state: 'REVIEW_IN_PROGRESS',
    title: 'Continue the review session',
    description: 'Review the remaining images against the verified active model.',
    action: 'continue_review',
    action_label: 'Continue reviewing',
    destination: '/annotate',
    dataset_available: true,
    dataset_loaded: true,
    dataset_path: DATASET_PATH,
    human_loop_enabled: true,
    active_model_id: MODEL_VERSION,
    candidate_model_id: null,
    feedback_count: 5,
    feedback_target: 10,
    review_session: { review_session_id: 'review-e2e', status: 'active' },
    training_run_id: null,
    training_run_status: null,
    pending_handoff: null,
    campaign_id: CAMPAIGN_ID,
    campaign_dataset_count: 1,
    campaign_remaining: 5,
    campaign_current_dataset_compatible: true,
    campaign_current_dataset_enrolled: true,
  }
}

async function installHumanLoopReviewBackend(page: Page) {
  let eligible = 5
  let ready = false

  await page.route('**/api/miirag/workflow-state', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ...workflowState(),
        state: ready ? 'FEEDBACK_READY' : 'REVIEW_IN_PROGRESS',
        title: ready ? 'Feedback is ready' : 'Continue the review session',
        action: ready ? 'prepare_adaptation' : 'continue_review',
        action_label: ready ? 'Prepare next model' : 'Continue reviewing',
        feedback_count: Math.min(eligible, 10),
        campaign_remaining: Math.max(0, 10 - eligible),
        review_session: ready ? null : { review_session_id: 'review-e2e', status: 'active' },
      }),
    })
  })

  await page.route('**/api/miirag/review-session/start', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        review_session_id: 'review-e2e',
        status: 'active',
        campaign_id: CAMPAIGN_ID,
        model_version: MODEL_VERSION,
        dataset_path: DATASET_PATH,
      }),
    })
  })

  await page.route('**/api/miirag/review-session', async (route) => {
    if (route.request().method() !== 'GET') {
      await route.fallback()
      return
    }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        campaign_id: CAMPAIGN_ID,
        model_version: MODEL_VERSION,
        active: ready ? null : { review_session_id: 'review-e2e', status: 'active' },
        feedback: {
          eligible_records: eligible,
          threshold: 10,
          ready,
        },
        remaining_feedback: Math.max(0, 10 - eligible),
      }),
    })
  })

  await page.route('**/api/miirag/dashboard', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        dataset_loaded: true,
        active_model: {
          version_id: MODEL_VERSION,
          checkpoint_path: CHECKPOINT_PATH,
        },
      }),
    })
  })

  await page.route('**/api/ai/status', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ loaded: true, loading: false }),
    })
  })

  await page.route('**/api/ai/config', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ config: { custom_path: CHECKPOINT_PATH } }),
    })
  })

  await page.route('**/api/annotations/review-index', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        images: [{
          image_id: 0,
          rel_path: 'images/tiny.png',
          labels: [],
          severities: [],
          confidences: [],
          has_needs_review: false,
          has_unresolved_review: false,
          has_reviewed: false,
        }],
        total_images: 1,
        unresolved_images: 0,
      }),
    })
  })

  return {
    reachTarget: async () => {
      eligible = 12
      ready = true
      await page.evaluate(() => {
        Object.defineProperty(document, 'visibilityState', {
          configurable: true,
          get: () => 'hidden',
        })
        document.dispatchEvent(new Event('visibilitychange'))
        Object.defineProperty(document, 'visibilityState', {
          configurable: true,
          get: () => 'visible',
        })
        document.dispatchEvent(new Event('visibilitychange'))
      })
    },
  }
}

async function loadDataset(page: Page) {
  await page.goto('/setup')
  await page.locator('#dataset-path').fill(DATASET_PATH)
  await page.getByRole('button', { name: /Validate Path/i }).click()
  await page.getByRole('button', { name: /Load Dataset/i }).click()
  await expect(page.getByRole('heading', { name: 'What would you like to do?' })).toBeVisible()
}

test.describe('Human Loop review regressions', () => {
  test.beforeEach(async ({ page }) => {
    await installMockBackend(page)
  })

  test('Setup exposes one authoritative Continue reviewing action', async ({ page }) => {
    await installHumanLoopReviewBackend(page)
    await loadDataset(page)

    await expect(page.getByText('Continue the review session')).toBeVisible()
    await expect(page.getByRole('button', { name: /Continue reviewing/ })).toHaveCount(1)
    await expect(page.getByText('Human Loop review is already active. Use the workflow action above')).toBeVisible()
  })

  test('Annotator shows bounded Human Loop progress and target completion', async ({ page }) => {
    const review = await installHumanLoopReviewBackend(page)
    await loadDataset(page)

    await page.getByRole('button', { name: /Continue reviewing/ }).click()
    await page.waitForURL('**/annotate')

    const banner = page.getByTestId('human-loop-review-banner')
    await expect(banner).toBeVisible()
    await expect(banner).toContainText('Human Loop review')
    await expect(banner).toContainText(MODEL_VERSION)
    await expect(banner).toContainText('5 / 10 eligible · 5 remaining')

    await review.reachTarget()
    await expect(banner).toContainText('10 / 10 eligible · Feedback target reached ✓', { timeout: 5000 })
    await expect(banner).not.toContainText('12 / 10')

    await banner.getByRole('button', { name: /Return to Human Loop/ }).click()
    await page.waitForURL('**/human-loop')
  })
})
