const path = require('path')
const { defineConfig, devices } = require('@playwright/test')

const e2eDir = path.join(__dirname, 'e2e')
const webRoot = path.join(__dirname, '..')

module.exports = defineConfig({
  testDir: e2eDir,
  globalSetup: path.join(e2eDir, 'playwright-server.cjs'),
  globalTeardown: path.join(e2eDir, 'playwright-server-teardown.cjs'),
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  workers: process.env.CI ? 1 : undefined,
  reporter: [
    ['list'],
    ['html', { outputFolder: path.join(webRoot, 'playwright-report'), open: 'never' }],
  ],
  outputDir: path.join(webRoot, 'test-results'),
  timeout: 60_000,
  expect: { timeout: 10_000 },
  use: {
    baseURL: 'http://127.0.0.1:5173',
    trace: 'on-first-retry',
    screenshot: 'only-on-failure',
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
})
