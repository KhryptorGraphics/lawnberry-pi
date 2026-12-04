import type { HttpMethod } from './mock-backend'

/** What a feature mock answers; null means "not my route". 204 carries no payload. */
export interface MockAnswer {
  status: number
  payload?: unknown
}

/**
 * One backend feature (a router) modelled for the Playwright mock. Each lives in
 * its own file and implements the REAL rules of its backend router, so specs
 * exercise what the backend does. MockBackend asks every registered feature
 * before it answers 404.
 */
export interface MockFeature {
  handle(method: HttpMethod, pathname: string, body: any, query: URLSearchParams): MockAnswer | null
}
