import "@testing-library/jest-dom";

// Polyfill ResizeObserver for Recharts inside jsdom tests
class ResizeObserverMock {
  observe() {}
  unobserve() {}
  disconnect() {}
}

globalThis.ResizeObserver = ResizeObserverMock as unknown as typeof ResizeObserver;
