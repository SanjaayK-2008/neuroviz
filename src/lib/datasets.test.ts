import { describe, expect, it } from 'vitest'
import { evaluateLabels, generateDataset } from './datasets'
import { DEFAULT_DATASET } from './types'

describe('synthetic dataset generation', () => {
  it('is reproducible for a fixed seed and changes when the seed changes', () => {
    const config = { ...DEFAULT_DATASET, kind: 'spiral' as const, samples: 120 }
    const first = generateDataset(config)
    const repeated = generateDataset(config)
    const changed = generateDataset({ ...config, seed: config.seed + 1 })

    expect(first.samples).toEqual(repeated.samples)
    expect(first.samples).not.toEqual(changed.samples)
  })

  it('preserves the requested sample count and train/test split', () => {
    const data = generateDataset({ ...DEFAULT_DATASET, kind: 'moons', samples: 250, trainSplit: 0.72 })
    expect(data.samples).toHaveLength(250)
    expect(data.train).toHaveLength(144)
    expect(data.validation).toHaveLength(36)
    expect(data.test).toHaveLength(70)
    expect(new Set(data.samples.map(({ label }) => label))).toEqual(new Set([0, 1]))
  })

  it('computes zero-safe binary metrics from held-out labels', () => {
    expect(evaluateLabels([1, 0, 1, 0], [0.9, 0.2, 0.1, 0.8])).toEqual({
      confusion: { truePositive: 1, trueNegative: 1, falsePositive: 1, falseNegative: 1 },
      accuracy: 0.5,
      precision: 0.5,
      recall: 0.5,
      f1: 0.5,
    })
    expect(evaluateLabels([], []).f1).toBe(0)
  })
})
