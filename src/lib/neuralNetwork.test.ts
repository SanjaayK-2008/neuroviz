import { afterAll, describe, expect, it } from 'vitest'
import * as tf from '@tensorflow/tfjs-core'
import { generateDataset } from './datasets'
import { createModel, disposeModel, evaluateTestSet, inspectActivations, inspectWeights, tensorMemory, trainModel } from './neuralNetwork'
import { DEFAULT_DATASET, DEFAULT_MODEL } from './types'

describe('TensorFlow.js binary classifier', () => {
  afterAll(() => {
    tf.disposeVariables()
  })

  it('learns a nonlinear XOR boundary and releases model tensors', async () => {
    await tf.setBackend('cpu')
    await tf.ready()
    const data = generateDataset({ ...DEFAULT_DATASET, kind: 'xor', samples: 600, noise: 0.05, seed: 17 })
    const model = await createModel({
      ...DEFAULT_MODEL,
      hiddenLayers: [12, 12],
      activation: 'tanh',
      learningRate: 0.03,
      batchSize: 32,
      epochs: 90,
    }, 17)
    expect(inspectWeights(model)).toHaveLength(3)

    await trainModel({
      model,
      train: data.train,
      validation: data.validation,
      config: {
        ...DEFAULT_MODEL,
        hiddenLayers: [12, 12],
        activation: 'tanh',
        learningRate: 0.03,
        batchSize: 32,
        epochs: 90,
      },
      shouldStop: () => false,
      onEpoch: () => undefined,
    })
    const evaluation = await evaluateTestSet(model, data.test)
    expect(evaluation.accuracy).toBeGreaterThan(0.9)
    expect(evaluation.truePositive + evaluation.trueNegative + evaluation.falsePositive + evaluation.falseNegative).toBe(data.test.length)
    disposeModel(model)
    expect(tensorMemory().numTensors).toBeLessThan(8)
  }, 30000)

  it.each(['circles', 'moons'] as const)('learns the nonlinear %s dataset', async (kind) => {
    await tf.setBackend('cpu')
    await tf.ready()
    const data = generateDataset({ ...DEFAULT_DATASET, kind, samples: 600, noise: 0.05, seed: 29 })
    const config = {
      ...DEFAULT_MODEL,
      hiddenLayers: [12, 12],
      activation: 'tanh' as const,
      learningRate: 0.03,
      batchSize: 32,
      epochs: 70,
    }
    const model = await createModel(config, 29)
    try {
      await trainModel({
        model,
        train: data.train,
        validation: data.validation,
        config,
        shouldStop: () => false,
        onEpoch: () => undefined,
      })
      const evaluation = await evaluateTestSet(model, data.test)
      expect(evaluation.accuracy).toBeGreaterThan(0.85)
    } finally {
      disposeModel(model)
    }
  }, 30000)

  it('trains and inspects a Leaky ReLU model with SGD', async () => {
    await tf.setBackend('cpu')
    await tf.ready()
    const data = generateDataset({ ...DEFAULT_DATASET, kind: 'blobs', samples: 100, seed: 11 })
    const config = {
      ...DEFAULT_MODEL,
      activation: 'leakyRelu' as const,
      optimizer: 'sgd' as const,
      hiddenLayers: [4],
      epochs: 1,
      batchSize: 16,
    }
    const model = await createModel(config, 11)
    try {
      await trainModel({
        model,
        train: data.train,
        validation: data.validation,
        config,
        shouldStop: () => false,
        onEpoch: () => undefined,
      })
      expect(inspectWeights(model)).toHaveLength(2)
      expect(await inspectActivations(model, data.test[0])).toHaveLength(3)
      const evaluation = await evaluateTestSet(model, data.test)
      expect(evaluation.truePositive + evaluation.trueNegative + evaluation.falsePositive + evaluation.falseNegative).toBe(data.test.length)
    } finally {
      disposeModel(model)
    }
  })
})
