import * as tf from '@tensorflow/tfjs-core'
import * as tfLayers from '@tensorflow/tfjs-layers'
import '@tensorflow/tfjs-backend-cpu'
import type { Activation, EpochMetrics, Evaluation, ModelConfig, Sample } from './types'
import { evaluateLabels } from './datasets'

export type NeuralModel = tfLayers.Sequential

export interface TrainOptions {
  model: NeuralModel
  train: Sample[]
  validation: Sample[]
  config: ModelConfig
  epochOffset?: number
  shouldStop: () => boolean
  onEpoch: (metrics: EpochMetrics) => Promise<void> | void
}

export interface WeightLayer {
  weights: number[][]
  biases: number[]
}

function activationLayer(activation: Activation) {
  if (activation === 'leakyRelu') return tfLayers.layers.leakyReLU({ alpha: 0.1 })
  return tfLayers.layers.activation({ activation })
}

export async function createModel(config: ModelConfig, seed: number): Promise<NeuralModel> {
  await tf.setBackend('cpu')
  await tf.ready()
  const model = tfLayers.sequential()
  config.hiddenLayers.forEach((units, index) => {
    model.add(tfLayers.layers.dense({
      units,
      inputShape: index === 0 ? [2] : undefined,
      activation: config.activation === 'leakyRelu' ? 'linear' : config.activation,
      kernelInitializer: tfLayers.initializers.glorotUniform({ seed: seed + index * 17 }),
      biasInitializer: 'zeros',
    }))
    if (config.activation === 'leakyRelu') model.add(activationLayer(config.activation))
  })
  model.add(tfLayers.layers.dense({
    units: 1,
    activation: 'sigmoid',
    kernelInitializer: tfLayers.initializers.glorotUniform({ seed: seed + 997 }),
    biasInitializer: 'zeros',
  }))
  const optimizer = config.optimizer === 'adam'
    ? new tf.AdamOptimizer(config.learningRate, 0.9, 0.999)
    : new tf.SGDOptimizer(config.learningRate)
  model.compile({ optimizer, loss: 'binaryCrossentropy' })
  return model
}

async function getProbabilities(model: NeuralModel, samples: Sample[], batchSize = 512): Promise<number[]> {
  const probabilities: number[] = []
  for (let start = 0; start < samples.length; start += batchSize) {
    const batch = samples.slice(start, start + batchSize)
    const inputs = tf.tensor2d(batch.map(({ x, y }) => [x, y]))
    try {
      const prediction = model.predict(inputs)
      if (Array.isArray(prediction)) throw new Error('Binary model returned multiple prediction tensors.')
      try {
        probabilities.push(...Array.from(await prediction.data()))
      } finally {
        prediction.dispose()
      }
    } finally {
      inputs.dispose()
    }
  }
  return probabilities
}

async function evaluate(model: NeuralModel, samples: Sample[]): Promise<{ loss: number; accuracy: number }> {
  if (samples.length === 0) return { loss: 0, accuracy: 0 }
  const probabilities = await getProbabilities(model, samples)
  const epsilon = 1e-7
  const loss = probabilities.reduce((sum, probability, index) => {
    const safeProbability = Math.min(1 - epsilon, Math.max(epsilon, probability))
    return sum - (samples[index].label * Math.log(safeProbability) + (1 - samples[index].label) * Math.log(1 - safeProbability))
  }, 0) / samples.length
  const accuracy = probabilities.reduce((sum, probability, index) => sum + (Number(probability >= 0.5) === samples[index].label ? 1 : 0), 0) / samples.length
  return { loss, accuracy }
}

function shuffledIndices(length: number, seed: number): number[] {
  let state = seed >>> 0
  const random = () => {
    state = Math.imul(state ^ (state >>> 15), state | 1)
    state ^= state + Math.imul(state ^ (state >>> 7), state | 61)
    return ((state ^ (state >>> 14)) >>> 0) / 4294967296
  }
  const indices = Array.from({ length }, (_, index) => index)
  for (let index = length - 1; index > 0; index -= 1) {
    const swapIndex = Math.floor(random() * (index + 1))
    ;[indices[index], indices[swapIndex]] = [indices[swapIndex], indices[index]]
  }
  return indices
}

export async function trainModel(options: TrainOptions): Promise<void> {
  const { model, train, validation, config, shouldStop, onEpoch, epochOffset = 0 } = options
  if (train.length === 0) throw new Error('Training requires at least one sample.')
  const features = tf.tensor2d(train.map(({ x, y }) => [x, y]))
  const labels = tf.tensor2d(train.map(({ label }) => [label]))
  const sessionStart = performance.now()

  try {
    for (let epoch = 0; epoch < config.epochs; epoch += 1) {
      if (shouldStop()) break
      const epochStart = performance.now()
      const indices = shuffledIndices(train.length, config.epochs * 31 + epochOffset + epoch)
      for (let offset = 0; offset < indices.length; offset += config.batchSize) {
        if (shouldStop()) break
        const batchIndices = indices.slice(offset, offset + config.batchSize)
        const indexTensor = tf.tensor1d(batchIndices, 'int32')
        try {
          const featureBatch = tf.gather(features, indexTensor)
          const labelBatch = tf.gather(labels, indexTensor)
          try {
            await model.trainOnBatch(featureBatch, labelBatch)
          } finally {
            featureBatch.dispose()
            labelBatch.dispose()
          }
        } finally {
          indexTensor.dispose()
        }
      }
      if (shouldStop()) break
      const [training, validationMetrics] = await Promise.all([
        evaluate(model, train),
        evaluate(model, validation),
      ])
      await onEpoch({
        epoch: epochOffset + epoch + 1,
        trainLoss: training.loss,
        validationLoss: validationMetrics.loss,
        trainAccuracy: training.accuracy,
        validationAccuracy: validationMetrics.accuracy,
        durationMs: performance.now() - epochStart,
        elapsedMs: performance.now() - sessionStart,
      })
      await new Promise<void>((resolve) => setTimeout(resolve, 0))
    }
  } finally {
    features.dispose()
    labels.dispose()
  }
}

export async function predictProbabilities(model: NeuralModel, points: Array<{ x: number; y: number }>, batchSize = 512): Promise<number[]> {
  const result: number[] = []
  for (let start = 0; start < points.length; start += batchSize) {
    const batch = points.slice(start, start + batchSize)
    const input = tf.tensor2d(batch.map(({ x, y }) => [x, y]))
    try {
      const prediction = model.predict(input)
      if (Array.isArray(prediction)) throw new Error('Binary model returned multiple prediction tensors.')
      try {
        result.push(...Array.from(await prediction.data()))
      } finally {
        prediction.dispose()
      }
    } finally {
      input.dispose()
    }
  }
  return result
}

export async function evaluateTestSet(model: NeuralModel, samples: Sample[]): Promise<Evaluation> {
  const predictions = await predictProbabilities(model, samples)
  const result = evaluateLabels(samples.map(({ label }) => label), predictions)
  return { ...result.confusion, accuracy: result.accuracy, precision: result.precision, recall: result.recall, f1: result.f1 }
}

export async function inspectActivations(model: NeuralModel, point: { x: number; y: number }): Promise<number[][]> {
  const input = tf.tensor2d([[point.x, point.y]])
  const activations: number[][] = [[point.x, point.y]]
  let current: tf.Tensor = input
  try {
    for (const layer of model.layers) {
      const next = layer.apply(current, { training: false })
      if (Array.isArray(next)) throw new Error(`Layer "${layer.name}" returned multiple activation tensors.`)
      if (!(next instanceof tf.Tensor)) throw new Error(`Layer "${layer.name}" did not return a tensor.`)
      if (current !== input) current.dispose()
      current = next
      const values = Array.from(await current.data())
      if (layer.getClassName() === 'LeakyReLU') activations[activations.length - 1] = values
      else activations.push(values)
    }
    return activations
  } finally {
    if (current !== input) current.dispose()
    input.dispose()
  }
}

export function inspectWeights(model: NeuralModel): WeightLayer[] {
  return model.layers
    .filter((layer) => layer.getClassName() === 'Dense')
    .map((layer) => {
      const [kernel, bias] = layer.getWeights()
      return {
        weights: kernel.arraySync() as number[][],
        biases: bias ? Array.from(bias.dataSync()) : [],
      }
    })
}

export function disposeModel(model: NeuralModel | null): void {
  if (!model) return
  model.dispose()
  model.optimizer.dispose()
}

export function tensorMemory(): { numTensors: number; numBytes: number } {
  const { numTensors, numBytes } = tf.memory()
  return { numTensors, numBytes }
}
