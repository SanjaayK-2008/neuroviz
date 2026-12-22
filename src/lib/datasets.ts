import type { DatasetConfig, DatasetKind, GeneratedDataset, Sample } from './types'

type Point = { x: number; y: number; label: 0 | 1 }

function seededRandom(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state += 0x6d2b79f5
    let value = state
    value = Math.imul(value ^ (value >>> 15), value | 1)
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61)
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296
  }
}

function gaussian(random: () => number): number {
  const u = Math.max(random(), Number.EPSILON)
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random())
}

function generatePoint(kind: DatasetKind, label: 0 | 1, noise: number, random: () => number): Point {
  const uniform = () => random() * 2 - 1
  if (kind === 'blobs') {
    const center = label === 0 ? -0.58 : 0.58
    const spread = 0.14 + noise * 0.42
    return { x: center + gaussian(random) * spread, y: center + gaussian(random) * spread, label }
  }
  if (kind === 'xor') {
    const sign = label === 0 ? 1 : -1
    const x = (random() < 0.5 ? -1 : 1) * (0.25 + random() * 0.7)
    const y = sign * Math.sign(x) * (0.25 + random() * 0.7)
    return { x: x + gaussian(random) * noise * 0.22, y: y + gaussian(random) * noise * 0.22, label }
  }
  if (kind === 'circles') {
    const angle = random() * Math.PI * 2
    const radius = (label === 0 ? 0.36 : 0.78) + gaussian(random) * noise * 0.18
    return { x: Math.cos(angle) * radius, y: Math.sin(angle) * radius, label }
  }
  if (kind === 'moons') {
    const angle = random() * Math.PI
    const jitter = noise * 0.16
    if (label === 0) {
      return { x: Math.cos(angle) * 0.72 - 0.12 + gaussian(random) * jitter, y: Math.sin(angle) * 0.72 - 0.12 + gaussian(random) * jitter, label }
    }
    return { x: 0.18 - Math.cos(angle) * 0.72 + gaussian(random) * jitter, y: 0.16 - Math.sin(angle) * 0.72 + gaussian(random) * jitter, label }
  }
  if (kind === 'spiral') {
    const theta = random() * Math.PI * 3
    const radius = 0.06 + 0.83 * theta / (Math.PI * 3)
    const angle = theta + label * Math.PI
    const jitter = noise * 0.14
    return { x: radius * Math.cos(angle) + gaussian(random) * jitter, y: radius * Math.sin(angle) + gaussian(random) * jitter, label }
  }
  const x = uniform()
  const y = uniform()
  const jitter = gaussian(random) * noise * 0.12
  return { x, y, label: x + y + jitter >= 0 ? 1 : 0 }
}

export function generateDataset(config: DatasetConfig): GeneratedDataset {
  const samplesCount = Math.max(20, Math.min(5000, Math.round(config.samples)))
  const random = seededRandom(config.seed)
  const points = Array.from({ length: samplesCount }, (_, index) =>
    generatePoint(config.kind, (index % 2) as 0 | 1, Math.max(0, Math.min(1, config.noise)), random),
  )

  for (let index = points.length - 1; index > 0; index -= 1) {
    const swapIndex = Math.floor(random() * (index + 1))
    ;[points[index], points[swapIndex]] = [points[swapIndex], points[index]]
  }

  const trainPoolEnd = Math.max(2, Math.min(samplesCount - 1, Math.round(samplesCount * config.trainSplit)))
  const validationEnd = Math.max(1, Math.min(trainPoolEnd - 1, Math.round(trainPoolEnd * 0.8)))
  const samples: Sample[] = points.map((point, index) => ({
    id: index,
    ...point,
    split: index < validationEnd ? 'train' : index < trainPoolEnd ? 'validation' : 'test',
  }))
  const xValues = points.map(({ x }) => x)
  const yValues = points.map(({ y }) => y)
  const pad = (min: number, max: number) => {
    const margin = Math.max((max - min) * 0.12, 0.08)
    return [min - margin, max + margin] as [number, number]
  }

  return {
    samples,
    train: samples.slice(0, validationEnd),
    validation: samples.slice(validationEnd, trainPoolEnd),
    test: samples.slice(trainPoolEnd),
    bounds: {
      x: pad(Math.min(...xValues), Math.max(...xValues)),
      y: pad(Math.min(...yValues), Math.max(...yValues)),
    },
  }
}

export function evaluateLabels(labels: number[], probabilities: number[]): {
  confusion: { truePositive: number; trueNegative: number; falsePositive: number; falseNegative: number }
  accuracy: number
  precision: number
  recall: number
  f1: number
} {
  const confusion = { truePositive: 0, trueNegative: 0, falsePositive: 0, falseNegative: 0 }
  const count = Math.min(labels.length, probabilities.length)
  for (let index = 0; index < count; index += 1) {
    const predicted = probabilities[index] >= 0.5 ? 1 : 0
    const actual = labels[index]
    if (actual === 1 && predicted === 1) confusion.truePositive += 1
    else if (actual === 0 && predicted === 0) confusion.trueNegative += 1
    else if (predicted === 1) confusion.falsePositive += 1
    else confusion.falseNegative += 1
  }
  const precision = confusion.truePositive + confusion.falsePositive === 0
    ? 0
    : confusion.truePositive / (confusion.truePositive + confusion.falsePositive)
  const recall = confusion.truePositive + confusion.falseNegative === 0
    ? 0
    : confusion.truePositive / (confusion.truePositive + confusion.falseNegative)
  const total = confusion.truePositive + confusion.trueNegative + confusion.falsePositive + confusion.falseNegative
  return {
    confusion,
    accuracy: total === 0 ? 0 : (confusion.truePositive + confusion.trueNegative) / total,
    precision,
    recall,
    f1: precision + recall === 0 ? 0 : 2 * precision * recall / (precision + recall),
  }
}
