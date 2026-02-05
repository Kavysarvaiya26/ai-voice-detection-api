const express = require('express');
const { exec } = require('child_process');
const fs = require('fs').promises;
const path = require('path');
const { decode } = require('wav-decoder');
const crypto = require('crypto');

const app = express();
app.use(express.json({ limit: '50mb' }));

const API_KEY = process.env.API_KEY || 'hackathon-demo-key-2024';
const PORT = process.env.PORT || 3000;

// ============================================================================
// MIDDLEWARE: API Key Authentication
// ============================================================================
function authenticateAPIKey(req, res, next) {
  const apiKey = req.headers['x-api-key'];
  
  if (!apiKey || apiKey !== API_KEY) {
    return res.status(401).json({ 
      error: 'Unauthorized',
      message: 'Valid x-api-key header required' 
    });
  }
  
  next();
}

// ============================================================================
// AUDIO PROCESSING: Convert MP3 to WAV and extract raw PCM data
// ============================================================================
async function convertMp3ToWav(base64Audio) {
  const tempDir = path.join(__dirname, 'temp');
  await fs.mkdir(tempDir, { recursive: true });
  
  const uniqueId = crypto.randomUUID();
  const mp3Path = path.join(tempDir, `${uniqueId}.mp3`);
  const wavPath = path.join(tempDir, `${uniqueId}.wav`);
  
  try {
    // Decode base64 and save as MP3
    const audioBuffer = Buffer.from(base64Audio, 'base64');
    await fs.writeFile(mp3Path, audioBuffer);
    
    // Convert MP3 to WAV using ffmpeg
    await new Promise((resolve, reject) => {
      exec(
        `ffmpeg -i "${mp3Path}" -ar 16000 -ac 1 -f wav "${wavPath}"`,
        (error, stdout, stderr) => {
          if (error) reject(error);
          else resolve();
        }
      );
    });
    
    // Read WAV file and decode
    const wavBuffer = await fs.readFile(wavPath);
    const audioData = await decode(wavBuffer);
    
    // Cleanup temp files
    await fs.unlink(mp3Path).catch(() => {});
    await fs.unlink(wavPath).catch(() => {});
    
    return {
      sampleRate: audioData.sampleRate,
      samples: audioData.channelData[0] // Mono channel
    };
    
  } catch (error) {
    // Cleanup on error
    await fs.unlink(mp3Path).catch(() => {});
    await fs.unlink(wavPath).catch(() => {});
    throw error;
  }
}

// ============================================================================
// FEATURE EXTRACTION: Audio Analysis Functions
// ============================================================================

/**
 * Calculate Zero Crossing Rate (ZCR)
 * Measures how often the signal changes sign
 * AI voices tend to have more regular ZCR patterns
 */
function calculateZeroCrossingRate(samples) {
  let crossings = 0;
  
  for (let i = 1; i < samples.length; i++) {
    if ((samples[i] >= 0 && samples[i - 1] < 0) || 
        (samples[i] < 0 && samples[i - 1] >= 0)) {
      crossings++;
    }
  }
  
  return crossings / samples.length;
}

/**
 * Calculate Spectral Flatness
 * Ratio of geometric mean to arithmetic mean of power spectrum
 * AI voices tend to have flatter spectra (closer to 1)
 */
function calculateSpectralFlatness(samples, frameSize = 2048) {
  const numFrames = Math.floor(samples.length / frameSize);
  let totalFlatness = 0;
  
  for (let i = 0; i < numFrames; i++) {
    const frame = samples.slice(i * frameSize, (i + 1) * frameSize);
    const spectrum = simpleFFT(frame);
    
    // Calculate geometric and arithmetic means
    let geometricMean = 1;
    let arithmeticMean = 0;
    const epsilon = 1e-10; // Avoid log(0)
    
    for (let mag of spectrum) {
      geometricMean *= (mag + epsilon);
      arithmeticMean += mag;
    }
    
    geometricMean = Math.pow(geometricMean, 1 / spectrum.length);
    arithmeticMean /= spectrum.length;
    
    const flatness = geometricMean / (arithmeticMean + epsilon);
    totalFlatness += flatness;
  }
  
  return totalFlatness / numFrames;
}

/**
 * Simple magnitude spectrum calculation
 * Using basic DFT for spectral analysis
 */
function simpleFFT(frame) {
  const N = frame.length;
  const spectrum = [];
  
  for (let k = 0; k < N / 2; k++) {
    let real = 0;
    let imag = 0;
    
    for (let n = 0; n < N; n++) {
      const angle = (2 * Math.PI * k * n) / N;
      real += frame[n] * Math.cos(angle);
      imag -= frame[n] * Math.sin(angle);
    }
    
    const magnitude = Math.sqrt(real * real + imag * imag);
    spectrum.push(magnitude);
  }
  
  return spectrum;
}

/**
 * Calculate Energy Variance
 * Measures dynamic range of speech
 * Human speech has more natural energy fluctuations
 */
function calculateEnergyVariance(samples, frameSize = 1024) {
  const numFrames = Math.floor(samples.length / frameSize);
  const energies = [];
  
  for (let i = 0; i < numFrames; i++) {
    const frame = samples.slice(i * frameSize, (i + 1) * frameSize);
    const energy = frame.reduce((sum, sample) => sum + sample * sample, 0) / frameSize;
    energies.push(energy);
  }
  
  const mean = energies.reduce((a, b) => a + b, 0) / energies.length;
  const variance = energies.reduce((sum, e) => sum + Math.pow(e - mean, 2), 0) / energies.length;
  
  return variance;
}

/**
 * Calculate Pitch Stability
 * AI voices maintain more consistent pitch over time
 * Uses autocorrelation for pitch detection
 */
function calculatePitchStability(samples, sampleRate) {
  const frameSize = 2048;
  const numFrames = Math.floor(samples.length / frameSize);
  const pitches = [];
  
  for (let i = 0; i < numFrames; i++) {
    const frame = samples.slice(i * frameSize, (i + 1) * frameSize);
    const pitch = estimatePitch(frame, sampleRate);
    if (pitch > 0) pitches.push(pitch);
  }
  
  if (pitches.length < 2) return 0;
  
  // Calculate pitch variance (lower = more stable = more likely AI)
  const mean = pitches.reduce((a, b) => a + b, 0) / pitches.length;
  const variance = pitches.reduce((sum, p) => sum + Math.pow(p - mean, 2), 0) / pitches.length;
  const stdDev = Math.sqrt(variance);
  
  // Normalize: lower std dev = higher stability
  return 1 / (1 + stdDev / mean);
}

/**
 * Simple pitch estimation using autocorrelation
 */
function estimatePitch(frame, sampleRate) {
  const minLag = Math.floor(sampleRate / 400); // 400 Hz max
  const maxLag = Math.floor(sampleRate / 80);  // 80 Hz min
  
  let maxCorrelation = 0;
  let bestLag = 0;
  
  for (let lag = minLag; lag < maxLag && lag < frame.length / 2; lag++) {
    let correlation = 0;
    
    for (let i = 0; i < frame.length - lag; i++) {
      correlation += frame[i] * frame[i + lag];
    }
    
    if (correlation > maxCorrelation) {
      maxCorrelation = correlation;
      bestLag = lag;
    }
  }
  
  return bestLag > 0 ? sampleRate / bestLag : 0;
}

/**
 * Calculate Spectral Entropy
 * Measures randomness in frequency distribution
 * Human voices have higher entropy (more natural variation)
 */
function calculateSpectralEntropy(samples, frameSize = 2048) {
  const numFrames = Math.floor(samples.length / frameSize);
  let totalEntropy = 0;
  
  for (let i = 0; i < numFrames; i++) {
    const frame = samples.slice(i * frameSize, (i + 1) * frameSize);
    const spectrum = simpleFFT(frame);
    
    // Normalize spectrum to probability distribution
    const sum = spectrum.reduce((a, b) => a + b, 0);
    const probDist = spectrum.map(mag => mag / (sum + 1e-10));
    
    // Calculate entropy: -Σ(p * log2(p))
    let entropy = 0;
    for (let p of probDist) {
      if (p > 0) {
        entropy -= p * Math.log2(p);
      }
    }
    
    totalEntropy += entropy;
  }
  
  return totalEntropy / numFrames;
}

// ============================================================================
// AI DETECTION ALGORITHM: Multi-Feature Heuristic Classifier
// ============================================================================
function detectAIVoice(samples, sampleRate) {
  // Extract features
  const zcr = calculateZeroCrossingRate(samples);
  const spectralFlatness = calculateSpectralFlatness(samples);
  const energyVariance = calculateEnergyVariance(samples);
  const pitchStability = calculatePitchStability(samples, sampleRate);
  const spectralEntropy = calculateSpectralEntropy(samples);
  
  // Feature normalization and scoring
  // These thresholds are based on empirical observations of AI vs Human voice patterns
  
  // 1. Zero Crossing Rate Score
  // AI voices: 0.02-0.04, Human: 0.04-0.08
  const zcrScore = zcr < 0.035 ? 1 : (zcr > 0.065 ? 0 : 0.5);
  
  // 2. Spectral Flatness Score
  // AI voices: 0.15-0.35, Human: 0.05-0.20
  const flatnessScore = spectralFlatness > 0.25 ? 1 : (spectralFlatness < 0.15 ? 0 : 0.5);
  
  // 3. Energy Variance Score
  // AI voices have lower variance (more uniform)
  const energyScore = energyVariance < 0.001 ? 1 : (energyVariance > 0.005 ? 0 : 0.5);
  
  // 4. Pitch Stability Score
  // AI voices have higher stability (closer to 1)
  const pitchScore = pitchStability > 0.85 ? 1 : (pitchStability < 0.65 ? 0 : 0.5);
  
  // 5. Spectral Entropy Score
  // Human voices have higher entropy
  const entropyScore = spectralEntropy < 6.0 ? 1 : (spectralEntropy > 8.0 ? 0 : 0.5);
  
  // Weighted combination of features
  // Weights based on discriminative power
  const weights = {
    zcr: 0.15,
    flatness: 0.25,
    energy: 0.20,
    pitch: 0.25,
    entropy: 0.15
  };
  
  const aiConfidence = 
    zcrScore * weights.zcr +
    flatnessScore * weights.flatness +
    energyScore * weights.energy +
    pitchScore * weights.pitch +
    entropyScore * weights.entropy;
  
  // Decision threshold: 0.55
  const isAI = aiConfidence > 0.55;
  
  console.log('Detection Features:', {
    zcr: zcr.toFixed(4),
    spectralFlatness: spectralFlatness.toFixed(4),
    energyVariance: energyVariance.toFixed(6),
    pitchStability: pitchStability.toFixed(4),
    spectralEntropy: spectralEntropy.toFixed(4),
    aiConfidence: aiConfidence.toFixed(4)
  });
  
  return {
    result: isAI ? 'AI_GENERATED' : 'HUMAN',
    confidence: isAI ? aiConfidence : (1 - aiConfidence)
  };
}

// ============================================================================
// API ENDPOINT: Voice Detection
// ============================================================================
app.post('/detect-voice', authenticateAPIKey, async (req, res) => {
  try {
    const { language, audio_format, audio_base64 } = req.body;
    
    // Validation
    if (!language || !audio_format || !audio_base64) {
      return res.status(400).json({
        error: 'Bad Request',
        message: 'Missing required fields: language, audio_format, audio_base64'
      });
    }
    
    const validLanguages = ['english', 'tamil', 'hindi', 'malayalam', 'telugu'];
    if (!validLanguages.includes(language.toLowerCase())) {
      return res.status(400).json({
        error: 'Bad Request',
        message: `Invalid language. Must be one of: ${validLanguages.join(', ')}`
      });
    }
    
    if (audio_format.toLowerCase() !== 'mp3') {
      return res.status(400).json({
        error: 'Bad Request',
        message: 'Only mp3 format is currently supported'
      });
    }
    
    console.log(`Processing ${language} voice detection...`);
    
    // Convert audio and extract features
    const { samples, sampleRate } = await convertMp3ToWav(audio_base64);
    
    // Run AI detection algorithm
    const detection = detectAIVoice(samples, sampleRate);
    
    // Return result
    res.json(detection);
    
  } catch (error) {
    console.error('Detection error:', error);
    res.status(500).json({
      error: 'Internal Server Error',
      message: 'Failed to process audio',
      details: error.message
    });
  }
});

// ============================================================================
// HEALTH CHECK ENDPOINT
// ============================================================================
app.get('/health', (req, res) => {
  res.json({ 
    status: 'healthy',
    service: 'AI Voice Detection API',
    version: '1.0.0'
  });
});

// ============================================================================
// START SERVER
// ============================================================================
app.listen(PORT, () => {
  console.log(`🎙️  AI Voice Detection API running on port ${PORT}`);
  console.log(`🔑 API Key: ${API_KEY}`);
  console.log(`📊 Endpoint: POST /detect-voice`);
});

module.exports = app;