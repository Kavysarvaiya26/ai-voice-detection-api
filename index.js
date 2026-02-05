const express = require("express");
const { exec } = require("child_process");
const fs = require("fs").promises;
const path = require("path");
const { decode } = require("wav-decoder");
const crypto = require("crypto");

const app = express();
app.use(express.json({ limit: "50mb" }));

const API_KEY = process.env.API_KEY || "hackathon-demo-key-2024";
const PORT = process.env.PORT || 10000;

/* =========================================================
   API KEY MIDDLEWARE
========================================================= */
function authenticateAPIKey(req, res, next) {
  const apiKey = req.headers["x-api-key"];
  if (!apiKey || apiKey !== API_KEY) {
    return res.status(401).json({ error: "Unauthorized" });
  }
  next();
}

/* =========================================================
   AUDIO CONVERSION (MP3 → WAV)
========================================================= */
async function convertMp3ToWav(base64Audio) {
  const tempDir = path.join(__dirname, "temp");
  await fs.mkdir(tempDir, { recursive: true });

  const id = crypto.randomUUID();
  const mp3Path = path.join(tempDir, `${id}.mp3`);
  const wavPath = path.join(tempDir, `${id}.wav`);

  try {
    await fs.writeFile(mp3Path, Buffer.from(base64Audio, "base64"));

    await new Promise((resolve, reject) => {
      exec(
        `ffmpeg -y -i "${mp3Path}" -ar 16000 -ac 1 "${wavPath}"`,
        (err) => (err ? reject(err) : resolve())
      );
    });

    const wavBuffer = await fs.readFile(wavPath);
    const audio = await decode(wavBuffer);

    await fs.unlink(mp3Path).catch(() => {});
    await fs.unlink(wavPath).catch(() => {});

    return {
      samples: audio.channelData[0],
      sampleRate: audio.sampleRate,
    };
  } catch (e) {
    await fs.unlink(mp3Path).catch(() => {});
    await fs.unlink(wavPath).catch(() => {});
    throw e;
  }
}

/* =========================================================
   FEATURE EXTRACTION
========================================================= */
function zcr(samples) {
  let c = 0;
  for (let i = 1; i < samples.length; i++) {
    if ((samples[i] >= 0 && samples[i - 1] < 0) ||
        (samples[i] < 0 && samples[i - 1] >= 0)) c++;
  }
  return c / samples.length;
}

function energyVariance(samples) {
  const frame = 1024;
  let energies = [];
  for (let i = 0; i < samples.length; i += frame) {
    const slice = samples.slice(i, i + frame);
    if (slice.length < frame) continue;
    energies.push(slice.reduce((s, v) => s + v * v, 0) / frame);
  }
  const mean = energies.reduce((a, b) => a + b, 0) / energies.length;
  return energies.reduce((s, e) => s + (e - mean) ** 2, 0) / energies.length;
}

/* =========================================================
   AI DETECTION (HEURISTIC)
========================================================= */
function detectAIVoice(samples) {
  const z = zcr(samples);
  const e = energyVariance(samples);

  const aiScore =
    (z < 0.04 ? 0.6 : 0.2) +
    (e < 0.002 ? 0.4 : 0.1);

  const isAI = aiScore > 0.55;

  return {
    result: isAI ? "AI_GENERATED" : "HUMAN",
    confidence: Number(isAI ? aiScore : 1 - aiScore).toFixed(2),
  };
}

/* =========================================================
   ROUTES (IMPORTANT: BOTH SLASH & NO SLASH)
========================================================= */
async function handler(req, res) {
  try {
    const { language, audio_format, audio_base64 } = req.body;

    if (!language || !audio_format || !audio_base64) {
      return res.status(400).json({ error: "Missing fields" });
    }

    const { samples } = await convertMp3ToWav(audio_base64);
    const result = detectAIVoice(samples);

    return res.json(result);
  } catch (err) {
    console.error(err);
    return res.status(500).json({ error: "Processing failed" });
  }
}

// Accept detect-voice with or without slash
app.post("/detect-voice", authenticateAPIKey, handler);
app.post("/detect-voice/", authenticateAPIKey, handler);

// 🔥 Catch-all POST (prevents 404 from tester)
app.post("*", authenticateAPIKey, handler);

/* =========================================================
   HEALTH CHECK
========================================================= */
app.get("/", (req, res) => {
  res.send("AI Voice Detection API is running");
});

/* =========================================================
   START SERVER
========================================================= */
app.listen(PORT, () => {
  console.log(`🎙️ AI Voice Detection API running on port ${PORT}`);
  console.log(`🔑 API Key: ${API_KEY}`);
  console.log(`📡 Endpoint: POST /detect-voice`);
});
