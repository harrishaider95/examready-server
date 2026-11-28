import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import { GoogleGenAI, Type, ThinkingLevel } from '@google/genai';
import { initializeApp as initializeAdminApp, getApps, getApp } from 'firebase-admin/app';
import { getAuth as getAdminAuth } from 'firebase-admin/auth';
import fs from 'fs';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Load firebase-applet-config.json for projectId (verifyIdToken requires no IAM)
// FIREBASE_PROJECT_ID (env) wins so the Android app's Firebase project is the one used to verify logins.
const firebaseConfigPath = path.resolve(__dirname, 'firebase-applet-config.json');
const fileConfig = fs.existsSync(firebaseConfigPath)
  ? JSON.parse(fs.readFileSync(firebaseConfigPath, 'utf-8'))
  : {};
const firebaseConfig = {
  ...fileConfig,
  projectId: process.env.FIREBASE_PROJECT_ID || 'examready-16195',
};

const adminApp = getApps().length
  ? getApp()
  : initializeAdminApp({ projectId: firebaseConfig.projectId });
const adminAuth = getAdminAuth(adminApp);

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error('GEMINI_API_KEY is not configured on the server.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

// Simple in-memory per-user rate limiter (40 AI calls per 15 min)
const rateBuckets = new Map<string, { count: number; resetAt: number }>();
function checkRateLimit(uid: string): boolean {
  const now = Date.now();
  const bucket = rateBuckets.get(uid);
  if (!bucket || now > bucket.resetAt) {
    rateBuckets.set(uid, { count: 1, resetAt: now + 15 * 60 * 1000 });
    return true;
  }
  if (bucket.count >= 40) {
    return false;
  }
  bucket.count += 1;
  return true;
}

const ALLOWED_MIME_TYPES = new Set([
  'image/png',
  'image/jpeg',
  'image/jpg',
  'image/webp',
  'application/pdf',
]);

function validateFilePart(base64?: string, mimeType?: string) {
  if (!base64) return null;
  if (!mimeType || !ALLOWED_MIME_TYPES.has(mimeType)) {
    throw new Error('Unsupported file format. Please upload PNG, JPEG, WEBP, or PDF.');
  }
  // ~10MB base64 limit
  if (base64.length > 14_000_000) {
    throw new Error('File is too large. Maximum allowed size is 10 MB.');
  }
  const cleanBase64 = base64.includes(',') ? base64.split(',')[1] : base64;
  return {
    inlineData: {
      mimeType: mimeType === 'image/jpg' ? 'image/jpeg' : mimeType,
      data: cleanBase64,
    },
  };
}


function isQuotaError(err: any): boolean {
  const msg = String(err?.message || err);
  return msg.includes('429') || msg.includes('RESOURCE_EXHAUSTED');
}

async function withRetry<T>(fn: () => Promise<T>, retries = 2): Promise<T> {
  let lastError: unknown;

  for (let i = 0; i <= retries; i++) {
    try {
      return await fn();
    } catch (err: any) {
      lastError = err;
      if (isQuotaError(err)) {
        throw err;
      }

      const msg = String(err?.message || err);
      const isTransient =
        msg.includes('503') ||
        msg.includes('500') ||
        msg.includes('ECONNRESET');

      if (!isTransient || i === retries) break;

      await new Promise((resolve) =>
        setTimeout(resolve, 600 * Math.pow(2, i))
      );
    }
  }

  throw lastError;
}

async function generateWithFallback(
  ai: GoogleGenAI,
  params: {
    contents: any;
    config?: Record<string, any>;
  }
) {
  try {
    return await withRetry(() =>
      ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: params.contents,
        config: params.config,
      })
    );
  } catch (err: any) {
    if (!isQuotaError(err)) {
      throw err;
    }
    const fallbackConfig = params.config ? { ...params.config } : undefined;
    if (fallbackConfig && 'thinkingConfig' in fallbackConfig) {
      delete fallbackConfig.thinkingConfig;
    }
    return await withRetry(() =>
      ai.models.generateContent({
        model: 'gemini-3.1-flash-lite',
        contents: params.contents,
        config: fallbackConfig,
      })
    );
  }
}

function handleAIError(err: any, res: express.Response, context: string) {
  const message = String(err?.message || err);

  if (isQuotaError(err)) {
    console.warn(`${context} (quota reached):`, message);
    res.status(429).json({
      error:
        'The AI service has reached its free-tier usage limit. Please try again after the quota resets or select a billing-enabled API key in Settings > Secrets.',
      code: 'GEMINI_QUOTA_EXCEEDED',
    });
    return;
  }

  console.error(`${context}:`, message);

  if (message.includes('API_KEY_INVALID') || message.includes('PERMISSION_DENIED') || message.includes('GEMINI_API_KEY')) {
    res.status(400).json({
      error: 'Gemini API key is missing or invalid. Please check your key in Settings > Secrets.',
      code: 'GEMINI_API_KEY_ERROR',
    });
    return;
  }

  if (message.includes('Unsupported file format') || message.includes('File is too large')) {
    res.status(400).json({ error: message, code: 'INVALID_INPUT' });
    return;
  }

  res.status(500).json({
    error: 'Something went wrong while processing your request. Please try again.',
    code: 'AI_REQUEST_FAILED',
  });
}


interface AuthedRequest extends express.Request {
  uid?: string;
  userEmail?: string;
}

async function requireAuth(req: AuthedRequest, res: express.Response, next: express.NextFunction) {
  try {
    const authHeader = req.headers.authorization;
    if (!authHeader || !authHeader.startsWith('Bearer ')) {
      res.status(401).json({ error: 'Authentication required. Please sign in.' });
      return;
    }
    const idToken = authHeader.slice('Bearer '.length).trim();
    const decoded = await adminAuth.verifyIdToken(idToken);
    if (!decoded.email_verified) {
      res.status(403).json({ error: 'Please verify your email address before using AI features.' });
      return;
    }
    req.uid = decoded.uid;
    req.userEmail = decoded.email;
    if (!checkRateLimit(decoded.uid)) {
      res.status(429).json({ error: 'Too many AI requests. Please wait a few minutes and try again.' });
      return;
    }
    next();
  } catch (err: any) {
    res.status(401).json({ error: 'Invalid or expired authentication session.' });
  }
}

const app = express();
  app.use(express.json({ limit: '16mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, service: 'ExamReady API' });
  });

  // ------------------------------------------------------------------
  // 1. AI Tutor: OCR Extraction + Step-by-Step Question Solving
  // ------------------------------------------------------------------
  app.post('/api/ai/solve-question', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const { imageBase64, mimeType, questionText, subjectName, chapterName, questionType, mode } = req.body || {};
      if (!subjectName || typeof subjectName !== 'string') {
        res.status(400).json({ error: 'Subject name is required.' });
        return;
      }
      const filePart = validateFilePart(imageBase64, mimeType);
      if (!filePart && (!questionText || !String(questionText).trim())) {
        res.status(400).json({ error: 'Provide a question image, PDF, or typed question text.' });
        return;
      }

      const ai = getGeminiClient();

      if (mode === 'ocr-only' && filePart) {
        const ocrRes = await generateWithFallback(ai, {
          contents: {
            parts: [
              filePart,
              {
                text: `Read the question in this ${subjectName} image/document carefully. Do NOT guess or hallucinate unreadable words. If the image is blurry, blank, or unreadable, set isReadable to false and explain what is unclear.`,
              },
            ],
          },
          config: {
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                isReadable: { type: Type.BOOLEAN },
                extractedQuestion: { type: Type.STRING },
                clarityNote: { type: Type.STRING },
                detectedChapter: { type: Type.STRING },
              },
              required: ['isReadable', 'extractedQuestion', 'clarityNote'],
            },
          },
        });
        const parsed = JSON.parse((ocrRes.text ?? '{}').trim());
        res.json(parsed);
        return;
      }

      const parts: any[] = [];
      if (filePart) parts.push(filePart);
      parts.push({
        text: `You are an expert Pakistani FSc/Board and Entry-Test tutor for ${subjectName}${chapterName ? ` (Chapter: ${chapterName})` : ''}.
${questionText ? `Student's confirmed question text: "${String(questionText).slice(0, 3000)}"` : 'Read the attached question image/PDF carefully.'}
Question type: ${questionType || 'General'}.
Instructions:
1. If an attached image is unreadable or incomplete and no confirmed text was provided, set isReadable=false and explain what is missing instead of guessing.
2. Otherwise set isReadable=true and produce a clear, student-friendly solution:
   - extractedQuestion: exact clean statement of the question.
   - conceptRequired: brief plain-language explanation of the formula/principle needed.
   - steps: ordered array of 4 to 6 steps (Given, Formula, Substitution, Calculation, Result with units).
   - finalAnswer: clear highlighted final answer with SI units.
   - commonMistakes: 2 to 3 mistakes students make on this question.
   - similarQuestion: one follow-up MCQ with question, 4 options (A-D), correctIndex (0-3), and short explanation.`,
      });

      const response = await generateWithFallback(ai, {
        contents: { parts },
        config: {
          thinkingConfig: { thinkingLevel: ThinkingLevel.MEDIUM },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              isReadable: { type: Type.BOOLEAN },
              clarityNote: { type: Type.STRING },
              extractedQuestion: { type: Type.STRING },
              detectedTopic: { type: Type.STRING },
              conceptRequired: { type: Type.STRING },
              steps: { type: Type.ARRAY, items: { type: Type.STRING } },
              finalAnswer: { type: Type.STRING },
              commonMistakes: { type: Type.ARRAY, items: { type: Type.STRING } },
              similarQuestion: {
                type: Type.OBJECT,
                properties: {
                  question: { type: Type.STRING },
                  options: { type: Type.ARRAY, items: { type: Type.STRING } },
                  correctIndex: { type: Type.INTEGER },
                  explanation: { type: Type.STRING },
                },
                required: ['question', 'options', 'correctIndex', 'explanation'],
              },
            },
            required: ['isReadable', 'extractedQuestion', 'conceptRequired', 'steps', 'finalAnswer', 'commonMistakes'],
          },
        },
      });

      const result = JSON.parse((response.text ?? '{}').trim());
      res.json(result);
    } catch (err: any) {
      handleAIError(err, res, 'AI solve-question error');
    }
  });

  // ------------------------------------------------------------------
  // 2. AI Handwritten Answer Checker (OCR + Rubric Evaluation)
  // ------------------------------------------------------------------
  app.post('/api/ai/evaluate-answer', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const {
        images,
        handwrittenTextOverride,
        examType,
        board,
        subjectName,
        chapterName,
        questionText,
        totalMarks,
        mode,
      } = req.body || {};

      if (!subjectName || !questionText || !totalMarks) {
        res.status(400).json({ error: 'Subject, question, and total marks are required.' });
        return;
      }

      const imageParts: any[] = [];
      if (Array.isArray(images)) {
        for (const img of images.slice(0, 4)) {
          const part = validateFilePart(img?.base64, img?.mimeType);
          if (part) imageParts.push(part);
        }
      }

      if (imageParts.length === 0 && !handwrittenTextOverride) {
        res.status(400).json({ error: 'Please upload at least one handwritten answer image or enter your written text.' });
        return;
      }

      const ai = getGeminiClient();

      if (mode === 'ocr-only' && imageParts.length > 0) {
        const ocrRes = await generateWithFallback(ai, {
          contents: {
            parts: [
              ...imageParts,
              {
                text: `Transcribe the student's handwritten answer accurately from these page(s) for the ${subjectName} question: "${questionText}". Note if any diagram is drawn (e.g., "[Diagram drawn: circuit diagram]") and flag if any part is illegible.`,
              },
            ],
          },
          config: {
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                isReadable: { type: Type.BOOLEAN },
                extractedHandwriting: { type: Type.STRING },
                hasDiagram: { type: Type.BOOLEAN },
                clarityNote: { type: Type.STRING },
              },
              required: ['isReadable', 'extractedHandwriting', 'hasDiagram', 'clarityNote'],
            },
          },
        });
        res.json(JSON.parse((ocrRes.text ?? '{}').trim()));
        return;
      }

      const prompt = `You are a senior Pakistani ${board || 'BISE'} ${examType || 'Board Exam'} examiner grading a ${totalMarks}-mark ${subjectName}${chapterName ? ` (${chapterName})` : ''} answer.
Question: "${String(questionText).slice(0, 1500)}"
${handwrittenTextOverride ? `Student's confirmed written answer text:\n"${String(handwrittenTextOverride).slice(0, 5500)}"` : 'Read the attached handwritten answer image(s) carefully.'}

Evaluation rules:
1. Break down the ${totalMarks} marks into explicit rubric criteria (e.g. Definition/Statement, Formula/Derivation, Diagram, Units/Final Calculation). The sum of maxMarks in rubricBreakdown MUST equal ${Number(totalMarks)}.
2. Sum of awardedMarks MUST equal estimatedMarks (0 to ${Number(totalMarks)}, in 0.5 or 1 mark increments).
3. Clearly state:
   - extractedHandwriting: exact transcription (including any diagrams noted).
   - rubricBreakdown: array of { criterion, maxMarks, awardedMarks, comment }.
   - correctPoints: what the student wrote correctly.
   - missedPoints: points required by the marking scheme that were omitted.
   - incorrectPoints: factual or mathematical errors.
   - examinerExpectations: what a board examiner looks for in this question.
   - improvementTips: concrete advice on structure, keywords, diagrams, units, and presentation.
   - modelAnswer: concise, full-marks model answer.
   - rubricSourceLabel: e.g., "AI-generated marking rubric aligned with ${board || 'BISE'} pattern".`;

      const response = await generateWithFallback(ai, {
        contents: { parts: [...imageParts, { text: prompt }] },
        config: {
          thinkingConfig: { thinkingLevel: ThinkingLevel.MEDIUM },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              extractedHandwriting: { type: Type.STRING },
              estimatedMarks: { type: Type.NUMBER },
              rubricSourceLabel: { type: Type.STRING },
              rubricBreakdown: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    criterion: { type: Type.STRING },
                    maxMarks: { type: Type.NUMBER },
                    awardedMarks: { type: Type.NUMBER },
                    comment: { type: Type.STRING },
                  },
                  required: ['criterion', 'maxMarks', 'awardedMarks', 'comment'],
                },
              },
              correctPoints: { type: Type.ARRAY, items: { type: Type.STRING } },
              missedPoints: { type: Type.ARRAY, items: { type: Type.STRING } },
              incorrectPoints: { type: Type.ARRAY, items: { type: Type.STRING } },
              examinerExpectations: { type: Type.STRING },
              improvementTips: { type: Type.ARRAY, items: { type: Type.STRING } },
              modelAnswer: { type: Type.STRING },
            },
            required: [
              'extractedHandwriting',
              'estimatedMarks',
              'rubricSourceLabel',
              'rubricBreakdown',
              'correctPoints',
              'missedPoints',
              'incorrectPoints',
              'examinerExpectations',
              'improvementTips',
              'modelAnswer',
            ],
          },
        },
      });

      res.json(JSON.parse((response.text ?? '{}').trim()));
    } catch (err: any) {
      handleAIError(err, res, 'AI evaluate-answer error');
    }
  });

  // ------------------------------------------------------------------
  // 3. Bulk Syllabus Extraction
  // ------------------------------------------------------------------
  app.post('/api/ai/extract-syllabus', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const { text, fileBase64, mimeType, subjectName, board, classLevel } = req.body || {};
      const filePart = validateFilePart(fileBase64, mimeType);
      if (!filePart && (!text || !String(text).trim())) {
        res.status(400).json({ error: 'Provide syllabus text, PDF, or image.' });
        return;
      }

      const ai = getGeminiClient();
      const parts: any[] = [];
      if (filePart) parts.push(filePart);
      parts.push({
        text: `Extract structured chapters and topics for ${subjectName || 'this subject'} (${board || 'Pakistani Board'}, ${classLevel || 'FSc'}).
${text ? `Syllabus text:\n${String(text).slice(0, 12000)}` : 'Extract from the attached syllabus document.'}
Return only topics clearly present in the source. Do not invent chapters.`,
      });

      const response = await generateWithFallback(ai, {
        contents: { parts },
        config: {
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              topics: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    chapterNumber: { type: Type.INTEGER },
                    name: { type: Type.STRING },
                    description: { type: Type.STRING },
                    difficulty: { type: Type.STRING },
                    estimatedMinutes: { type: Type.INTEGER },
                    keyPoints: { type: Type.ARRAY, items: { type: Type.STRING } },
                  },
                  required: ['chapterNumber', 'name', 'description', 'difficulty', 'estimatedMinutes', 'keyPoints'],
                },
              },
            },
            required: ['topics'],
          },
        },
      });

      res.json(JSON.parse((response.text ?? '{"topics":[]}').trim()));
    } catch (err: any) {
      handleAIError(err, res, 'AI extract-syllabus error');
    }
  });

  // ------------------------------------------------------------------
  // 4. Past-Paper AI Extraction & Topic Classification
  // ------------------------------------------------------------------
  app.post('/api/ai/analyze-paper', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const { text, fileBase64, mimeType, board, examType, subjectName, year, paperType } = req.body || {};
      const filePart = validateFilePart(fileBase64, mimeType);
      if (!filePart && (!text || !String(text).trim())) {
        res.status(400).json({ error: 'Provide past paper text, PDF, or image.' });
        return;
      }

      const ai = getGeminiClient();
      const parts: any[] = [];
      if (filePart) parts.push(filePart);
      parts.push({
        text: `Analyze this ${board || 'BISE'} ${examType || ''} ${subjectName || ''} ${year || ''} (${paperType || 'Annual'}) past paper.
${text ? `Paper text:\n${String(text).slice(0, 15000)}` : 'Extract questions from the attached past paper.'}
For each extracted question, identify:
- type: "MCQ" | "Short" | "Long" | "Numerical"
- questionText: exact question text
- chapterOrTopic: the syllabus chapter/topic name (e.g., "Current Electricity", "Electromagnetic Induction")
- marks: integer marks allocated (1 for MCQ, 2 for Short, 5 for Long unless stated)
- options: array of 4 strings if MCQ, else empty array
- modelAnswer: concise accurate answer/key points.`,
      });

      const response = await generateWithFallback(ai, {
        contents: { parts },
        config: {
          thinkingConfig: { thinkingLevel: ThinkingLevel.MEDIUM },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              questions: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    type: { type: Type.STRING },
                    questionText: { type: Type.STRING },
                    chapterOrTopic: { type: Type.STRING },
                    marks: { type: Type.INTEGER },
                    options: { type: Type.ARRAY, items: { type: Type.STRING } },
                    modelAnswer: { type: Type.STRING },
                  },
                  required: ['type', 'questionText', 'chapterOrTopic', 'marks', 'modelAnswer'],
                },
              },
            },
            required: ['questions'],
          },
        },
      });

      res.json(JSON.parse((response.text ?? '{"questions":[]}').trim()));
    } catch (err: any) {
      handleAIError(err, res, 'AI analyze-paper error');
    }
  });

  // ------------------------------------------------------------------
  // 5. Generate Practice Quiz / Quick Recall / Community Draft
  // ------------------------------------------------------------------
  app.post('/api/ai/generate-quiz', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const { subjectName, topicName, examProfile, count = 5, difficulty = 'Medium' } = req.body || {};
      const safeCount = Math.min(Math.max(Number(count) || 5, 1), 15);
      const ai = getGeminiClient();

      const response = await generateWithFallback(ai, {
        contents: `Generate ${safeCount} ${difficulty}-difficulty ${examProfile || 'FSc Part 2'} multiple-choice questions for ${subjectName} — Topic: ${topicName}.
Include conceptual and numerical questions. Provide 4 clear options, correctIndex (0-3), step-by-step explanation, and commonMistake.`,
        config: {
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              questions: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    question: { type: Type.STRING },
                    options: { type: Type.ARRAY, items: { type: Type.STRING } },
                    correctIndex: { type: Type.INTEGER },
                    explanation: { type: Type.STRING },
                    commonMistake: { type: Type.STRING },
                    subtopic: { type: Type.STRING },
                  },
                  required: ['question', 'options', 'correctIndex', 'explanation', 'subtopic'],
                },
              },
            },
            required: ['questions'],
          },
        },
      });

      res.json(JSON.parse((response.text ?? '{"questions":[]}').trim()));
    } catch (err: any) {
      handleAIError(err, res, 'AI generate-quiz error');
    }
  });

  app.post('/api/ai/community-draft', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const { subjectName, chapterName, title, body } = req.body || {};
      const ai = getGeminiClient();

      const response = await generateWithFallback(ai, {
        contents: `A student asked this academic question in ${subjectName} (${chapterName || 'General'}):
Title: ${String(title || '').slice(0, 240)}
Details: ${String(body || '').slice(0, 2000)}
Provide a clear, accurate, concise explanation suitable for an FSc / entry-test student.`,
        config: {
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
        },
      });

      res.json({ draftAnswer: (response.text ?? '').trim() });
    } catch (err: any) {
      handleAIError(err, res, 'AI community-draft error');
    }
  });

  // ------------------------------------------------------------------
  // 6. Grounded Educational Learning Resources (Google Search Grounding)
  // ------------------------------------------------------------------
  app.post('/api/ai/learning-resources', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const { subjectName, topicName, classLevel, language } = req.body || {};
      if (!subjectName || !topicName) {
        res.status(400).json({ error: 'Subject and topic are required.' });
        return;
      }

      const ai = getGeminiClient();
      const response = await generateWithFallback(ai, {
        contents: `Find real, helpful educational resources (YouTube video tutorials, Khan Academy / Physics Classroom / LibreTexts / Chemistry LibreTexts / MIT OCW / educational articles) for Pakistani ${classLevel || 'FSc Part 2'} students studying "${topicName}" in ${subjectName}${language === 'ur' ? ' (including Urdu/Hindi video lectures if available)' : ''}.
Summarize 4 key learning takeaways and recommend what kind of video/article helps master the topic.`,
        config: {
          tools: [{ googleSearch: {} }],
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
        },
      });

      const chunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
      const verifiedLinks = chunks
        .filter((c: any) => c?.web?.uri && c?.web?.title)
        .map((c: any) => {
          const uri = String(c.web.uri);
          const title = String(c.web.title);
          const isYouTube = uri.includes('youtube.com') || uri.includes('youtu.be');
          return {
            title,
            url: uri,
            source: new URL(uri).hostname.replace('www.', ''),
            type: isYouTube ? 'Video Lecture' : 'Article & Guide',
          };
        })
        .slice(0, 8);

      res.json({
        summary: (response.text ?? '').trim(),
        resources: verifiedLinks,
      });
    } catch (err: any) {
      handleAIError(err, res, 'AI learning-resources error');
    }
  });

export default app;
