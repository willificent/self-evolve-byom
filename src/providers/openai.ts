import OpenAI from "openai";
import { zodTextFormat } from "openai/helpers/zod";
import { z } from "zod";
import { Scorer, Summarizer, Judge } from "./common.js";
import { RewardInput, RewardResult, calibrateRewardResult, clampScore } from "../reward.js";
import { ExperienceSummaryInput, buildSummaryTracePayload } from "../experience.js";
import { IntentDecision } from "../intent.js";
import { truncateText } from "../prompt.js";
import type { SelfEvolveConfig } from "../types.js";

const RewardSchema = z.object({
  score: z.number(),
  confidence: z.number().nullable(),
  reason: z.string().nullable(),
});

const ExperienceSummarySchema = z.object({
  summary: z.string().min(1),
});

const IntentSchema = z.object({
  isMeaningful: z.boolean(),
  confidence: z.number(),
  reason: z.string(),
});

function formatUnavailableReason(error: unknown): string {
  if (!(error instanceof Error)) {
    return "openai-request-failed:unknown";
  }
  const base = error.name || "Error";
  const message = error.message?.trim() || "no-message";
  const asRecord = error as unknown as { status?: unknown; code?: unknown };
  const status =
    typeof asRecord.status === "number" ? ` status=${String(asRecord.status)}` : "";
  const code =
    typeof asRecord.code === "string" || typeof asRecord.code === "number"
      ? ` code=${String(asRecord.code)}`
      : "";
  return `openai-request-failed:${base}:${message}${status}${code}`;
}

export class OpenAIProvider implements Scorer, Summarizer, Judge {
  private readonly client: OpenAI;

  constructor(private readonly config: SelfEvolveConfig, type: 'reward' | 'experience') {
    const apiConfig = type === 'reward' ? config.reward : config.experience;
    this.client = new OpenAI({
      apiKey: apiConfig.apiKey,
      baseURL: apiConfig.baseUrl,
    });
  }

  async score(input: RewardInput): Promise<RewardResult> {
    try {
      const response = await this.client.responses.parse({
        model: this.config.reward.model,
        temperature: this.config.reward.temperature,
        input: [
          {
            role: "system",
            content:
              [
                "You are a strict reward model for agent learning.",
                "Evaluate whether the user's latest message reflects satisfaction or dissatisfaction with the previous assistant response.",
                "Important rules:",
                "1) If the user is asking a new question, switching topic, or giving neutral continuation with no explicit judgment, score MUST stay near zero in [-0.1, 0.1].",
                "2) Treat implicit dissatisfaction as negative feedback (e.g., 'still not working', 'try another way', '有问题', '换个方法').",
                "3) Consider tool execution outcomes as supporting evidence, but user feedback is primary.",
                "4) If evidence is weak or ambiguous, keep score near zero and lower confidence.",
                "Return JSON only: {\"score\": number, \"confidence\": number, \"reason\": string}.",
                "score in [-1,1], confidence in [0,1].",
              ].join("\n"),
          },
          {
            role: "user",
            content: [
              `Previous intent:\n${input.intent}`,
              `Assistant response:\n${input.assistantResponse}`,
              `Tool outcome:\n${
                input.toolSignals
                  ? `calls=${input.toolSignals.toolCalls}, failures=${input.toolSignals.toolFailures}, successRate=${input.toolSignals.toolSuccessRate.toFixed(3)}, hasToolError=${String(input.toolSignals.hasToolError)}`
                  : "no-tool-signals"
              }`,
              `User follow-up feedback:\n${input.userFeedback}`,
            ].join("\n\n"),
          },
        ],
        text: {
          format: zodTextFormat(RewardSchema, "reward_feedback"),
        },
      });
      const parsed = response.output_parsed;
      if (!parsed) {
        return {
          score: 0,
          confidence: 0,
          source: "openai",
          unavailableReason: "empty-structured-output",
        };
      }
      const baseResult: RewardResult = {
        score: clampScore(parsed.score),
        confidence:
          typeof parsed.confidence === "number"
            ? Math.max(0, Math.min(1, parsed.confidence))
            : 0,
        source: "openai",
      };
      return calibrateRewardResult(baseResult, input);
    } catch (error) {
      return {
        score: 0,
        confidence: 0,
        source: "openai",
        unavailableReason: formatUnavailableReason(error),
      };
    }
  }

  async summarize(input: ExperienceSummaryInput): Promise<string> {
    const tracePayload = buildSummaryTracePayload(
      input,
      700,
      this.config.experience.maxRawChars,
    );
    try {
      const response = await this.client.responses.parse({
        model: this.config.experience.model,
        temperature: this.config.experience.temperature,
        input: [
          {
            role: "system",
            content:
              [
                "Summarize an agent trajectory into reusable procedural memory for future similar tasks.",
                "Style requirements:",
                "1) Be action-oriented: describe the key action sequence and decision points.",
                "2) Be abstract: keep transferable strategy, avoid copying transient identifiers, raw message metadata, IDs, or exact sender tags.",
                "3) Be causal: include what caused success/failure and what safeguards to apply next time.",
                "4) Do not repeat the intent verbatim. Focus on strategy and lessons.",
                "5) Do not output sensitive information. Never include private user data, emails, phone numbers, home addresses, account IDs, API keys, access tokens, passwords, cookies, secrets, full local file paths, or exact command arguments containing secrets.",
                "6) If sensitive data appears in the trace, replace it with generic placeholders like [REDACTED_USER], [REDACTED_SECRET], [REDACTED_PATH].",
                "Return strict JSON only: {\"summary\": string}.",
              ].join("\n"),
          },
          {
            role: "user",
            content: JSON.stringify(tracePayload),
          },
        ],
        text: {
          format: zodTextFormat(ExperienceSummarySchema, "experience_summary"),
        },
      });
      const parsed = response.output_parsed;
      if (!parsed?.summary?.trim()) {
        return "";
      }
      return truncateText(parsed.summary.trim(), this.config.experience.maxSummaryChars);
    } catch {
      return "";
    }
  }

  async judge(intent: string): Promise<IntentDecision> {
    try {
      const response = await this.client.responses.parse({
        model: this.config.reward.model,
        temperature: 0,
        input: [
          {
            role: "system",
            content: [
              "Decide whether a user message is a meaningful task intent suitable for long-term episodic memory.",
              "Meaningful intent = concrete request/problem/question with reusable action pattern.",
              "Not meaningful = acknowledgement, greeting, filler, short sentiment only, or contextless continuation.",
              "Return strict JSON only.",
            ].join("\n"),
          },
          {
            role: "user",
            content: `Message:\n${intent}`,
          },
        ],
        text: {
          format: zodTextFormat(IntentSchema, "intent_decision"),
        },
      });
      const parsed = response.output_parsed;
      if (!parsed) {
        return {
          isMeaningful: false,
          confidence: 0,
          source: "openai",
          reason: "empty-structured-output",
        };
      }
      return {
        isMeaningful: parsed.isMeaningful,
        confidence: Math.max(0, Math.min(1, parsed.confidence)),
        source: "openai",
        reason: parsed.reason.trim() || "openai-no-reason",
      };
    } catch (error) {
      return {
        isMeaningful: false,
        confidence: 0,
        source: "openai",
        reason: formatUnavailableReason(error),
      };
    }
  }
}
