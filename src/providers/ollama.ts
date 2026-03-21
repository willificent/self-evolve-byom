import { Scorer, Summarizer, Judge } from "./common.js";
import { RewardInput, RewardResult, calibrateRewardResult, clampScore } from "../reward.js";
import { ExperienceSummaryInput, buildSummaryTracePayload } from "../experience.js";
import { IntentDecision } from "../intent.js";
import { truncateText } from "../prompt.js";
import type { SelfEvolveConfig } from "../types.js";

export class OllamaProvider implements Scorer, Summarizer, Judge {
  constructor(private readonly config: SelfEvolveConfig) {}

  async score(input: RewardInput): Promise<RewardResult> {
    const prompt = [
      "You are a strict reward model for agent learning.",
      "Evaluate whether the user's latest message reflects satisfaction or dissatisfaction with the previous assistant response.",
      "Important rules:",
      "1) If the user is asking a new question, switching topic, or giving neutral continuation with no explicit judgment, score MUST stay near zero in [-0.1, 0.1].",
      "2) Treat implicit dissatisfaction as negative feedback (e.g., 'still not working', 'try another way', '有问题', '换个方法').",
      "3) Consider tool execution outcomes as supporting evidence, but user feedback is primary.",
      "4) If evidence is weak or ambiguous, keep score near zero and lower confidence.",
      "Return JSON only: {\"score\": number, \"confidence\": number, \"reason\": string}.",
      "score in [-1,1], confidence in [0,1].",
    ].join("\n");

    const userContent = [
      `Previous intent:\n${input.intent}`,
      `Assistant response:\n${input.assistantResponse}`,
      `Tool outcome:\n${
        input.toolSignals
          ? `calls=${input.toolSignals.toolCalls}, failures=${input.toolSignals.toolFailures}, successRate=${input.toolSignals.toolSuccessRate.toFixed(3)}, hasToolError=${String(input.toolSignals.hasToolError)}`
          : "no-tool-signals"
      }`,
      `User follow-up feedback:\n${input.userFeedback}`,
    ].join("\n\n");

    try {
      const response = await fetch(`${this.config.reward.baseUrl || 'http://localhost:11434'}/api/chat`, {
        method: "POST",
        body: JSON.stringify({
          model: this.config.reward.model,
          format: "json",
          options: {
            temperature: this.config.reward.temperature,
          },
          messages: [
            { role: "system", content: prompt },
            { role: "user", content: userContent },
          ],
          stream: false,
        }),
      });

      if (!response.ok) {
        throw new Error(`Ollama request failed with status=${response.status}`);
      }

      const raw = await response.json();
      const content = raw.message?.content;
      if (!content) {
        throw new Error("Empty response from Ollama");
      }

      const parsed = JSON.parse(content);
      const baseResult: RewardResult = {
        score: clampScore(parsed.score),
        confidence:
          typeof parsed.confidence === "number"
            ? Math.max(0, Math.min(1, parsed.confidence))
            : 0,
        source: "ollama",
      };
      return calibrateRewardResult(baseResult, input);
    } catch (error) {
      return {
        score: 0,
        confidence: 0,
        source: "ollama",
        unavailableReason: String(error),
      };
    }
  }

  async summarize(input: ExperienceSummaryInput): Promise<string> {
    const tracePayload = buildSummaryTracePayload(
      input,
      700,
      this.config.experience.maxRawChars,
    );

    const prompt = [
      "Summarize an agent trajectory into reusable procedural memory for future similar tasks.",
      "Style requirements:",
      "1) Be action-oriented: describe the key action sequence and decision points.",
      "2) Be abstract: keep transferable strategy, avoid copying transient identifiers, raw message metadata, IDs, or exact sender tags.",
      "3) Be causal: include what caused success/failure and what safeguards to apply next time.",
      "4) Do not repeat the intent verbatim. Focus on strategy and lessons.",
      "5) Do not output sensitive information. Never include private user data, emails, phone numbers, home addresses, account IDs, API keys, access tokens, passwords, cookies, secrets, full local file paths, or exact command arguments containing secrets.",
      "6) If sensitive data appears in the trace, replace it with generic placeholders like [REDACTED_USER], [REDACTED_SECRET], [REDACTED_PATH].",
      "Return strict JSON only: {\"summary\": string}.",
    ].join("\n");

    try {
      const response = await fetch(`${this.config.experience.baseUrl || 'http://localhost:11434'}/api/chat`, {
        method: "POST",
        body: JSON.stringify({
          model: this.config.experience.model,
          format: "json",
          options: {
            temperature: this.config.experience.temperature,
          },
          messages: [
            { role: "system", content: prompt },
            { role: "user", content: JSON.stringify(tracePayload) },
          ],
          stream: false,
        }),
      });

      if (!response.ok) {
        throw new Error(`Ollama request failed with status=${response.status}`);
      }

      const raw = await response.json();
      const content = raw.message?.content;
      if (!content) {
        throw new Error("Empty response from Ollama");
      }

      const parsed = JSON.parse(content);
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
      const response = await fetch(`${this.config.reward.baseUrl || 'http://localhost:11434'}/api/chat`, {
        method: "POST",
        body: JSON.stringify({
          model: this.config.reward.model,
          format: "json",
          options: {
            temperature: 0,
          },
          messages: [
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
          stream: false,
        }),
      });

      if (!response.ok) {
        throw new Error(`Ollama request failed with status=${response.status}`);
      }

      const raw = await response.json();
      const content = raw.message?.content;
      if (!content) {
        throw new Error("Empty response from Ollama");
      }

      const parsed = JSON.parse(content);
      return {
        isMeaningful: parsed.isMeaningful,
        confidence: Math.max(0, Math.min(1, parsed.confidence)),
        source: "ollama",
        reason: parsed.reason?.trim() || "ollama-no-reason",
      };
    } catch (error) {
      return {
        isMeaningful: false,
        confidence: 0,
        source: "ollama",
        reason: String(error),
      };
    }
  }
}
