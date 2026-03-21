import type { SelfEvolveConfig } from "./types.js";
import { Judge } from "./providers/common.js";
import { OpenAIProvider } from "./providers/openai.js";
import { OllamaProvider } from "./providers/ollama.js";
import { GatewayProvider, OpenClawGateway } from "./providers/gateway.js";

export type IntentDecision = {
  isMeaningful: boolean;
  confidence: number;
  source: string;
  reason: string;
};

const NON_INTENT_SHORT_PHRASES = new Set([
  "ok",
  "okay",
  "yes",
  "no",
  "yep",
  "nope",
  "thanks",
  "thank you",
  "got it",
  "sure",
  "是的",
  "不是",
  "好的",
  "好",
  "行",
  "嗯",
  "谢谢",
  "很好",
  "可以",
]);

function normalize(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function isOnlySymbolsOrEmoji(text: string): boolean {
  if (text.trim().length === 0) {
    return true;
  }
  return !/[\p{L}\p{N}]/u.test(text);
}

function rulePrecheck(intent: string): IntentDecision | null {
  const trimmed = intent.trim();
  if (!trimmed) {
    return {
      isMeaningful: false,
      confidence: 1,
      source: "rule",
      reason: "empty-intent",
    };
  }
  if (isOnlySymbolsOrEmoji(trimmed)) {
    return {
      isMeaningful: false,
      confidence: 0.95,
      source: "rule",
      reason: "symbols-or-emoji-only",
    };
  }
  const normalized = normalize(trimmed);
  if (!normalized) {
    return {
      isMeaningful: false,
      confidence: 0.95,
      source: "rule",
      reason: "normalized-empty",
    };
  }
  if (normalized.length <= 8 && NON_INTENT_SHORT_PHRASES.has(normalized)) {
    return {
      isMeaningful: false,
      confidence: 0.9,
      source: "rule",
      reason: "short-acknowledgement",
    };
  }
  return null;
}

export class IntentJudge {
  private readonly provider: Judge | null = null;

  constructor(private readonly config: SelfEvolveConfig, gateway?: OpenClawGateway) {
    if (config.reward.provider === "openai" && config.reward.apiKey) {
      this.provider = new OpenAIProvider(config, 'reward');
    } else if (config.reward.provider === "ollama") {
      this.provider = new OllamaProvider(config);
    } else if (config.reward.provider === "gateway" && gateway) {
      this.provider = new GatewayProvider(config, gateway);
    }
  }

  async judge(intent: string): Promise<IntentDecision> {
    const precheck = rulePrecheck(intent);
    if (precheck) {
      return precheck;
    }
    if (!this.provider) {
      return {
        isMeaningful: false,
        confidence: 0,
        source: "unavailable",
        reason: "provider-unavailable",
      };
    }
    return this.provider.judge(intent);
  }
}

