import type { SelfEvolveConfig } from "./types.js";
import { Scorer } from "./providers/common.js";
import { OpenAIProvider } from "./providers/openai.js";
import { OllamaProvider } from "./providers/ollama.js";
import { GatewayProvider, OpenClawGateway } from "./providers/gateway.js";

export type RewardInput = {
  userFeedback: string;
  intent: string;
  assistantResponse: string;
  toolSignals?: {
    toolCalls: number;
    toolFailures: number;
    toolSuccessRate: number;
    hasToolError: boolean;
  };
};

export type RewardResult = {
  score: number;
  confidence: number;
  source: string;
  unavailableReason?: string;
};

export function clampScore(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.max(-1, Math.min(1, value));
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.max(0, Math.min(1, value));
}

const EXPLICIT_POSITIVE_PATTERNS = [
  /\b(thanks|thank you|great|good job|works|worked|fixed|resolved|perfect)\b/i,
  /(谢谢|很好|不错|可以了|解决了|搞定了|赞|牛)/,
];

const IMPLICIT_NEGATIVE_PATTERNS = [
  /\b(not working|doesn'?t work|still broken|try another way|another approach|problem)\b/i,
  /(有问题|换个方法|换一种|还是不行|不对|没解决|报错|失败)/,
];

function hasPattern(text: string, patterns: RegExp[]): boolean {
  return patterns.some((pattern) => pattern.test(text));
}

function looksLikeNewRequest(text: string): boolean {
  const cleaned = text.trim().toLowerCase();
  if (!cleaned) {
    return false;
  }
  if (cleaned.includes("?") || cleaned.includes("？")) {
    return true;
  }
  const starters = [
    "帮我",
    "请",
    "请你",
    "how ",
    "what ",
    "why ",
    "can you",
    "could you",
    "show me",
    "list ",
  ];
  return starters.some((prefix) => cleaned.startsWith(prefix));
}

export function calibrateRewardResult(
  result: RewardResult,
  input: RewardInput,
): RewardResult {
  if (result.source === "unavailable") {
    return result;
  }
  const feedback = input.userFeedback.trim();
  if (!feedback) {
    return { ...result, score: 0, confidence: 0 };
  }

  const explicitPositive = hasPattern(feedback, EXPLICIT_POSITIVE_PATTERNS);
  const implicitNegative = hasPattern(feedback, IMPLICIT_NEGATIVE_PATTERNS);
  const newRequest = looksLikeNewRequest(feedback);
  const toolCalls = Math.max(0, input.toolSignals?.toolCalls ?? 0);
  const hasSignals = toolCalls > 0;
  const toolSuccessRate = hasSignals ? clamp01(input.toolSignals?.toolSuccessRate ?? 0) : 0;
  const hasToolError = hasSignals && Boolean(input.toolSignals?.hasToolError);

  let score = clampScore(result.score);
  let confidence = clamp01(result.confidence);

  if (newRequest && !explicitPositive && !implicitNegative) {
    score = clampScore(score * 0.2);
    confidence = Math.min(confidence, 0.45);
  }

  if (implicitNegative) {
    const penaltyFloor = hasSignals && (hasToolError || toolSuccessRate < 0.5) ? -0.7 : -0.45;
    score = Math.min(score, penaltyFloor);
    confidence = Math.max(confidence, 0.72);
  }

  if (explicitPositive) {
    if (hasSignals && !hasToolError && toolSuccessRate >= 0.9) {
      score = Math.max(score, 0.6);
      confidence = Math.max(confidence, 0.72);
    } else if (hasSignals && hasToolError) {
      confidence = Math.min(confidence, 0.6);
    }
  }

  if (!explicitPositive && hasSignals && hasToolError && score > 0.3) {
    score = clampScore(score * 0.65);
    confidence = Math.min(confidence, 0.65);
  }

  return {
    ...result,
    score: clampScore(score),
    confidence: clamp01(confidence),
  };
}

export class RewardScorer {
  private readonly provider: Scorer | null = null;

  constructor(private readonly config: SelfEvolveConfig, gateway?: OpenClawGateway) {
    if (config.reward.provider === "openai" && config.reward.apiKey) {
      this.provider = new OpenAIProvider(config, 'reward');
    } else if (config.reward.provider === "ollama") {
      this.provider = new OllamaProvider(config);
    } else if (config.reward.provider === "gateway" && gateway) {
      this.provider = new GatewayProvider(config, gateway);
    }
  }

  async score(input: RewardInput): Promise<RewardResult> {
    if (!input.userFeedback.trim()) {
      return { score: 0, confidence: 0, source: "unavailable", unavailableReason: "empty-feedback" };
    }
    if (!this.provider) {
      return {
        score: 0,
        confidence: 0,
        source: "unavailable",
        unavailableReason: "provider-unavailable",
      };
    }
    return this.provider.score(input);
  }
}
