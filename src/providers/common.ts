import { RewardInput, RewardResult } from "../reward.js";
import { ExperienceSummaryInput } from "../experience.js";
import { IntentDecision } from "../intent.js";

export interface Scorer {
  score(input: RewardInput): Promise<RewardResult>;
}

export interface Summarizer {
  summarize(input: ExperienceSummaryInput): Promise<string>;
}

export interface Judge {
  judge(intent: string): Promise<IntentDecision>;
}
