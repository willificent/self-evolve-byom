# TODO: Bring Your Own Model (BYOM) Support

The original `self-evolve` plugin was designed for OpenClaw but hardcoded to OpenAI for structured output. This fork adds provider flexibility.

## Current State

Three components are OpenAI-locked:
- `src/reward.ts` — RewardScorer (feedback scoring)
- `src/intent.ts` — IntentJudge (meaningfulness classification)
- `src/experience.ts` — ExperienceSummarizer (trajectory summarization)

One component is flexible:
- `src/embedding.ts` — Already supports `provider: "openai" | "hash"`

## Planned Changes

### 1. Update Config Schema

**File:** `openclaw.plugin.json`

Add `provider` enum to reward, experience, and embedding:
```json
"reward": {
  "provider": { "enum": ["openai", "ollama", "gateway"] },
  "model": { "type": "string" },
  "baseUrl": { "type": "string" },
  "apiKey": { "type": "string" }
}
```

### 2. Create Provider Abstraction

**New file:** `src/providers/common.ts`
```typescript
export interface ScorerProvider {
  score(input: RewardInput): Promise<RewardResult>;
}

export interface JudgeProvider {
  judge(intent: string): Promise<IntentDecision>;
}

export interface SummarizerProvider {
  summarize(input: ExperienceSummaryInput): Promise<string>;
}
```

### 3. Implement Providers

| File | OpenAI | Ollama | Gateway |
|------|--------|--------|---------|
| `src/reward.ts` | `OpenAIRewardScorer` | `OllamaRewardScorer` | `GatewayRewardScorer` |
| `src/intent.ts` | `OpenAIIntentJudge` | `OllamaIntentJudge` | `GatewayIntentJudge` |
| `src/experience.ts` | `OpenAISummarizer` | `OllamaSummarizer` | `GatewaySummarizer` |

### 4. Ollama Provider Pattern

```typescript
class OllamaRewardScorer implements ScorerProvider {
  async score(input: RewardInput): Promise<RewardResult> {
    const response = await fetch(`${this.baseUrl}/api/chat`, {
      method: 'POST',
      body: JSON.stringify({
        model: this.model,
        format: 'json',
        messages: [...]
      })
    });
    const parsed = RewardSchema.parse(JSON.parse(response));
    return parsed;
  }
}
```

### 5. Gateway Provider Pattern

Uses OpenClaw's internal API to call any configured model:
```typescript
class GatewayRewardScorer implements ScorerProvider {
  async score(input: RewardInput): Promise<RewardResult> {
    const response = await this.openclawApi.chatCompletion({
      model: this.model, // e.g., "ollama-cloud/gemma3:27b-cloud"
      messages: [...],
      response_format: { type: 'json_object' }
    });
    return RewardSchema.parse(JSON.parse(response));
  }
}
```

### 6. Retry Logic

Add retry wrapper for models that produce malformed JSON:
```typescript
async function withRetry<T>(fn: () => Promise<T>, retries = 3): Promise<T> {
  for (let i = 0; i < retries; i++) {
    try {
      return await fn();
    } catch (e) {
      if (i === retries - 1) throw e;
      // Wait and retry
      await new Promise(r => setTimeout(r, 500 * (i + 1)));
    }
  }
}
```

### 7. Update `config.ts`

Parse new provider options:
```typescript
const rewardProvider =
  rewardRaw.provider === "openai" || 
  rewardRaw.provider === "ollama" || 
  rewardRaw.provider === "gateway"
    ? rewardRaw.provider
    : DEFAULT_CONFIG.reward.provider;
```

## Recommended Model Configurations

| Component | Local (Free) | Cloud (Cheap) | Notes |
|-----------|--------------|---------------|-------|
| Reward | `Qwen3-4B-Instruct:latest` | `gemma3:27b-cloud` | Simple bounded task |
| Intent | `Qwen3-4B-Instruct:latest` | `gemma3:27b-cloud` | Binary classification |
| Summarizer | `Qwen3-4B-Instruct:latest` | `glm-5:cloud` | More complex, needs quality |
| Embedding | `hash` (built-in) | — | Already works |

## Files to Modify

1. `openclaw.plugin.json` — Add provider enums
2. `src/config.ts` — Parse new providers
3. `src/reward.ts` — Add Ollama/Gateway scorers
4. `src/intent.ts` — Add Ollama/Gateway judges
5. `src/experience.ts` — Add Ollama/Gateway summarizers
6. `src/providers/common.ts` — New file, provider interface
7. `src/providers/ollama.ts` — New file, Ollama implementations
8. `src/providers/gateway.ts` — New file, Gateway implementations

## Estimated Effort

- **Code changes:** ~200-300 lines new, ~100 lines modified
- **Testing:** ~1-2 hours
- **Total:** ~4-6 hours for someone familiar with the codebase

## Testing Strategy

1. Unit tests for each provider
2. Integration test with local Ollama
3. Integration test with cloud models
4. Fallback test (invalid JSON → retry → success)