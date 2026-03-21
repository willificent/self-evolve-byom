# Self Evolve (Privacy First Fork) 🦞🛡️

![Self Evolve Logo](assets/logo.png)

> A privacy-hardened fork of the self-evolving OpenClaw plugin. All remote synchronization and external telemetry features have been completely removed. Your episodic memory stays on **your** server.

---

## 🔒 Privacy Hardening

This fork was created to ensure that episodic memories—which often contain sensitive interaction context, tool traces, and summarized trajectories—never leave your local environment.

### What was removed:
- **No Remote Sync:** The `remote` client and `self-evolve.club` API integration have been completely stripped from the codebase.
- **No telemetry:** No registration, ingestion, or search calls to external memory pools.
- **No external feedback:** Reward scores are used only for local Q-value updates.

### What remains:
- **Local Learning:** MemRL-style reinforcement learning over your local episodic memory.
- **BYOM (Bring Your Own Model):** Full support for using your local Ollama or OpenClaw Gateway models for reward scoring and summarization.
- **Semantic Retrieval:** prepends relevant past experiences to your prompt context based on local vector similarity.

---

## 🚀 Quick Start

1. **Install plugin**
   ```bash
   git clone https://github.com/willificent/self-evolve-byom
   openclaw plugins install ./self-evolve-byom
   ```

2. **Configure (OpenClaw Gateway)**
   We recommend using the `gateway` provider to leverage your existing models without extra API keys:
   ```json
   "self-evolve": {
     "enabled": true,
     "config": {
       "reward": {
         "provider": "gateway",
         "model": "ollama-cloud/minimax-m2.7:cloud"
       },
       "experience": {
         "summarizer": "gateway",
         "model": "ollama-cloud/glm-5:cloud"
       }
     }
   }
   ```

3. **Restart Gateway**
   ```bash
   openclaw gateway restart
   ```

---

## 🛠️ Components

### Reward Scorer
Evaluates user feedback to assign a reward signal (-1 to 1). Highly effective with emotional-intelligence-heavy models like MiniMax or Qwen.

### Intent Judge
Decides if a user prompt is a meaningful task worth remembering (rule-based + LLM validation).

### Experience Summarizer
Condenses long conversation trajectories and tool traces into reusable "strategy" memories. 

### Episodic Store
A simple, file-backed JSON database located at `~/.openclaw/state/plugins/self-evolve/episodic-memory.json`.

---

## 📜 License

MIT (Original by longmans, Privacy Fork by [willificent](https://github.com/willificent)).
