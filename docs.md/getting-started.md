# Getting Started

## Prerequisites

Swival requires Python 3.13 or newer and [uv](https://docs.astral.sh/uv/). If `uv` is not installed yet, you can install it with the command below.

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Installation

Install the CLI with `uv tool install --python 3.14 swival`. This places the `swival` command on your `PATH`, so you can run it from any directory. The `--python 3.14` flag makes uv download a compatible Python if the system one is older.

```sh
uv tool install --python 3.14 swival
```

### Homebrew (macOS)

On macOS you can also install through the Homebrew tap. Trust the tap first, then install:

```sh
brew trust swival/tap
brew install swival/tap/swival
```

This builds from source and pulls in Python 3.14 automatically. The first install takes a while because several dependencies compile native extensions.

### Verifying a Release

Release files are signed with [minisign](https://jedisct1.github.io/minisign/).
Each wheel and sdist on the [releases page](https://github.com/Swival/swival/releases) has a `.minisig` signature next to it.
The files on PyPI are the same files, so the same signatures cover them too.
To check what you downloaded, run this in the directory that holds the files and their signatures:

```sh
for f in swival-*.whl swival-*.tar.gz; do
  minisign -Vm "$f" -P RWQf6LRCGA9i53mlYecO4IzT51TGPpvWucNSCh1CBM0QTaLn73Y7GFO3
done
```

Builds are reproducible, so you can also rebuild a release from its tag with `git`, `make` and `uv`.
The commands below rebuild the latest release, and the checksums should match the published files exactly:

```sh
git clone https://github.com/Swival/swival
cd swival
git checkout "$(git describe --tags --abbrev=0)"
make dist
shasum -a 256 dist/*
```

## Upgrading

To upgrade an existing installation to the newest release:

```sh
uv tool upgrade swival    # if installed with uv
brew upgrade swival       # if installed with Homebrew
```

To remove it:

```sh
uv tool uninstall swival  # if installed with uv
brew uninstall swival     # if installed with Homebrew
```

## First-Run Setup

The first time you run `swival` on an interactive terminal with no config, a short setup wizard offers to walk you through picking a provider. It writes a global config file to `~/.config/swival/config.toml` with your choices stored as a default profile, so later runs need no flags. You can skip it, or choose "Don't show this again" to suppress it for good. The wizard stays out of the way whenever a config file already exists or you pass `--provider` or `--profile` explicitly, so none of the commands below will trigger it.

## Provider Quick Reference

| Provider      | Auth                                                 | Required flags                                                     |
| ------------- | ---------------------------------------------------- | ------------------------------------------------------------------ |
| `lmstudio`    | none                                                 | none                                                               |
| `llamacpp`    | none                                                 | `--provider llamacpp`                                              |
| `applefm`     | none                                                 | `--provider applefm` (experimental)                                |
| `huggingface` | `HF_TOKEN` or `--api-key`                            | `--provider huggingface --model ORG/MODEL`                         |
| `openrouter`  | `OPENROUTER_API_KEY` or `--api-key`                  | `--provider openrouter --model MODEL`                              |
| `anthropic`   | `ANTHROPIC_API_KEY` or `--api-key`                   | `--provider anthropic --model MODEL`                               |
| `google`      | `--api-key`, `GEMINI_API_KEY`, or `OPENAI_API_KEY`   | `--provider google --model MODEL`                                  |
| `geap`        | Google Cloud ADC or `GOOGLE_APPLICATION_CREDENTIALS` | `--provider geap --gcp-project ID --location REGION --model MODEL` |
| `chatgpt`     | browser auth on first run or `CHATGPT_API_KEY`       | `--provider chatgpt --model MODEL`                                 |
| `generic`     | optional `OPENAI_API_KEY`                            | `--provider generic --base-url URL --model MODEL`                  |
| `bedrock`     | AWS credential chain (`AWS_PROFILE`, env vars, IAM)  | `--provider bedrock --model MODEL`                                 |
| `command`     | none                                                 | `--provider command --model "COMMAND"`                             |

The sections below expand each provider with copy-paste commands.

## Running with LM Studio

LM Studio is the default provider and usually the fastest way to get started. Install LM Studio from [lmstudio.ai](https://lmstudio.ai/), load a tool-calling model, and start the local server from the Local Server tab. If your machine can handle it, increase the context window, because larger context gives the agent more room to reason over your codebase.

Once LM Studio is running, this is enough to start:

```sh
swival "Hello world"
```

By default, Swival connects to `http://127.0.0.1:1234`, queries LM Studio for the currently loaded model, and uses that model automatically.

## What Happens Internally

When you run a task against LM Studio, Swival first calls `/api/v1/models` to discover the loaded model and context size. It then builds a system prompt that includes tool definitions and workspace context, sends your task to the model, and enters the agent loop where the model can read files, edit files, search, and continue tool-calling until it finishes.

When the model returns a final text answer with no more tool calls, Swival prints that answer to standard output and exits.

Diagnostic logs such as turn headers, tool traces, and timing information are written to standard error, which keeps standard output clean for piping into other tools.

## Passing The Task On Stdin

If you omit the positional task and pipe stdin, Swival reads the task from stdin. On an interactive terminal with no task, Swival enters REPL mode automatically.

```sh
swival -q < objective.md

cat prompts/review.md | swival --provider huggingface --model zai-org/GLM-5.3
```

This is useful for longer prompts, reusable task files, and avoiding shell quoting.

## Running with HuggingFace

If you prefer hosted inference over running models locally, you can use the HuggingFace Inference API. Create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) if you don't have one already, then export it so Swival can authenticate.

```sh
export HF_TOKEN=hf_your_token_here
```

Pick a model that supports tool calling and pass it in `org/model` format.

```sh
swival "Hello world" --provider huggingface --model zai-org/GLM-5.3
```

This uses HuggingFace's serverless inference, which is the fastest way to try hosted models without provisioning anything. Serverless endpoints often have smaller context windows than local deployments, so long multi-turn sessions can hit context pressure sooner.

If you need more headroom, you can provision a dedicated HuggingFace endpoint and pass its URL directly. Dedicated endpoints let you use the full deployed context window.

```sh
swival "Hello world" \
    --provider huggingface \
    --model zai-org/GLM-5.3 \
    --base-url https://xyz.endpoints.huggingface.cloud \
    --api-key hf_your_key
```

For a deeper look at HuggingFace-specific options, see [Providers](providers.md).

## Running with OpenRouter

OpenRouter gives you access to models from many providers through a single API key. Sign up at [openrouter.ai](https://openrouter.ai/) and grab your API key from the dashboard.

```sh
export OPENROUTER_API_KEY=sk_or_your_token_here
```

Then pass the model you want to use. OpenRouter has both free and paid tiers.

```sh
swival "Hello world" --provider openrouter --model z-ai/glm-5.3
```

OpenRouter models vary widely in context limits. When `--max-context-tokens` is not set, Swival looks the window up in LiteLLM's model registry; set it explicitly if your model is not listed there or you want a lower cap.

```sh
swival "Hello world" \
    --provider openrouter \
    --model z-ai/glm-5.3 \
    --max-context-tokens 131072
```

For a deeper look at OpenRouter-specific options, see [Providers](providers.md).

## Running with Anthropic

To use Claude models directly, create an API key in the [Claude Console](https://platform.claude.com/settings/keys) and export it.

On a Max or Team plan, create the key in the Console organization linked to your plan, so its included monthly API credits pay for it.

Otherwise, usage is billed per token.

```sh
export ANTHROPIC_API_KEY=sk-ant-your-key-here
swival "Hello world" --provider anthropic --model claude-opus-5-5
```

See [Providers](providers.md#anthropic) for extended thinking, gateways, and billing details.

## Running with Google Gemini

If you want to use Gemini through Google's API, use the `google` provider. Authentication comes from `--api-key`, `GEMINI_API_KEY`, or `OPENAI_API_KEY`.

```sh
export GEMINI_API_KEY=...
swival "Hello world" --provider google --model gemini-3.8-flash
```

Swival routes this through Google's OpenAI-compatible endpoint and will try to auto-detect the context window when `--max-context-tokens` is not set.

For a deeper look at Google-specific options, see [Providers](providers.md).

## Running with Google AI Pro / Google AI Ultra

If you have a Google AI Pro or Google AI Ultra subscription, there are two ways to use it with Swival:

### 1. Via Antigravity's official ACP server (`agy acp`)

To use Antigravity directly from Swival, install the Antigravity CLI (`agy`), sign in once with `agy acp --login` (or `agy`), and connect Swival as an interactive ACP client:

```sh
swival --acp-agent "agy acp --dangerously-skip-permissions"
```

You can also save it as a profile in `~/.config/swival/config.toml`:

```toml
[profiles.agy]
acp_agent = "agy acp --dangerously-skip-permissions"
model = "gemini-4-neon"
reasoning_effort = "high"
acp_mode = "default"
```

Drop `--dangerously-skip-permissions` if you want to approve tool calls interactively.

Then start it with `swival --profile agy`. Inside the REPL, use `/model`, `/mode`, and `/effort` to switch settings mid-session. Swival acts as an interactive terminal client while the unmodified `agy acp` binary owns the agent loop, tools, and Google sign-in. See the [Google AI Developers Forum thread on official Antigravity ACP clients](https://discuss.ai.google.dev/t/tos-clarification-is-t3-code-official-antigravity-acp-agent-permitted-under-the-antigravity-terms-of-service/192027/2) for Terms of Service discussion. The external agent's own permission model applies here (Swival's `--files`, `--commands`, `--yolo`, and `--sandbox` flags are rejected). See [ACP](acp.md) for details.

### 2. Via your included monthly Google Cloud credits

If you want Gemini to drive Swival's own agent loop, tools, skills, and compaction, claim the monthly Google Cloud credits included with your Google AI Pro / Ultra plan in [Google AI Studio](https://aistudio.google.com/) (via the Google Developer Program) and use an API key with `--provider google`, or Google Cloud credentials with `--provider geap`:

```sh
export GEMINI_API_KEY=...
swival "Hello world" --provider google --model gemini-3.8-flash
```

This draws from your metered monthly credits rather than Antigravity's flat quota. See [Providers](providers.md#google-gemini-api) for more options.

## Running with GEAP (Gemini Enterprise Agent Platform / Vertex AI)

For Google Cloud enterprise setups, the `geap` provider routes through Vertex AI using Application Default Credentials. No API key is needed. `--provider vertexai` is accepted as an alias.

`--model`, `--gcp-project`, and `--location` are required. `--gcp-project` can also come from `GOOGLE_CLOUD_PROJECT`.

```sh
gcloud auth application-default login
swival "Hello world" \
    --provider geap \
    --gcp-project my-gcp-project \
    --location us-central1 \
    --model gemini-3.1-pro
```

For service accounts, set `GOOGLE_APPLICATION_CREDENTIALS` to the JSON key path instead of running `gcloud auth`.

For a deeper look at GEAP-specific options, see [Providers](providers.md).

## Running with Any OpenAI-Compatible Server

If you're running llama.cpp, use the `llamacpp` provider — it auto-discovers the loaded model and defaults to `http://127.0.0.1:8080`:

```sh
swival --provider llamacpp "Hello world"
```

For ollama, mlx_lm.server, vLLM, DeepSeek API, or any other server that exposes an OpenAI-compatible API, use the generic provider. Both `--model` and `--base-url` are required:

```sh
swival "Hello world" \
    --provider generic \
    --base-url http://127.0.0.1:8080 \
    --model my-model
```

No API key is needed for most local servers. If your server requires one, pass `--api-key` or set `OPENAI_API_KEY`.

For a deeper look at provider options and server-specific examples, see [Providers](providers.md).

## Running with ChatGPT Plus/Pro

If you have a ChatGPT Plus or ChatGPT Pro subscription and want to use OpenAI's models without a separate API key, the `chatgpt` provider authenticates through an OAuth device-code flow using your existing subscription.

```sh
swival "Hello world" --provider chatgpt --model gpt-6.2-sol
```

On the first run, Swival will print a URL and a code. Open the URL in your browser, enter the code, and authorize. After that, tokens are cached locally and you won't be prompted again.

`--model` is required -- there is no default. Supported model names can change over time, so check [Providers](providers.md) if you need the current naming.

For a deeper look at ChatGPT Plus/Pro-specific options, see [Providers](providers.md).

## Running with AWS Bedrock

If you use AWS, the `bedrock` provider connects to models hosted on Bedrock using your existing AWS credentials. No API key is needed — Swival picks up credentials from environment variables, `~/.aws/credentials`, IAM roles, and SSO.

```sh
export AWS_REGION_NAME=us-east-2
swival "Hello world" --provider bedrock --model global.anthropic.claude-opus-5-5
```

To use a named profile, pass `--aws-profile` or set `AWS_PROFILE`. Note: the region env var is `AWS_REGION_NAME`, not `AWS_DEFAULT_REGION`.

For a deeper look at Bedrock-specific options, see [Providers](providers.md).

## Where To Go Next

If you want the full command surface and mode behavior, continue with [Usage](usage.md). If you want a deeper look at built-in capabilities, read [Tools](tools.md). If you need to understand trust boundaries before enabling stronger actions, read [Safety and Sandboxing](safety-and-sandboxing.md).

If you want to understand how Swival fits large tasks into small context windows, read [Context Management](context-management.md). If you want to connect external tool servers via MCP, see [MCP](mcp.md). If you want to browse the web, see [Web Browsing](web-browsing.md).

If you want to connect to remote agents via the A2A protocol, or expose Swival as an A2A server, see [A2A](a2a.md). If you want to drive Swival from an ACP-aware editor such as Zed or `agent-client-protocol.nvim`, or connect Swival as an ACP client to an external agent like `agy acp`, see [ACP](acp.md).

If you want the operating system to enforce what the agent can touch, with optional rollback, read [Using Swival with nono](nono.md).
If you want to run a staged security audit over your codebase, see [Security Audit](audit.md).
