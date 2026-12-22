# Changelog

All notable user-facing changes to Swival.

## Unreleased

- Long tasks with recent Claude models no longer stop with "Invalid `signature` in `thinking` block".
  Claude refuses its old thinking once the history has been compacted, so Swival now drops it and keeps going.
- New Claude models, such as `claude-opus-5-6`, now get their real context window with the Anthropic and OpenRouter providers.
  Swival assumed 200K tokens instead of 1M, so it compacted the history much too early.
- Secrets are better protected:
  - `/restore` and `/audit` now respect `encrypt_secrets` and `llm_filter`.
  - AWS-style keys at the start of a line in tool calls, and custom tokens with a `-` or `_`, are now encrypted.
  - If the removal of API keys from an old `cache.db` file was interrupted, it now finishes the next time.
- `run_python` is not available with `--commands ask` any more, because it could run code without asking.
- Commands now run under their own name, even if they are links.
  Before, `cargo` started `rustup`, and the `python` of a virtualenv couldn't find its packages.
- `/audit` fixes:
  - It must be started from the root of the repository. From a subdirectory, it could review the wrong files.
  - You can commit while it runs, without changing what is being reviewed.
  - If the model refuses to give the details of a finding, the finding is kept, and `--resume` tries again.
  - Ctrl+C really stops it, instead of sending the remaining files to the model first. Same thing for `/simplify`.
  - Patches work with any Git diff settings.
  - You can use quotes in the REPL, as in `/audit '*.rs' '*.toml'`.
- `fetch_url` doesn't change JSON, YAML, source code and other plain text any more, and accepts URLs with accents or spaces.
- `outline` works with files indented with tabs, such as Go code, and respects the output limit.
- Compaction doesn't remove an image before the model has seen it, and keeps the most recent checkpoints instead of the oldest ones.
  `/clear` also forgets the checkpoints of the previous conversation.
- `trace_dir` works in config files, and `--no-subagents` and `--system-prompt` win over the config.
- `--serve` and `--acp` use `aws_profile` and `user_agent`.
- `--sandbox nono` gives read access to the `--add-dir-ro` and `--skills-dir` directories.
- All the tools of an MCP server are available, even if it lists them over several pages.
- A2A 1.0 works, including with agents and clients made with the official SDK.
  - Older Swival versions used another message format, so update both sides together.
  - The server requires the `A2A-Version: 1.0` header.
  - It also supports `returnImmediately`, `SubscribeToTask` and pages in `ListTasks`, and a task keeps running if its client disconnects.
  - `serve_skills` entries accept `tags`.
  - An agent that rejects one request is not disabled any more.
  - The default `--serve` address works from other machines.
- `/model` accepts OpenRouter variants such as `:nitro`.
- Output that isn't UTF-8 doesn't end the REPL any more after `!!` or a custom command.

## 2.0.0

- `/audit` no longer turns a model's refusal into "no findings".
  When the model refuses to review a file, the file is retried, then reported as failed with the beginning of the model's reply.
  Use `/audit --resume` to try again, for example with another model.
  A refusal while double-checking a finding no longer counts as a vote against it either.
- When the server can't process an image the model just opened, Swival now drops the image, tells the model, and keeps going.
  Before, it retried the same request a few times and then gave up.
  This happened with mlx-serve, which answers "media encoding failed" when it runs out of GPU memory.
- Warnings about parameters a provider doesn't support, such as the reasoning effort with Hugging Face, are now shown once instead of on every request.
- Fixed two file editing bugs: a search for blank text could insert content into an empty file, and replacing the second of two identical lines could fail in files with Windows line endings.
- The providers page now explains how to use a Google AI Pro or Ultra subscription with Swival.

## 1.9.9

- ChatGPT requests now send a per-session prompt cache key, so turns within the same session reuse the prompt cache instead of starting fresh on every request.
- Compaction and continue-file summaries now give reasoning models a larger output budget and discard responses cut off by the token limit instead of saving truncated thoughts.
  Summary requests also forward the configured user agent.
- Built-in tool parameter descriptions are shorter, cutting per-turn input token overhead.

## 1.9.8

- The REPL status line and input frame look way better during turns.
- In the interactive ACP client, plan updates and tool completions no longer interrupt a response that's already streaming.
- Fixed comma-separated `--commands` allowlists in `--acp` and `--serve` modes (#45).
  Empty `--commands` values now produce an error. Use `--commands none` to disable command execution.

## 1.9.7

- Swival can now act as an interactive ACP client with `--acp-agent CMD` (for example `swival --acp-agent "agy acp"` to use a Google AI Pro/Ultra plan with Swival, or another `swival --acp` instance).
  ACP agents can be saved as regular named profiles (`acp_agent`, `acp_mode`), and support (automatic) model switching.
- You can now steer the model while it works in the REPL.
  Type a correction and press `Alt+Enter` to have the model act on it after the current step, without waiting for the whole task to finish.
  Pressing `Enter` still queues your message for after the task.
- AgentFS support is gone, since the project no longer seems to be maintained.
  This removes the `agentfs` sandbox mode, `--sandbox-session`, `--sandbox-strict-read`, `--no-sandbox-auto-session`, their config keys and `Session` arguments, and the AgentFS fields in JSON reports.
  Use `--sandbox nono` if you need OS-level isolation.
- `Session` now rejects an unknown `sandbox` value instead of quietly running with only the built-in checks.

## 1.9.6

- The ChatGPT provider now supports `gpt-6.2-astra` and `gpt-6.2-sol`. Both appear in the `/model` picker even if LiteLLM hasn't listed them yet.

## 1.9.5

- ChatGPT provider: `think` and `snapshot` are no longer offered to this provider, since the backend rejects those tool calls as a usage-policy violation. When the provider refuses a request, the retry lowers the reasoning effort to "low" instead of resending the same prompt, and forced tool choices are retried without the force if the provider refuses them.

## 1.9.4

- The `/model` picker now always shows a picker UI and can list Bedrock models. Favorites and recents are remembered per provider, and a `tools-only` filter hides models known not to support function calling. Hugging Face models can be searched hub-wide with ``Ctrl+S``.
- Built-in support for herdr-core (herdr-app) has been added. Swival reports working, idle, and blocked states to compatible terminals, so your window title and status line update as it works.
- Lifecycle hooks now support a `task_done` event, emitted after interactive tasks and background loop turns. Scripts receive metadata about task outcomes, commands, and goal status through `SWIVAL_*` environment variables.
- MCP server startup is now capped at 10 seconds (configurable), and MCP schema flattening and repeat-loop protection are always enabled.

## 1.9.3

- `--self-review` and `--reviewer` can now be used in the REPL, so that the model always verifies that its own changes are correct. Enable this, and the output quality immediately improves, even during interactive sessions.
- `--report` now records a short reason when a review fails, and counts review rounds in REPL sessions too.

## 1.9.2

- Long Claude sessions are now cheaper. Once the model has replied, Swival now caches the conversation so far, not just the system prompt, on Anthropic, OpenRouter, Bedrock, and Vertex AI.
- Claude models on Vertex AI (`geap`) now use prompt caching.
- With the Anthropic API, tool definitions are now cached separately, so new sessions and subagents can reuse them.
- When a file write, edit, or delete fails, Swival now skips the tool calls the model sent after it, since they assumed the change worked.

## 1.9.1

- Fixed file-descriptor exhaustion and repeated event-loop cleanup tracebacks during streamed replies, especially on macOS with its default open-file limit. Swival now disables unused LiteLLM per-chunk streaming logging.

## 1.9.0

- Added the `anthropic` provider for Claude through the Anthropic API. Use `--provider anthropic --model MODEL` with `ANTHROPIC_API_KEY` or `--api-key`. It supports model browsing, context-window discovery, prompt caching, cost reporting, and extended thinking through `--reasoning-effort`.
- Added optional automatic model routing with `--model-routing` or `model_routing = true`. A configured decision model chooses among at least two profiles with descriptions at the start of each task, including subagent tasks. Limit the choices with `routing_profiles`, and control routing in the REPL with `/route`, `/route on`, and `/route off`. Explicit model, provider, or profile choices pause routing. Routing sends the request and a conversation excerpt to the decision service; switching profiles sends the conversation history to the selected chat provider.
- Added a built-in `web_search` tool that works without an account or API key. It returns a few results with the passages that best match the query, small enough for small context windows. Queries go to free search services: Parallel, Keenable, Exa and Tavily. Turn it off with `--no-web-search` or `web_search = false`, or pick the services with `web_search_providers`. `llm_filter` sees every query, and queries that look like they contain a credential are refused.
- Token counting now uses bundled tokenizer data by default and falls back to estimates after a two-second loading timeout, avoiding startup stalls on slow or offline connections.
- When a decision request fails because the service cannot be reached, times out, or is unavailable, `decide` now asks the agent to continue without decision-model results.
- `--reviewer-mode` now hides `.swival/HISTORY.md` from its tools and does not append to it, keeping past agent answers out of the review evidence. This also applies to `--self-review`.

## 1.0.48

- Added optional decision models alongside the chat model through `--decision-model`, including hosted Jev and local Clef servers. The `decide` tool returns yes/no probabilities, classifications, and scores. Use `--decision-base-url` and `--decision-api-key` for a custom server, or `--no-decisions` to disable a configured model. These settings are also available in config and the Python `Session` API.
- `--reviewer-mode` and `--self-review` now let the reviewer inspect workspace files through a read-only tool loop. Reviewers can read, list, search, and outline files, but cannot edit files, run commands, or fetch URLs. These restrictions apply even with `--yolo`; external reviewer scripts remain unchanged.
- Swival now updates herdr's activity indicator automatically: working during turns, blocked during command approval, and idle between turns. It clears its status on exit, and nested Swival processes leave the parent's status alone.
- When the model's context window is unknown, the instruction budget is now 8,192 tokens instead of 2,048.

## 1.0.47

- `run_python` can now call MCP tools explicitly allowed with a server's `python_tools` setting. Code snippets can page, filter, and combine tool results before returning only printed output to the model.
- MCP tool results now pass structured-only data to the model and summarize resource links, images, and audio. JSON-RPC errors and invalid responses no longer degrade an otherwise working server. Server-controlled error text now appears under the untrusted-content label.
- The default turn limit is now 200 in the REPL and 250 in one-shot mode.
- `run_command`, `run_shell_command`, and `run_python` timeouts can now reach two hours.
- Command exit codes now appear before spilled-output previews and in reports and traces. A nonzero exit code no longer marks a successful tool dispatch as a failure.
- Repeated unchanged todo reminders now back off from 3 to 6, 12, and then 24 turns.
- The agent now corrects understood tool errors without an extra `think` call. It also groups independent file edits and applies same-file edits from bottom to top.

## 1.0.46

- Provider calls now retry OpenAI's “Invalid prompt” rejection when it says the prompt was flagged as potentially violating its usage policy.
- Waiting to collect a subagent result now shows an initial progress note and updates every 15 seconds, including elapsed time and the number of background agents still running.
- Malformed tool-call feedback now summarizes removed unknown parameters instead of reporting each field separately, and lists the allowed parameters in correction messages.
- Default communication guidance now emphasizes matching the requested language, readable prose, and direct answers. No one likes robotic AI-generated prose.
- Swival no longer injects a reminder to use `think` after the model first changes a file without using it.

## 1.0.45

- Large MCP tool catalogs now load schemas on demand through `tool_search`, leaving more context available for the conversation. Loaded schemas remain available in later turns; set `defer_mcp_schemas = false` in config to send all schemas from the start.
- JSON reports now include an `exposure` breakdown showing how much input comes from tool results, tool schemas, conversation history, and summaries across requests. These estimates account for content sent repeatedly and help identify what is consuming context; they are separate from provider usage and billing figures.
- Added `--provider-timeout` to set the provider request timeout in seconds and `--initial-tool-choice required` to request a tool call on the first model request. Both options are also available in config and the Python `Session` API.
- Recovery now recognizes XML calls named after an available tool when a model emits them as plain text. Follow-up requests after leaked tool calls or announced actions now require tool use when tools are available and the provider supports it.
- File reads and `grep` now mark clipped lines with the number of omitted characters. `edit_file` refuses replacements that end exactly at the display cutoff of a longer line, preventing edits copied from truncated output from silently leaving the hidden suffix behind.
- Concurrent `edit_file` calls within a Swival session now serialize edits to the same file, preventing agents and subagents from silently overwriting each other's changes.
- `outline` line numbers now agree with the file-reading and editing tools even when a file contains form feeds or Unicode line separators.
- The ChatGPT model picker now includes `gpt-6-astra`, `gpt-6-luna`, and `gpt-6-sol`.
- LM Studio no longer reloads a model when its loaded context window already meets or exceeds the requested size.

## 1.0.44

- `CLAUDE.md` and `AGENTS.md` are loaded in full: if they do not fit, Swival stops with a message naming the files instead of trimming them. `--instructions-full` loads them regardless, an unreadable file is reported and skipped, and loaded rules now survive context compaction.
- `/remember` and `/init` now take effect in the running session, not just the next one. If the change cannot be applied, Swival prints the exact line and file and holds back model turns until you fix it.
- Without tokenizer data, context sizes are now treated as estimates: Swival warns once, and no longer compacts or clamps output on a guess.
- Added `/reasoning` to inspect or change the reasoning effort during a REPL session. `/reasoning LEVEL` applies to the next turn and subsequently spawned subagents, `/reasoning -` restores the previous level, and selecting a profile restores that profile's setting.
- If a model rejects a prompt containing an image, Swival now removes the image and retries the request as text-only. A model-wide vision rejection also withdraws `view_image` for that endpoint and model for the rest of the process, while a rejection specific to one image leaves the tool available.
- The `generic` provider now sends stable `x-opencode-session` and `x-opencode-client` headers to `opencode.ai`, allowing the OpenCode Go service to keep related turns, retries, compactions, and worktree calls in one session. `/clear`, `/new`, and subagents start independent sessions.
- Automatic Git metadata collection and `/audit` now ignore repository-configured hooks, filesystem monitors, filters, diff helpers, text conversion, and alternate attribute sources. This prevents a received directory with a preserved malicious `.git/config` from running code before a prompt or during an audit.
- `grep` include globs now honor their directory components, and recursive searches skip FIFOs and other special files instead of risking a hang. Token counting also accepts text containing reserved-token spellings such as `<|endoftext|>` and falls back to conservative byte counting when the tokenizer data is unavailable offline.
- Regenerating an existing config with `--init-config` now preserves all recognized settings, inline nested tables, quoted keys, and escaped control characters instead of silently dropping or corrupting values that are absent from the current template. Relative command-provider model paths inside profiles are now resolved relative to the config file, and switching profiles correctly replaces a profile-specific `user_agent`.
- A2A request bodies are now size-limited while they stream, so clients cannot bypass the configured limit by omitting or understating `Content-Length`.
- Automatic correction for a single-model server is now scoped to the endpoint as well as the requested model, preventing a correction learned from one server from changing requests sent to another.
- `--no-subagents` is now honored even when the context window would otherwise auto-enable subagents, and an outer Ctrl-C is reported to lifecycle exit hooks as an interruption with status 130.
- `/audit` now preserves tracked Git pathnames containing newlines and treats unreadable files as failed evidence instead of silently omitting them from deep review.

## 1.0.43

- The REPL has been redesigned. You can now type or edit the next message during a turn; Enter queues it and queued messages run in order once the turn finishes. Ctrl-C interrupts the running turn and moves any queued messages back into the editor instead of running them unattended.
- `/loop` iterations in the REPL now fire on schedule while you are idle at the prompt, instead of waiting for your next command.
- The `Session` object was not reaching the agent loop in REPL mode, so a context window learned from a provider rejection was not remembered. Fixed.
- Updated google-cloud-aiplatform to 2.0, whose wheels no longer require a local Rust build on newer Python versions.

## 1.0.42

- Added `/btw <question>` for one-off REPL side questions. It uses an isolated copy of the current context, then discards its transcript and session-state changes. Costs still count, and external effects persist.
- Goal mode now continues correctly after tool use or response recovery. New prompts, `/continue`, and `/goal resume` also restart automatic continuation after the model gets stuck.
- When a model announces its next action but ends the turn without making the tool call, Swival now asks once for the action to be performed.
- Identical duplicate tool calls in one response are now discarded before anything executes. MCP tools explicitly marked as non-read-only and non-idempotent are also protected from a second identical invocation.
- Tool-call markup leaked into plain text is now repaired when output is truncated and when using command providers, instead of being mistaken for a final answer.
- Hugging Face shared-endpoint request-size rejections now trigger context compaction and an automatic retry, even when the model advertises a larger context window.
- `grep` now streams files and retains bounded results instead of loading entire workspaces into memory, preventing out-of-memory failures on large repositories. Search limits and skipped oversized files are reported clearly.
- `list_files` no longer fails an entire listing because it encounters a broken symlink.
- Local endpoints configured with `extra_body.chat_template_kwargs.preserve_thinking = true` now retain `reasoning_content` when replaying tool-call turns.

## 1.0.41

- Nono sandbox workflows now use the signed `jedisct1/swival` profile pack. This restores `--sandbox nono` after Nono 0.71 removed its built-in profile. `--nono-profile` also accepts registry-pack references, and `--network provider-only` explains how to install its required pack when it is missing.
- Updated LiteLLM to 1.97, which provides prebuilt ABI3 wheels for Python 3.14 on supported platforms. Installing Swival on Python 3.14 no longer requires a local Rust build.

## 1.0.40

- `/simplify` has been redesigned.
- Sessions now show a cumulative estimated LLM cost after each successful turn when pricing metadata is available.
- MCP HTTP connections now support the current Streamable HTTP transport, automatically falling back to the legacy HTTP+SSE transport if necessary. Set `type` (or `transport`) to `http`, `sse`, or `stdio` to use a transport explicitly.
- Swival now negotiates the MCP roots capability and advertises the workspace plus write-authorized `--add-dir` and `/add-dir` paths, including grants added during a session, so cooperating MCP servers can place files in the intended workspace.
- A slow MCP or A2A tool call now times out only that invocation instead of marking the entire server or remote agent unavailable for the rest of the session.
- Streamed Gemini tool calls now retain the Google thought signatures needed when replaying the conversation, avoiding next-turn rejections from Google's OpenAI-compatible endpoints.
- Empty assistant messages are now repaired with non-empty placeholder content, allowing Moonshot/Kimi endpoints to recover instead of rejecting the conversation history repeatedly.
- Canceled A2A work and saturated subagent spawns are now reported as failures rather than successes.

## 1.0.39

- Added `--network` (also `network` in config) to control network access independently of filesystem sandboxing. `provider-only` keeps the model provider reachable while blocking the network for agent-run commands, `run_python`, and stdio MCP servers, and removes `fetch_url`; `none` runs the entire process tree air-gapped and supports the local `command` provider only. Both restricted modes require `nono`.
- The experimental Python-execution tool is now named `run_python`, avoiding a collision with OpenAI's reserved `python` tool name. Existing `python` and `execute_python` tool calls remain accepted as aliases.
- The REPL now stays open after the first empty-prompt Ctrl+C; press Ctrl+C again (or Ctrl+D) to exit. A single Ctrl+C exits immediately when there is no conversation yet.
- Intermittent retryable ChatGPT OAuth endpoint errors are now retried automatically instead of failing the turn.
- `fetch_url` now works on DNS64/NAT64 networks for public IPv4-only hosts while preserving its private-address safety checks.
- The A2A server now rejects requests that refer to an unknown task or pair a task ID with the wrong context ID, rather than creating or continuing an unintended task.

## 1.0.38

- Added an experimental `python` tool. It runs a Python snippet straight through a fresh `python -c` subprocess in the workspace, with no shell in between, so there is nothing to quote or escape. It only shows up with `--commands all` or `--yolo`, when a Python interpreter is available, and when the detected context window is at least 100,000 tokens, the same floor that auto-enables subagents.
- Added a temporary hack to support the newly released ChatGPT models (`gpt-5.6-terra`, `gpt-5.6-luna`, `gpt-5.6-sol`)
- Gemma models sometimes leak a chat-template `<|channel>` marker at the very start of their visible reply. That stray marker is now stripped instead of ending up in the answer.
- The metaskills install hint now recommends `uv tool install 'swival[metaskills]'`, matching how Swival itself is installed, both in the documentation and in the error shown when the Starlark runtime is missing.

## 1.0.37

- Whether Swival replays `reasoning_content` back to a provider is now decided by the endpoint it is talking to, not by the model's name. A DeepSeek or Kimi model served through Hugging Face, OpenRouter, or a local server was previously flagged as requiring the field, and several of those routers reject it outright.

## 1.0.36

- Added a new `/model` REPL command for switching providers/models in-session. It can open an interactive picker, accept fuzzy direct model IDs, and fall back to direct entry when needed.
- Model browsing now uses live provider catalogs (with per-provider favorites/recents), and selection state is remembered per-provider in `~/.config/swival/models.toml`. Try it with the Hugging Face Hub!
- `/model --fav` can be used to favorite/unfavorite models and keep quick-reorder lists; `/model -` now reverts to the previous model for the current provider.
- GLM image-rejection handling is more robust.

## 1.0.35

- Added compatibility for litellm 1.90+ when using the ChatGPT provider.

## 1.0.34

- The `generic` provider no longer forces a `/v1` suffix onto base URLs that already carry an API version. A bare host still gets `/v1` appended, but a URL that already ends in a version segment is left untouched, so servers that version their API differently work out of the box. This is what makes Z.AI usable: point `--provider generic` at `https://api.z.ai/api/paas/v4` with `--model glm-5.3` and the `/v4` endpoint is preserved.
- Long shell commands shown beside the running-command spinner are now collapsed to a single line and truncated, so a multi-line or very long command no longer disrupts the progress display.

## 1.0.33

- Metaskill execution is now an optional installation feature. The Starlark runtime ships as the `metaskills` extra (`pip install 'swival[metaskills]'` or `uv tool install 'swival[metaskills]'`), so the base install no longer pulls it in. Without the extra, Swival still discovers metaskill-bearing skills but treats them as ordinary static skills.

## 1.0.32

- New `swival skills` command to install, remove, and list agent skills from the command line instead of copying directories by hand. `swival skills add <name-or-URL>` installs into the current project, `--global` into the every-project set, and `swival skills delete` / `swival skills list` round out the management commands.
- Pointing `add` at a git repository clones it shallowly, finds its top-level `skills/` directory (or a single skill at the repo root), and installs what it finds. You can pin a ref with `--ref <branch|tag|commit>` (or `<URL>#ref`) and rename the collection with `--as <name>`.
- Downloaded collections land in a staging library at `~/.config/swival/library/skills/`, which the agent does not load from. `add --global <URL>` stages there without switching anything on, keeping a review step between downloading a third party's repo and making it active in every session. Once a collection is staged, install individual skills from it by name (`swival skills add deploy`, or `collection/skill` to disambiguate).
- Installing a skill never executes anything, and external metaskills still require `--metaskills all` before they run. Swival flags when an installed skill ships a `SKILL.star`, and clones run with credential prompts disabled, redirects refused, non-git protocols blocked, and private or internal addresses refused.

## 1.0.31

- Streaming now shows the model's thinking as it arrives.
- Significant improvements to context management and compaction have been implemented.
- When a model isn't found on the server, the error is now actually helpful: it lists the models the server reports, suggests the closest match to what you typed, and, if the server happens to serve exactly one model, quietly switches to it and retries instead of failing.
- `/audit` and documentation improvements have been made.

## 1.0.30

- Swival now supports Apple Foundation Models as an LLM backend via `--provider applefm`. Point it at an `fm serve` instance (defaults to `http://127.0.0.1:1976/v1`) and choose `--model system` for the on-device model or `--model pcc` for Private Cloud Compute.
- The interactive setup wizard (`--init` / onboarding) now includes an MLX option for `mlx_lm`, `omlx`, `mtpmlx`, etc.
- You can now enter literal newlines in the REPL with Shift+Enter instead of having to remember Ctrl+J.
- `write_file` and `edit_file` both return a `[checksum=...]` trailer on every successful invocation. The agent can now chain consecutive file writes and edits without a follow-up `read_file` to obtain the latest checksum, making multi-step file workflows more efficient.
- Interrupting a tool call mid-dispatch (Ctrl+C) no longer wedges the session on Anthropic-format providers like Bedrock. Orphaned tool-use blocks in the conversation history are now backfilled with a synthetic tool result, so a single accidental interruption no longer forces a full restart. Thanks to Cameron Walters.
- `read_file`, `read_multiple_files`, `run_command`, and `run_shell_command` now reject boolean values for integer parameters (`offset`, `limit`) and non-string elements in argv arrays with clear `error:` messages, instead of relying on Python's `bool`-is-`int` quirk or crashing later.

## 1.0.29

- `/audit` now tries to inline function definitions alongside their callers, so that more relevant information is packed together and held in the context.
- On macOS, Swival now keeps the machine awake during turns, so the machine no longer drops into idle sleep in the middle of a long task. The assertion is released as soon as the turn finishes.
- Command approval prompts (`--commands ask`) are no longer swallowed by the live progress display. The spinner and progress bar are suspended while Swival waits for your answer, so the question and its key hints stay on screen.

## 1.0.28

- `/audit` gained an adjudication phase that runs between verification and artifact generation. Each verified finding faces a panel of three independent reviewers, each told to refute it from a different angle (reachability, threat model, severity), and only findings confirmed by a majority make it into reports and patches. Survivors get their severity recalibrated down to the realistic worst case, and dropped findings are listed in the README with the reason, so the gap between verified and written counts is always explained.
- New `--max-output-lines` and `--max-output-kb` options (also available as config keys and `Session` parameters) make tool output caps tunable. The first sets the default number of lines a file read returns, the second the byte cap applied to file reads, directory listings, grep, outline, and fetched URLs.
- Child processes spawned by Swival no longer inherit the bundled virtualenv `bin/` in their `PATH`. Packaged installs (such as Homebrew) used to leak that directory into every command the agent ran, which could shadow the user's own toolchain, most visibly a rustup-managed `cargo` being hijacked by a brew-installed Rust.
- The `README.md` index that `/audit` writes into `audit-findings/` is now much more readable: a proper title, a summary with a severity breakdown, and sentence-case section headers with common security acronyms spelled correctly.
- GEAP reliability fixes: the bundled LiteLLM has been updated to a version that restores GEAP routing, and background summarization calls no longer fail with credential errors.

## 1.0.27

- Swival now auto-detects model context windows when `--max-context-tokens` is omitted. Hosted providers use LiteLLM's model registry, llama.cpp reads the server's runtime `n_ctx`, and OpenAI-compatible servers can advertise their limit via `/v1/models`.
- The `outline` tool can now survey directories and batches of files, selecting source files, listing subdirectories, and reporting omissions so agents can map a codebase before reading full files.
- Command output is cleaner and safer: ANSI/terminal control sequences and repeated blank lines are collapsed before they enter the transcript.
- `edit_file` now recovers when a supplied `line_number` is stale but the requested match is unique, making edits less brittle after nearby line shifts.
- `/audit` now explicitly searches for state-amplification denial-of-service patterns and verifies them with an evidence ledger, improving coverage for parser, decoder, queue, and resource-amplification bugs without inflating severity.
- Malformed tool-call arguments now receive repair feedback instead of being mistaken for context overflow, avoiding unnecessary compaction and noisy failure reports.

## 1.0.26

- Shell commands now show live stderr progress while they run: short commands get a spinner, and timed commands show a progress bar against their timeout. The command timeout cap has also been raised from 120 seconds to 240 seconds.
- Streaming assistant output now prints and refreshes progressively instead of using a narrow scrolling marquee, making long responses easier to read as they arrive.
- Reasoning content is preserved by default when providers expose it, improving follow-up turns for reasoning-capable routes while still stripping it for strict OpenAI-compatible endpoints that reject the field.
- Swival now exports `swival.__version__`, so scripts and integrations can inspect the installed package version directly.
- Swival can now keep estimating tokens when `tiktoken` cannot load its encoding offline, instead of failing before a request is sent.

## 1.0.25

- Swival now has built-in support for the Nono sandbox. Just pass `--sandbox nono` (and optional flags like `--nono-profile`, `--nono-block-net`, `--nono-rollback`, `--nono-credential`, etc.) to re-exec the process inside a Nono-managed sandbox with OS-enforced filesystem and network isolation. Provider-specific credential directories (GEAP, Bedrock) and temp directories are granted read access automatically.
- `run_command` and `run_shell_command` accept a new `background` parameter. When true, the command is launched detached and the tool returns immediately with the PID and a log file path — useful for long-running servers, watchers, and tasks that outlive a single tool call.
- The ACP server now advertises available slash commands via an `available_commands_update` notification after session creation, and prompts that begin with `/` or `!` are dispatched as commands the same way the REPL would.
- DeepSeek models routed through `api.deepseek.com` now receive reasoning content in tool-calling turns.

## 1.0.24

- `/audit` now writes a `README.md` index into `audit-findings/` whenever artifacts land.
- Spurious Pydantic serializer and LiteLLM warnings no longer leak into stderr at startup.

## 1.0.23

- Swival now supports Google Enterprise Application Platform (GEAP) as a provider. Pass `--provider geap --gcp-project <id> --location <region> --model <gemini-model>` and Swival routes through Vertex AI under the hood, using your Google Cloud application-default credentials or a service account from `GOOGLE_APPLICATION_CREDENTIALS`.
- The `/audit` live terminal UI now stays visible and updating through the verifier and patch-generation phases instead of going dark while a subagent runs, and the heartbeat line now shows the current turn number so long-running phases no longer look stalled.

## 1.0.22

- `/audit` now drives a live terminal UI on TTY runs.
- `/audit` is more forgiving of weak models.
- `/audit --resume` now recovers cleanly from a stale worktree directory that was left behind by a previous interrupted run, instead of refusing to start.

## 1.0.21

- `/audit` severity is now anchored to a realistic threat model rather than worst-case framing.
- Tool-call entries are now reduced to their canonical shape at the moment they enter the transcript. Doing the normalization once at append time leaves earlier turns byte-stable for the rest of the session, which improves prompt-cache hit rates.

## 1.0.20

- Tool-calling reliability has been improved. Truncated tool-call arguments are now reassembled when the underlying JSON can be recovered cleanly, even when the provider reports `finish_reason=length`. Tool calls that the model accidentally emits as plain assistant text are scavenged from the content channel and rewired as real structured calls when multiple signals agree on the intent. And a sliding-window storm breaker detects when the model is stuck repeatedly issuing the same tool call with the same arguments and nudges it to try something different instead of letting the loop spin.
- Deeply nested MCP tool schemas are flattened on the way to the model so that small-context providers do not choke on them.
- The REPL input marquee, which scrolls the tail of your prompt while you wait for the model, is now shown on every turn rather than only on long prompts, and it transitions cleanly into the labeled spinner if the prefill takes longer than expected.

## 1.0.19

- Swival now records a checksum of every file it reads and verifies that checksum before the next write, so a concurrent edit from your editor or another process is detected immediately instead of being silently overwritten.
- `edit_file` errors are much more helpful when the `old_string` cannot be located: the failure message now includes the closest matching line or multi-line window from the file, letting the model fix the search text without rereading the file from scratch.
- `edit_file` no longer doubles up newlines at splice boundaries. When `old_string` omits the file's trailing newline at the edge of the match and `new_string` ends in one, the splice now absorbs the file's newline cleanly instead of leaving a stray blank line behind.
- `/clear` now also clears any pending continuation prompt, and paths in command output are quoted so the agent treats names containing spaces as single entries.
- The Swival version is now printed in the startup banner and shown by `/status`, making it easier to confirm which build is running.
- `/audit` symbol and import parsing has been substantially hardened. The extractor strips comments and string literals before matching, so imports and exports no longer leak from docstrings, template literals, Zig multiline strings, or comment blocks. Coverage for Go bare-string and grouped imports, JavaScript side-effect imports and re-exports, C# `using`, Kotlin `fun`, Rust `pub struct/trait/enum`, Zig `pub const`, and Python relative imports has all improved, and several common false positives around member access and modifier-prefixed declarations are gone.
- `/audit` now supports Perl.

## 1.0.18

- Assistant responses now stream to the terminal as they are produced, so you see tokens arrive in real time instead of waiting for the full turn to complete.
- The REPL bottom toolbar now surfaces your next pending todo item in the slot previously occupied by the wall clock, making it easier to keep the active work item in view.
- Tool error messages have been substantially improved across the standard library so the model can recover from mistakes on its own. Notable cases include clearer guidance when `write_file` is called without `file_path`, better resilience against misuse of `read_file` and `read_multiple_files`, and more actionable diagnostics from `edit_file`.
- Swival now detects when an LLM emits tool-call markup as plain assistant text (for example `</parameter></function></tool_call>` fragments from weak or misconfigured models) and asks the model to retry with a proper structured tool call rather than treating the malformed output as a final answer.
- The `read_file` tool parameter `tail` has been renamed to `tail_lines` for clarity, and `offset` and `tail_lines` are now mutually exclusive so the two reading modes cannot be combined by accident.
- Tool descriptions advertised to the model have been tightened to reduce prompt overhead without losing semantic information, which helps small-context models.
- The todo summary line no longer drops removed items from its accounting, so completion counts stay accurate after items are deleted.

## 1.0.17

- The REPL now has a status toolbar at the bottom of the input area. It shows token usage, context window fill percentage, git dirty file count, running subagents, remaining todo items, active goal, and session elapsed time. When the toolbar is otherwise sparse, it cycles through randomized tips about available commands and shortcuts.

## 1.0.16

- `/loop` has been added for recurring prompts. In one-shot mode it keeps Swival running as a foreground poller with clean stdout separators, SIGTERM handling, and Ctrl-C behavior for skipping or exiting iterations. In the REPL it runs as an in-memory background scheduler: `/loops` lists active schedules, `/unloop <id>` cancels one, and `/unloop all` clears them.
- MCP servers and AgentFS lifecycle hooks now run with Swival's bundled virtualenv `bin/` stripped from `PATH` unless that environment was explicitly activated by the user. This prevents packaged Swival installs from shadowing child-process tools such as `mcp`, `python`, `openai`, or `litellm`.
- `/audit` glob matching is now segment-aware. `src/*.py` matches only direct children, `src/**/*.py` recurses, and bare wildcard patterns like `*.py` remain convenient by matching recursively across the repository.
- Truncated or malformed tool-call responses from an LLM no longer poison the conversation history. Swival detects the bad assistant turn, asks the model to retry the tool call with valid JSON arguments, and reports a clear failure if the retry cannot recover.
- Xiaomi MiMo compatibility has been improved by preserving `reasoning_content` on tool-calling turns.

## 1.0.15

- Swival now speaks the Agent Client Protocol on stdio via `--acp`. `/` and `!` commands are currently ignored when using ACP. `--acp-log` writes diagnostics to a separate log file for debugging client integrations.
- Agent MetaSKILLs have been implemented. They are a powerful evolution of agent SKILLs, enabling dynamic workflows through instructions written in a Python subset rather than simple prompts.
- Quick-shell command output, reviewer feedback, and fetched URL bodies now render inside Rich panels when stderr is a TTY.
- Code diffs produced by `edit_file` are now rendered with improved formatting.
- Leaked `</think>` tag heads from models with broken chat templates are now stripped from assistant responses before display.
- `/audit` triage is less likely to miss files worth deep review.
- `/audit` artifact generation is now retryable and easier to tune. Phase 5 patch/report failures are persisted as resumable state, verified findings keep stable numbers across retries, `--patch-max-turns` controls the patch-generation turn budget, and `--regen --finding N[,M-R]` can regenerate selected findings only.
- `/audit --measure-triage` has been added for recall calibration. It runs normal triage, deep-reviews every file in scope, then tags verified findings with whether their source file was escalated or skipped so you can measure triage false negatives.

## 1.0.14

- `/audit` now accepts an `--all` flag that skips Phase 2 triage and sends every file in scope straight to deep review. Useful when you have already narrowed scope to a subtree you want exhaustively reviewed and do not want triage second-guessing which files are worth a closer look. The flag is recorded with the run, so a bare `/audit --resume` picks up an `--all` run without needing the flag again.
- Server-side context overflow is now recoverable. When the local tiktoken estimate under-counts against the model's real tokenizer, the agent used to give up after the no-tools clamp also got rejected. It now progressively truncates the prompt at tighter targets (50%, 25%, 10% of the context window) and retries each one before declaring the turn lost.

## 1.0.13

- A goal-driven mode has been added: a structured spin on the Ralph-style "keep prompting until it's done" loop. Set an objective with `/goal <objective>` in the REPL and the agent doesn't get to declare victory and walk away after one turn. The original objective is fed back to the model after every answer, and the loop only ends when the agent itself signals the goal is complete after a real evidence-based audit, declares a blocker, or hits the optional token budget. This makes it practical to point Swival at ambitious, long-running tasks like refactors, audits, or end-to-end fixes, and let it grind for hours without giving up halfway. `/goal pause`, `/goal resume`, `/goal replace`, and `/goal clear` give you full control.
- First-run setup now writes a `[profiles.default]` block to the generated config, so the freshly created file lines up with the profile structure used everywhere else.
- The history file is automatically trimmed when it grows past its maximum capacity.

## 1.0.12

- The system prompt has been optimized for efficiency, and small models may enjoy a significant reduction in token usage.

## 1.0.11

- `/audit` got more constraints to focus more on security issues.
- `/audit` compatibility with models such as Xiaomi MiMo was also improved.

## 1.0.10

- `/audit` now accepts multiple focus paths in a single invocation (`/audit src/auth/ src/api/`).
- Other minor improvements to `/audit` to reduce false positives while exploring more bug classes.

## 1.0.9

- `--logout` has been added to delete locally cached ChatGPT OAuth tokens and exit, so users can sign out without hand-deleting files under `~/.config/litellm/chatgpt/`.
- `/audit` no longer asks the LLM for JSON. Intermediate phase responses now use a simple structured-text format (`@@ name @@` blocks with `key: value` lines), which models emit far more reliably across long prompts than nested JSON.
- `/audit` phase 1 (file profiling) is now dramatically faster on large repositories. File contents are read through a single `git cat-file --batch` process instead of one subprocess per file, cutting the per-file overhead by an order of magnitude on multi-thousand-file scans.
- A `--debug` option has been added to `/audit`. When enabled, a real-time JSONL log is written to `.swival/audit/debug.jsonl` capturing every LLM request and response, parse outcomes, repair attempts, and per-phase metrics, which makes it tractable to diagnose model misbehavior on large audits.
- Another `/audit` improvement: it is now considerably more verbose during phase 3, surfacing per-file progress instead of presenting one long silent batch.
- Phase 5 audit reports no longer occasionally contain raw tool-call JSON (`{"cmd": "ls"}`) or conversational preamble like "I'll inspect the patch...".
- `/audit` prompt cache hit rates have been improved: the bug-class taxonomy and finding metadata interpolated into phase 3 system prompts have been moved into user messages so the system prefix stays static across calls, and per-phase cache statistics are now logged when `--debug` is on.

## 1.0.8

- GPT-5.5 is now recognized by the ChatGPT provider. Older LiteLLM releases that don't yet know about the model are patched at runtime so context-length queries and Responses API routing work out of the box.

## 1.0.7

- Emergency truncation has been added as a last-resort compaction stage.
- Prompt caching now works for tool-less LLM calls such as `/audit`. Previously, cache control breakpoints were only injected when tool schemas were present.
- `/audit` Phase 2 triage now places the repository profile in the system prompt instead of repeating it in every user message, improving prompt cache hit rates and reducing costs.
- `/audit` Phase 3b finding expansions now run sequentially with per-item error handling instead of in parallel, so a single failed expansion no longer kills the entire batch.
- D language (`.d`) files are now recognized as source code by `/audit`.
- LiteLLM has been updated to add support for the Mythos provider.

## 1.0.6

- `top_p` is no longer sent to the provider by default, letting each provider use its own default. The `--top-p` flag is still available to override it explicitly.
- A `--user-agent` option has been added to set a custom `User-Agent` header on LLM API requests. The generic and llama.cpp providers now send `Swival/<version>` by default, and OpenRouter forwards the header when set. This can also be configured via `user_agent` in config files.
- `/audit` path scoping no longer silently skips the target directory when the argument is missing a trailing slash.
- Provider-specific workarounds have been added for Kimi K2.6.

## 1.0.5

- When a file is too large for the LLM's context window during an audit, the audit now progressively truncates it and retries instead of failing outright.
- Audit LLM calls no longer force a fixed temperature and top_p, letting providers that reject custom sampling parameters (such as Anthropic) work without errors.

## 1.0.4

- `/audit` can now be used in one-shot mode, not just the REPL.
- Security audit LLM calls now retry automatically on transient failures (rate limits, timeouts, server errors) with exponential backoff.
- Audit patch generation no longer crashes on files containing non-UTF-8 bytes.

## 1.0.3

- A built-in `/audit` command has been added for deep security audits over committed Git-tracked code. It scans source and config files for vulnerabilities using the session's LLM, produces a structured report with severity ratings, and can optionally generate a patch. Supports Python, JavaScript, TypeScript, Go, Rust, C/C++, Zig, and many other languages.

## 1.0.2

- Subagents now inherit the parent session's proactive context compaction setting, so long-running subagent tasks get the same graduated summarization as the main loop.
- When a subagent hits a context overflow, it now recovers partial results from the last real assistant message instead of failing outright. Recap-only messages are skipped so the recovered text reflects actual work.

## 1.0.1

- Proactive context compaction is now enabled in subagents, giving them the same graduated summarization as the main loop.
- `"context size exceeded"` errors from llama.cpp are now recognized as context overflow, triggering compaction instead of failing the turn.

## 1.0.0

- Hugging Face models that don't support chat completions now fall back to plain text generation in non-tool turns, and models that exist on the Hub but have no live Inference Provider deployment now fail with a clearer error explaining how to run them instead.

## 0.11.3

- All the underscore-prefixed internal keys are now stripped from outbound messages.

## 0.11.2

- Added a quick shell command (`!!`) to the REPL, allowing users to run shell commands without LLM involvement.
- Added an inline `@` trigger for tab-completing file paths mid-prompt in the REPL.
- Fixed Gemini 3 multi-turn tool calling failures by preserving `thought_signature` in current-turn tool calls.
- Custom commands (`!`) now support inlining the content of non-executable text files directly into the prompt.
- JSONL traces now use relative workspace paths instead of absolute paths to reduce sensitive leakage.

## 0.11.1

- `fetch_url` now allows connecting to `localhost`, `127.0.0.1`, and `::1`. Agents frequently run a local server and then need to test or inspect it, and the previous blanket loopback block made that workflow awkward. Other private, link-local, and reserved addresses are still blocked.
- MCP tool names are now stored separately from the tool schema rather than as an internal `_mcp_original_name` field. This fixes Gemini rejecting MCP tool schemas that contained an unrecognized property.

## 0.11.0

- `--command-middleware` adds a hook point before every `run_command` and `run_shell_command` call. The middleware receives a JSON payload on stdin and can pass the command through unchanged, rewrite it, or block it with a reason. Rewritten commands are still validated against Swival's own command policy so the middleware cannot bypass allowlists or `--commands none`.
- When command, MCP, or A2A output exceeds the inline limit and spills to a temp file, the first 50 lines (up to 2 KB) are now included directly in the tool result. The model can usually continue without a follow-up `read_file` call.
- `--report` now works in REPL mode and produces a full-session report on exit.
- HuggingFace-compatible agent trace export (`format:agent-traces`) has been implemented.
- `AGENTS.md` files are loaded from all ancestor directories up to the project root, not just the project root itself.
- Custom commands whose name contains a slash are now resolved relative to the config directory, making it easier to organize commands in subdirectories.

## 0.10.14

- Slash commands (`/`) and custom commands (`!`) can now be used in one-shot (non-REPL) mode. Because one-shot input may come from untrusted sources, command dispatch is disabled by default; pass `--oneshot-commands` to opt in.
- Skill directory scanning depth has been reduced from 5 to 3 to avoid descending into vendored or generated trees.

## 0.10.13

- Swival now auto-detects the project root by walking up to the nearest `.git` directory or `swival.toml`, so launching from a subdirectory keeps file tools and project-scoped behavior anchored to the repository root.
- `edit_file` now accepts an optional `line_number` parameter so targeted replacements can disambiguate repeated matches using the line numbers returned by `read_file`.
- ChatGPT provider handling now tolerates empty Responses API payloads instead of failing the turn.
- `LITELLM_LOCAL_MODEL_COST_MAP` is now enabled unconditionally to avoid unnecessary remote pricing lookups for local-model providers.

## 0.10.12

- Add native support for llama.cpp

## 0.10.11

- Shell-command execution is now only exposed in unrestricted command modes: `run_shell_command` is hidden outside `--commands all` / `--yolo`, while `run_command` remains available for argv-style execution in `--commands ask` and allowlist modes.
- Profiles that omit `max_output_tokens` no longer crash or override provider defaults. Swival now preserves an unset output cap instead of substituting a large context-derived value.

## 0.10.10

- Swival now automatically falls back to plain chat when a provider or model does not support function calling, including OpenRouter's tool-unsupported responses.
- Command execution has been split into two tools: `run_command` now takes an argv array, while `run_shell_command` takes a shell string and is only exposed in unrestricted command modes. This avoids the old union-type schema that weaker models often mangled.
- Tool-call repair has been tightened for small models, making malformed arguments more likely to be repaired into valid tool calls.

## 0.10.9

- REPL `/profile` switching now correctly inherits top-level config values: profiles that omit keys like `api_key` pick them up from the config file rather than from the previously active profile.
- Malformed tool-call repair now handles file path parameters: glob metacharacters (`*`, `?`, `[]`) are stripped from path and directory fields whose schema description does not indicate a glob or pattern value, and common field-name aliases (`path`, `file`, `filename`) are mapped to the correct schema name. That helps small models.

## 0.10.8

- A new `/profile` REPL command can list available profiles, switch to a different LLM profile mid-session, and revert to the startup profile (or baseline config) with `/profile -`. `/status` now shows the active profile.
- TAB completion has been added to the REPL for slash commands, custom `!commands`, directory-path arguments for `/add-dir` and `/add-dir-ro`, and `$skill` mentions.
- `/init` now includes commit and pull request style guidance in generated `AGENTS.md` files, derived from recent git history and any PR template.

## 0.10.7

- Interactive command approval mode has been added: `--commands ask` prompts the user before every shell command execution. Approvals can be scoped per command bucket and persisted to `.swival/approved_buckets`, denied, or allowed once. High-risk commands and inline code execution (`bash -c`, `python -c`, `node -e`, etc.) are flagged with extra warnings.
- Untrusted external content labeling has been added: output from `fetch_url`, MCP servers, and A2A agents is now wrapped with a deterministic `[UNTRUSTED EXTERNAL CONTENT]` header before the model sees it, instructing the model to treat it as data only. The label is baked into spill files so it survives later `read_file` access.
- JSON reports now include a `security` section that tracks command policy blocks, approvals, and untrusted input ingestion events.
- Bedrock provider now forwards the AWS profile to the reviewer session.

## 0.10.6

- Special tokens in user, system, and tool messages are now escaped by inserting zero-width spaces at token boundaries, preventing the tokenizer from misinterpreting literal text as control tokens.
- Tool descriptions have been removed from the system prompt, freeing up context space (models already receive tool schemas via the function-calling API).
- Internal litellm fields and `reasoning_content` are now stripped from assistant messages before they are sent back to the provider, fixing compatibility issues.

## 0.10.5

- `/status` REPL command has been added to show the current session state (provider, model, profile, token usage, active tools, and configuration).
- Bedrock provider now suggests the `aws sso login` command when authentication fails.
- LM Studio provider now sets `LITELLM_LOCAL_MODEL_COST_MAP` to avoid unnecessary remote lookups for model pricing.

## 0.10.4

- Onboarding has been improved.
- Subagents are now auto-enabled when the context window is 100K tokens or larger.

## 0.10.3

- An interactive onboarding wizard has been added: on first run with no config file, Swival guides the user through provider selection, API key entry, and config file creation. Re-running onboarding merges new provider settings into an existing config file instead of overwriting it.
- Common malformed tool calls from weaker models are now automatically repaired before reaching dispatch: orphaned tool-call references, missing required fields, and broken JSON are patched up so the agent loop can continue.

## 0.10.2

- Named LLM profiles have been added: `[profiles.NAME]` tables can be defined in config files to bundle provider, model, API key, and other LLM settings under a short name. Use `--profile NAME` to select one at runtime, or set `active_profile` in config for a default. `--list-profiles` prints all available profiles.
- Provider error messages now include the model ID for easier debugging.
- Minimax-specific transient errors are now caught and retried.

## 0.10.1

- Filesystem access controls have been decoupled from `--yolo`: `--files` (`all`, `some`, `none`) controls file access independently, and `--commands` (`all`, `none`, or a comma-separated whitelist) controls which shell commands the agent may run. `--yolo` is now shorthand for `--files all --commands all`.
- AWS Bedrock has been added as a provider.
- `/simplify` REPL command has been added: runs a review pass over recently changed code, checking for reuse opportunities, quality issues, and inefficiencies, then fixes any problems found.
- REPL answers are now rendered as Markdown on TTYs.
- Project-level MCP configuration has been moved from `.mcp.json` to `.swival/mcp.json`.

## 0.9.7

- Parallel subagents have been added: `spawn_subagent` launches an independent agent loop in a background thread to work on a task concurrently, and `check_subagents` polls, collects results, or cancels running subagents. Up to 4 subagents can run in parallel. Each gets its own thinking, todo, snapshot, and file-tracker state. Subagents have access to all file and search tools but cannot spawn their own subagents.
- The todo list is now session-scoped and purely in-memory. It no longer persists to `.swival/todo.md` or uses file locking. Concurrent sessions get fully independent todo lists with no cross-session interference.
- `/remember <text>` REPL command has been added to persist a project fact to `AGENTS.md` under `## Conventions`. The live system prompt is updated immediately so the agent sees the new fact without restarting.
- `read_file` on a missing `MEMORY.md` now returns a helpful hint explaining its purpose instead of a generic "file not found" error.

## 0.9.6

- Prompt caching has been added. When a provider supports it, the system prompt is cached on the first request and reused for subsequent calls, reducing costs and latency. Can be disabled with `--no-cache-prompts`.

## 0.9.5

- `outline` tool has been added: shows the structural skeleton of one or more files (classes, functions, top-level declarations) with line numbers, without bodies. Useful for navigating unfamiliar code.

## 0.9.4

- `/copy` REPL command has been added to copy the last assistant response to the clipboard.
- When using LM Studio, the max context length is now always queried from the server instead of relying on a hardcoded default.

## 0.9.3

- When Swival is launched on a TTY with no task, it now enters REPL mode directly.
- Filesystem built-in tools now expand `~` in paths, so home-directory paths work consistently across file reads, writes, edits, deletes, and searches.
- The fetch_url tool has a higher probability to get used consistently by small models.

## 0.9.2

- Homebrew installation support has been added.
- `Session.ask()` now rolls back conversation history on failure, so a failed turn doesn't corrupt a long-lived Python session.
- Public Python API exceptions have been formalized: `ContextOverflowError` and `LifecycleError` are now exported
- The persistent todo list is now safer across concurrent sessions and processes: writes use file locking and merge on-disk changes instead of clobbering them.
- SIGTERM now shuts Swival down cleanly with exit code 143, preserves continue-here state, and closes MCP/A2A managers during teardown.

## 0.9.1

- Generic lifecycle hooks have been added: user-configured commands run at startup and exit, with Git and project metadata passed via `SWIVAL_*` environment variables. Startup hooks run before memory and continue-here loading so they can hydrate `.swival/` from remote storage; exit hooks run after all artifacts are written. Configurable via `swival.toml` or `~/.config/swival/config.toml`.
- Custom command arguments are now passed as a single string: `!command a b c` calls the script with `$2="a b c"` instead of spreading each word as a separate argv entry.

## 0.9.0

- Outbound LLM filter: a new `--llm-filter` flag (and `llm_filter` config key) runs a user-defined script before every provider call. The script receives messages as JSON on stdin and can redact content or block the request entirely. Fails closed — script errors or rejections prevent the request from being sent. Runs before secret encryption so filters see human-readable text. Configurable from CLI, `swival.toml`, or `~/.config/swival/config.toml`.

## 0.1.36

- Custom commands have been added: executable scripts placed in `~/.config/swival/commands/` can be invoked from the REPL with `!name`, and their output is injected into the conversation as the next user message.

## 0.1.35

- `/init` workflow discovery is now platform-aware: it detects the current OS and architecture and only extracts commands that apply to the host platform.

## 0.1.34

- `/init` now discovers workflow files and validates the generated instructions by writing them out and checking the result.
- Transient LLM errors (rate limits, timeouts, server errors) are now retried automatically with exponential backoff.
- An interaction-policy system prompt has been added to distinguish REPL and autonomous modes, giving the model clearer behavioral guidance for each.

## 0.1.33

- Updated ChangeLog

## 0.1.32

- Last-resort compaction has been added: when the context window is too small for tool schemas, all tool definitions are dropped and the system prompt is truncated so the conversation can continue as plain chat.
- Command provider now supports tool calling via a `<swival:call>` XML convention, allowing external command-based backends to invoke tools.
- Data-URI inlined images are now stripped after HTML-to-markdown conversion to avoid bloating context with base64 blobs.
- Markdown comments (`<!-- ... -->`) are now trimmed from skill and agent instruction files.
- OpenRouter requests now include `referer` and `title` headers.

## 0.1.31

- The `grep` tool now supports a `context_lines` parameter to show surrounding lines before and after each match.
- `/new` has been added as a synonym for `/clear` in the REPL.
- `reasoning_effort` set to `"default"` is now skipped instead of being sent to the provider.

## 0.1.30

- Secrets encryption has been added: credential tokens in LLM messages can be transparently encrypted before being sent to the provider and decrypted on return, preventing accidental leakage through hosted APIs.
- The `--sanitize-thinking` CLI flag has been fixed (it was accepted but ignored in 0.1.29).
- `read_multiple_files` now accepts a plain string in addition to an array, for resilience with models that pass a single filename as a string.

## 0.1.29

- Command provider has been added for shelling out to external programs as the LLM backend: the conversation is passed as a plain-text transcript on stdin, and the response is read from stdout.
- Leaked reasoning tags (`<think>`, `</think>`) from models with bogus templates can now be stripped. This can be controlled with `sanitize_thinking` in config or `--sanitize-thinking`.
- Race conditions when multiple A2A contexts run concurrently have been fixed by isolating per-context temporary files (cmd_output) and adding file locks.
- SQLite cross-thread error when `--serve` and `--cache` are combined has been fixed.

## 0.1.28

- Support for vision has been added: a new `view_image` tool allows the agent use vision-enabled models to examine images.
- Skill scanning now skips dot directories.

## 0.1.27

- Skills can now be loaded from `.agents/skills/` and `~/.agents/skills/` directories.
- Global agent instructions via `~/.agents/AGENTS.md` have been added.
- Documentation has been improved with web browsing options, lightpanda MCP server usage, and chrome-devtools-mcp examples.

## 0.1.26

- Google Gemini provider has been switched to use the OpenAI-compatible endpoint.
- Built-in help output has been grouped by purpose.
- Documentation and examples have been improved.

## 0.1.25

- Native Google Gemini API support has been added.
- A2A streaming (`SendStreamingMessage`) has been added: real-time SSE delivery of status updates, tool lifecycle events, and incremental text.
- `CancelTask` support has been added: per-task cancel flags are checked between tool calls and at each turn boundary.
- A2A server hardening has been added: sliding-window rate limiting, request size validation, concurrency semaphore, and active-context protection against LRU eviction.
- Read access to external skill directories has been auto-granted and supporting files are now listed on skill activation.

## 0.1.24

- A2A server mode (`--serve`) has been added: a swival Session can be exposed as an A2A endpoint, with context-keyed multi-turn sessions, bearer auth, and TTL-based cleanup.
- Customizable A2A server agent card has been added: `--serve-name`, `--serve-description`, and `[[serve_skills]]` in `swival.toml` control how the agent advertises itself.
- `/tools` REPL command has been added to list available tools.

## 0.1.23

- A2A (Agent-to-Agent) support has been added: remote agents can be connected via `[a2a_servers.*]` in `swival.toml` or `--a2a-config`, with tools exposed as `a2a__<agent>__<skill>`.
- Budgeted memory injection has been added. `--memory-full` can be used for legacy full injection.
- Support for reading questions from stdin when piped has been added.

## 0.1.22

- `--self-review` option has been added: the agent reviews its own work before finishing.
- Reviewer feedback visibility has been improved and expected actions have been made more explicit.
- Informational stderr from the reviewer is now shown as warnings instead of being silently discarded.
- The default number of review rounds has been bumped up to 15.
- A cache miss cascade caused by dropped `tool_call` fields in cached responses has been fixed.

## 0.1.21

- Optional SQLite LLM response cache (`--cache`) has been added for faster repeated queries, with system-prompt-independent cache keys.
- A deadlock when a shell command backgrounds a child process has been fixed.
- The `todo` tool accepting JSON-encoded array strings instead of proper lists has been fixed.

## 0.1.20

- The project-local skills directory has been moved from `skills/` to `.swival/skills/`.
- Spurious "shadowed by itself" warnings when `--skills-dir` pointed to the same directory as the project-local skills location have been fixed.
- `$skill-name` mention syntax has been added: `$deploy` can be typed in a message to automatically activate a skill without the model needing to call `use_skill`.
- The skill catalog in the system prompt has been reworked with file paths, trigger rules, and progressive disclosure guidance.
- Auto-injected skills now use assistant+tool message pairs so compaction can shrink or drop them under context pressure.
- Auto-activated skills are now recorded in JSON reports.

## 0.1.19

- `/learn` command has been added for interactive skill discovery.

## 0.1.18

- `read_multiple_files` tool has been added for reading several files in a single call.
- Continue-here feature has been added: session state is saved on interruption (Ctrl+C, max turns, compaction failure) and resumed on next start.
- The `todo` tool has been made to accept multiple tasks in one call.
- The `grep` tool has been extended with additional options.
- Context overflow detection for non-standard exception types has been fixed.

## 0.1.17

- `--reasoning-effort` option has been added.
- Session memories that persist across runs have been added.
- GPT-5.4 has been added to the built-in model list.
- Markdown formatting for agent responses has been added.
- Spinner and progress display have been improved.
- Todo list UI has been improved.
- All CLI options have been listed in `--help` and sorted alphabetically.

## 0.1.16

- Colored diff output has been added to the `edit_file` tool.

## 0.1.15

- `write_file` has been made to coerce JSON content into a string instead of erroring.

## 0.1.14

- ChatGPT has been added as a provider (direct OpenAI API).

## 0.1.13

- AgentFS sandbox support has been integrated with auto-session IDs, diff hints, and strict read mode.
- "Did you mean?" suggestions for mistyped tool command names have been added.
- MCP servers have been made to inherit the parent process environment variables.

## 0.1.12

- Generic OpenAI-compatible provider has been added for any server that speaks the OpenAI API.
- Snapshot tool has been added for proactive context collapse, with `/snapshot` and `/restore` REPL commands.
- `--extra-body` option has been added to pass arbitrary JSON to the LLM request (useful for disabling thinking, etc.).
- OpenRouter documentation and setup instructions have been added.

## 0.1.11

- MCP (Model Context Protocol) server support has been added. Servers are configured in `swival.toml` or `.mcp.json`; tools are exposed as `mcp__<server>__<tool>`.
- Configurable size limits for MCP tool output (`MCP_INLINE_LIMIT`, `MCP_FILE_LIMIT`) have been added.

## 0.1.10

- Reviewer mode (`--reviewer-mode`) has been added: an LLM-as-judge loop that automatically evaluates agent output, with `--objective`, `--verify`, and `--review-prompt` options.
- `--max-review-rounds` has been added to cap review iterations.

## 0.1.9

- Graduated context compaction has been introduced: `compact_messages` -> `drop_middle_turns` -> `aggressive_drop_turns`, replacing the previous all-or-nothing approach.
- `/continue` is now suggested when the agent hits the max turn limit.
- Clamping and retry messages have been improved.

## 0.1.8

- `grep` and `list_files` tools have been made to accept file paths in addition to directories.
- `grep` tool output has been improved.
- Whether the model supports vision is now reported.
- Global instructions via `~/.config/swival/AGENTS.md` have been added.
- `--no-instructions` behavior has been clarified.

## 0.1.7

- Configuration file support (`swival.toml` and `~/.config/swival/config.toml`) has been added.
- `--add-dir-ro` has been added for read-only additional directories (renamed from `--allow-dir`).
- Common command syntax mistakes in yolo mode are now auto-corrected.
- Instructions file has been switched from `ZOK.md` to `AGENT.md`.

## 0.1.6

- `think` tool has been redesigned with numbered thoughts, revisions, and branches.
- CI pipeline has been added.
- `Makefile` with common development commands has been added.
- Trash/undo handling has been fixed.
- Error when the model sends a file size with units has been improved.

## 0.1.5

- `todo` tool has been added: a persistent checklist in `.swival/todo.md` that survives context compaction, with periodic reminders and duplicate detection.
- `/init` command has been added for bootstrapping `AGENT.md`.
- A public Python API (`swival.Session`, `swival.run()`) has been exposed.
- A loading spinner during LLM calls has been added.
- The unused `notes` tool has been removed.

## 0.1.4

- OpenRouter has been added as a provider.
- `delete_file` tool has been added.
- `move_file` / `rename_file` tools have been added.
- External reviewer support for automated evaluation has been added.
- Read-before-write is now required: the agent must read a file before editing or overwriting it (can be disabled with `--no-read-guard`).
- Final output is now printed even when `--report` is enabled.
- Default values for `temperature` and `top_p` have been removed (the provider decides).

## 0.1.3

- Package has been renamed from `swival-agent` to `swival`.
- `--version` flag has been added.
- Recursive skill discovery has been deepened.
- Skill activation events have been included in reports.

## 0.1.2

- `--report` has been added for JSON session reports.
- `--history` has been added to replay previous sessions.
- Thinking tool has been revamped.
- Absolute paths in yolo mode have been allowed.
- Full shell expansion in yolo mode has been added.
- Default max turn limit has been increased.

## 0.1.1

- `--seed` option has been added for deterministic output.

## 0.1.0

Initial release. Core agent loop with tool-use, LM Studio and HuggingFace providers, file read/write/edit, grep, list_files, run_command, thinking tool, skills system, and REPL mode.
